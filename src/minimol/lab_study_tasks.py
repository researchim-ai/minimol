"""Typed adapters for the three Lab Alpha studies; reuse native trainers and checks."""

import argparse
import json
from pathlib import Path

from minimol.agent_rna import sha
from minimol.carbon_lab import write


def molecule_train(source, config, out):
    from minimol.lab import train

    contract = json.loads(Path(config).read_text())
    return train(source, out, contract)


def molecule_reproduce(run, source, out):
    from minimol.lab import reproduce

    return reproduce(run, source, out)


def molecule_compare(run, reference):
    from minimol.lab import compare

    result = compare(run, reference)
    if not result["comparable"]:
        raise ValueError("incompatible molecule runs")
    # Compare complete portable exports, not just rounded metrics.
    a, b = Path(run), Path(reference)
    names = ["split.json", "validation_predictions.csv"]
    names += [f"{kind}/model.npz" for kind in ["constant", "linear", "extra_trees"]]
    import numpy as np

    for name in names:
        if name.endswith(".npz"):
            with (
                np.load(a / name, allow_pickle=False) as x,
                np.load(b / name, allow_pickle=False) as y,
            ):
                if set(x.files) != set(y.files) or any(
                    not np.array_equal(x[k], y[k]) for k in x.files
                ):
                    raise ValueError("molecular portable model replay mismatch")
        elif sha(a / name) != sha(b / name):
            raise ValueError("molecular split/prediction replay mismatch")
    return dict(
        status="PASS",
        comparable=True,
        portable_arrays_exact=True,
        predictions_and_split_exact=True,
        run_report_sha256=sha(a / "report.json"),
        reference_report_sha256=sha(b / "report.json"),
        independent_test=False,
    )


def rna_training_replay(run, reference):
    import numpy as np
    import torch

    from minimol.research_mrna_context import checked_run

    a, b = Path(run), Path(reference)
    x, y = checked_run(a), checked_run(b)
    fields = [
        "seed",
        "parameters",
        "protocol_sha256",
        "best_epoch",
        "complete_epochs",
        "optimizer_steps",
    ]
    if any(x[k] != y[k] for k in fields):
        raise ValueError("RNA training protocol/coverage differs; no exact reproduction claim")
    first = torch.load(a / "weights.pt", map_location="cpu", weights_only=True)
    second = torch.load(b / "weights.pt", map_location="cpu", weights_only=True)
    if first.keys() != second.keys() or any(not torch.equal(first[k], second[k]) for k in first):
        raise ValueError("RNA tensors differ")
    with (
        np.load(a / "validation_predictions.npz", allow_pickle=False) as p,
        np.load(b / "validation_predictions.npz", allow_pickle=False) as q,
    ):
        if p.files != q.files or any(not np.array_equal(p[k], q[k]) for k in p.files):
            raise ValueError("RNA validation replay differs")
    if sha(a / "normalization.json") != sha(b / "normalization.json"):
        raise ValueError("RNA normalization differs")
    return dict(
        status="PASS",
        tensors_exact=True,
        validation_predictions_exact=True,
        optimizer_steps=x["optimizer_steps"],
        parameters=x["parameters"],
        test_targets_decoded=False,
        independent_test=False,
        run_report_sha256=sha(a / "report.json"),
        reference_report_sha256=sha(b / "report.json"),
    )


def dna_input(config, out):
    from minimol.carbon_lab import read_records

    c = json.loads(Path(config).read_text())
    path, gff = Path(c["fasta"]), Path(c["gff"])
    if sha(path) != c["fasta_sha256"] or sha(gff) != c["gff_sha256"]:
        raise ValueError("DNA original reference bytes changed")
    start, width = c["start0"], c["length"]
    if (
        not isinstance(start, int)
        or start < 0
        or not isinstance(width, int)
        or not 18 <= width <= 98304
    ):
        raise ValueError("bounded positive DNA crop required")
    sequence, chosen = [], None
    # First explicitly named record, coordinates fixed before consulting CDS labels.
    with path.open() as stream:
        for line in stream:
            if line.startswith(">"):
                if chosen is not None:
                    break
                name = line[1:].split()[0]
                if name == c["reference_id"]:
                    chosen = name
            elif chosen:
                sequence.append(line.strip())
    seq = "".join(sequence).upper()
    if chosen is None or start + width > len(seq):
        raise ValueError("reference record/crop missing; no automatic replacement")
    result = dict(
        records=[
            dict(
                id="yeast_reference_window",
                sequence=seq[start : start + width],
                reference_id=chosen,
                reference_start0=start,
                split="development",
            )
        ]
    )
    write(out, result)
    read_records(out)
    write(
        Path(out).with_suffix(".source.json"),
        dict(
            fasta_sha256=sha(path),
            gff_sha256=sha(gff),
            config_sha256=sha(config),
            selection="explicit source/coordinates fixed before labels",
            source_role="publisher eval/seen; not independent Carbon-A test",
        ),
    )
    return dict(status="PASS", input=str(out), bases=width)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    specs = {
        "molecule-train": ["input", "config"],
        "molecule-reproduce": ["run", "input"],
        "molecule-compare": ["run", "reference"],
        "rna-training-replay": ["run", "reference"],
        "dna-input": ["config"],
        "carbon-reference": ["config", "input"],
        "carbon-inspect": ["config"],
        "carbon-run": ["config", "input", "scenario", "device"],
        "carbon-verify": ["run"],
    }
    for name, keys in specs.items():
        cmd = sub.add_parser(name)
        for key in keys:
            cmd.add_argument("--" + key, required=True)
        if name == "carbon-run":
            cmd.add_argument("--reference")
        cmd.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if a.command == "molecule-train":
        result = molecule_train(a.input, a.config, a.out)
    elif a.command == "molecule-reproduce":
        result = molecule_reproduce(a.run, a.input, a.out)
    elif a.command == "molecule-compare":
        result = molecule_compare(a.run, a.reference)
        write(a.out, result)
    elif a.command == "rna-training-replay":
        result = rna_training_replay(a.run, a.reference)
        write(a.out, result)
    elif a.command == "dna-input":
        result = dna_input(a.config, a.out)
    elif a.command == "carbon-reference":
        from minimol.carbon_lab import prepare_reference

        config = json.loads(Path(a.config).read_text())
        if sha(config["gff"]) != config["gff_sha256"]:
            raise ValueError("original GFF changed")
        result = prepare_reference(a.input, config["gff"], a.out)
    elif a.command == "carbon-inspect":
        from minimol.carbon_lab import inspect_model

        config = json.loads(Path(a.config).read_text())
        result = inspect_model(config["model_path"], a.config)
        write(a.out, result)
    elif a.command == "carbon-verify":
        from minimol.carbon_lab import verify_run

        result = verify_run(a.run)
        write(a.out, result)
    else:
        from minimol.carbon_lab import main as carbon_main

        config = json.loads(Path(a.config).read_text())
        if a.device != "cuda:0":
            raise ValueError("Carbon study requires explicitly selected cuda:0")
        args = [
            "run",
            "--model",
            config["model_path"],
            "--snapshot",
            a.config,
            "--input",
            a.input,
            "--scenario",
            a.scenario,
            "--device",
            a.device,
            "--out",
            a.out,
        ]
        if a.reference:
            source = Path(a.reference)
            if a.scenario == "substitution_scan":
                args += ["--variants", str(source)]
            else:
                args += ["--labels", str(source / "labels.npz" if source.is_dir() else source)]
        return carbon_main(args)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

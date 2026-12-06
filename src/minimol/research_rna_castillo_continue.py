"""One fixed TRAIN/validation continuation of fresh CC-BY RNA models;no test access."""

import argparse
import copy
import time

import numpy as np
import torch

from minimol import research_rna_castillo_fast as fast
from minimol import research_rna_castillo_models as models
from minimol import research_rna_castillo_train as train
from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_rna_castillo_data import load
from minimol.research_rna_castillo_train_verify import artifact
from minimol.tracking import sha256_file


def protocol(config):
    c = read_json(config)
    if (
        c["schema"] != "minimol_rna_castillo_continuation_protocol_v1"
        or c["epochs"] != 90
        or c["seeds"] != [11, 29, 47]
    ):
        raise ValueError("single fixed three-seed 90epoch continuation required")
    for path, digest in c["pins"].items():
        if sha256_file(WORKSPACE / path) != digest:
            raise ValueError("frozen continuation dependency changed")
    p = train.protocol(WORKSPACE / c["fresh_protocol"])
    return c, p


def run(config, seed, out, device="cpu"):
    c, p = protocol(config)
    if seed not in c["seeds"]:
        raise ValueError("fixed seed required")
    parent = artifact(c["parents"][str(seed)])
    r = read_json(parent / "report.json")
    if r["status"] != "COMPLETED_FRESH_TRAINING" or r["family"] != "gated37k" or r["seed"] != seed:
        raise ValueError("completed new-only gated parent required")
    if (
        r["protocol_sha256"] != sha256_file(WORKSPACE / c["fresh_protocol"])
        or device != r["device"]
    ):
        raise ValueError("unchanged fresh protocol and device required")
    if sha256_file(parent / "checkpoint.pt") != r["files"]["checkpoint.pt"]:
        raise ValueError("parent checkpoint changed")
    ck = torch.load(parent / "checkpoint.pt", map_location="cpu", weights_only=True)
    if (
        ck["schema"] != "minimol_rna_castillo_fresh_checkpoint_v1"
        or ck["family"] != "gated37k"
        or ck["seed"] != seed
        or ck["device"] != device
        or ck["protocol_sha256"] != r["protocol_sha256"]
        or ck["progress"]["epoch"] != 31
        or ck["progress"]["next_batch"] != 0
    ):
        raise ValueError("complete30epoch fresh checkpoint required")
    models.setup(device)
    _, parts = load(p["data"], ("train", "validation"))
    tr, val = parts["train"], parts["validation"]
    state = dict(
        mean=float(tr.value.mean()),
        scale=max(float(tr.value.to_numpy(float).std()), 1e-6),
        fit_split="train",
    )
    if state != ck["normalization"]:
        raise ValueError("TRAIN-only normalizer changed")
    x, lengths = train.arrays(tr, device)
    vx, vl = train.arrays(val, device)
    y = torch.tensor(
        ((tr.value.to_numpy(float) - state["mean"]) / state["scale"]).astype(np.float32),
        device=device,
    )
    net = fast.build("gated37k", seed).to(device)
    net.load_state_dict(ck["model"])
    opt = torch.optim.Adam(net.parameters(), lr=0.001)
    opt.load_state_dict(ck["optimizer"])
    progress = copy.deepcopy(ck["progress"])
    progress["best_state"] = {k: v.to(device) for k, v in progress["best_state"].items()}
    torch.set_rng_state(ck["torch_rng"])
    if device == "cuda:0":
        torch.cuda.set_rng_state(ck["cuda_rng"], 0)
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    write_json(out / "protocol.json", c)
    write_json(out / "normalization.json", state)
    start = time.monotonic()

    def save():
        train.atomic_checkpoint(
            out / "checkpoint.pt",
            dict(
                schema="minimol_rna_castillo_continued_checkpoint_v1",
                protocol_sha256=sha256_file(config),
                family="gated37k",
                seed=seed,
                device=device,
                normalization=state,
                model=net.state_dict(),
                optimizer=opt.state_dict(),
                progress={k: v for k, v in progress.items() if k != "on_epoch"},
                torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(0) if device == "cuda:0" else None,
                additional_fit_seconds=time.monotonic() - start,
            ),
        )

    progress["on_epoch"] = save
    complete, elapsed = train.fit_chunk(
        net, opt, x, lengths, y, (val, vx, vl), state, seed, 90, p["batch"], progress, 180
    )
    save()
    net.load_state_dict(progress["best_state"])
    torch.save({k: v.cpu() for k, v in net.state_dict().items()}, out / "model.pt")
    pred = train.predictions(net, vx, vl, state, p["batch"])
    np.savez(
        out / "validation_predictions.npz", record_id=val.record_id.to_numpy(str), prediction=pred
    )
    result = dict(
        schema="minimol_rna_castillo_continued_model_v1",
        status="COMPLETED_CONTINUATION" if complete else "INCOMPLETE_BUDGET_STOP",
        family="gated37k",
        seed=seed,
        parameters=sum(t.numel() for t in net.parameters()),
        parent=str(parent.relative_to(WORKSPACE)),
        parent_report_sha256=sha256_file(parent / "report.json"),
        protocol_sha256=sha256_file(config),
        completed_epochs=progress["epoch"] - 1,
        optimizer_steps=progress["optimizer_steps"],
        best_epoch=progress["best_epoch"],
        history=progress["history"],
        validation=train.scores(val, pred),
        additional_fit_seconds=elapsed,
        total_fit_seconds=r["fit_seconds"] + elapsed,
        device=device,
        future_test_labels_read=False,
        transfer_data_used=False,
        old_sample2019_weights_or_data_imported=False,
        comparison_budget="gated90 vs reference30;NOT equal updates;each best VAL epoch retained",
        automatic_publication=False,
        files={f.name: sha256_file(f) for f in out.iterdir()},
    )
    write_json(out / "report.json", result)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config")
    p.add_argument("--seed", type=int, choices=[11, 29, 47], required=True)
    p.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    run(args.config, args.seed, args.out, args.device)


if __name__ == "__main__":
    main()

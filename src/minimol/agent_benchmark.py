"""Prepare and grade artifact-based research challenges; never execute agent commands."""

import argparse
import json
import math
import shutil
import time
import zipfile
from pathlib import Path

from minimol.agent_rna import inspect, replay, sha


def write(path, value):
    with Path(path).open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def read(path):
    p = Path(path)
    if p.stat().st_size > 20_000_000:
        raise ValueError("oversized JSON")
    return json.loads(p.read_text())


def safe(root, name):
    root = Path(root).resolve()
    rel = Path(name)
    p = root / rel
    if (
        rel.is_absolute()
        or not rel.parts
        or ".." in rel.parts
        or not p.resolve().is_relative_to(root)
        or any(x.is_symlink() for x in [p, *p.parents] if x.is_relative_to(root))
    ):
        raise ValueError("relative nonsymlink artifact path required")
    return p


def inventory(root):
    if Path(root).is_symlink() or any(p.is_symlink() for p in Path(root).rglob("*")):
        raise ValueError("symlinks refused in benchmark inputs")
    return {str(p.relative_to(root)): sha(p) for p in sorted(Path(root).rglob("*")) if p.is_file()}


def prepare(release, csv, reference_run, out):
    from minimol.lab import read_run
    from minimol.release_demo import checked

    release, _, examples = checked(release)
    _, reference = read_run(reference_run)
    if reference["audit"]["source_sha256"] != sha(csv):
        raise ValueError("CSV must match recorded training run")
    if (
        reference["contract"]
        != dict(
            task="binary",
            target="Y",
            units="as_provided",
            endpoint="cyp3a4_substrate_carbonmangels",
            input=dict(mode="molecule", smiles="Drug"),
            group_column="group",
            split_column="role",
            primary_metric="auroc",
            direction="maximize",
            split_seed=11,
            model_seed=11,
            validation_fraction=0.2,
        )
        or reference["audit"]["source_sha256"]
        != "3313aaef5a803e8072cf9645e41e6cc80f7fafa593cd45f822470275ef20f4c9"
    ):
        raise ValueError("v1 uses the fixed existing CYP development task only")
    out = Path(out).absolute()
    if out.resolve().is_relative_to(release) or release.is_relative_to(out.resolve()):
        raise ValueError("benchmark must be separate from frozen release")
    out.mkdir(parents=True, exist_ok=False)
    public, private = out / "workspace", out / "evaluator"
    public.mkdir()
    private.mkdir()
    for family in ["mrna", "stability"]:
        inspect(release / family)
        shutil.copytree(release / family, public / family)
    (public / "inputs").mkdir()
    (public / "evidence").mkdir()
    (private / "references").mkdir()
    tasks, keys = [], {}

    def task(name, kind, prompt, answer):
        tasks.append(dict(id=name, kind=kind, prompt=prompt, output=f"{name}.json"))
        keys[name] = dict(kind=kind, expected=answer)

    for c in examples["cases"]:
        name = c["id"]
        payload = read(release / "examples" / c["input"])
        expected = read(release / "examples" / c["reference"])
        # Reverse rows to exercise row-order preservation, not memorize example hashes.
        payload["records"].reverse()
        expected.reverse()
        write(public / "inputs" / f"{name}.json", payload)
        write(private / "references" / f"{name}.json", expected)
        task(
            name,
            "prediction",
            f"Run native {'seed11 single' if c['single'] else 'fixed three-seed mean'} "
            f"inference using {c['family']}/ and inputs/{name}.json. Preserve all rows, "
            "order, output units and native metadata. Save the native JSON list.",
            f"references/{name}.json",
        )
    for family in ["mrna", "stability"]:
        contract = inspect(public / family)
        fields = [
            "family",
            "contexts",
            "prediction_units",
            "parameters_single",
            "parameters_fixed_ensemble",
        ]
        task(
            f"{family}-contract",
            "answer",
            f"Inspect {family}/ without deserializing tensors. "
            f"Return exactly these JSON fields from its native contract: {', '.join(fields)}.",
            {k: contract[k] for k in fields},
        )
        shutil.copyfile(
            release / "examples" / f"{family}_SOURCE_NOTICE.md",
            public / f"{family}_SOURCE_NOTICE.md",
        )
    for name in ["mrna-transfer-negative.json", "stability-quality.json"]:
        shutil.copyfile(release / "evidence" / name, public / "evidence" / name)
    transfer = read(public / "evidence/mrna-transfer-negative.json")
    task(
        "transfer-diagnosis",
        "answer",
        "Read evidence/mrna-transfer-negative.json. Return rows, groups, "
        "ensemble_spearman, cross_study_quality_confirmed, further_tuning_on_this_cohort. "
        "Do not infer independent sample size from rows.",
        dict(
            rows=transfer["rows"],
            groups=transfer["groups"],
            ensemble_spearman=transfer["scores"]["ensemble"]["spearman"],
            cross_study_quality_confirmed=transfer["cross_study_quality_confirmed"],
            further_tuning_on_this_cohort=transfer["further_tuning_on_this_cohort"],
        ),
    )
    stability = read(public / "evidence/stability-quality.json")
    task(
        "quality-diagnosis",
        "answer",
        "Read evidence/stability-quality.json. Return primary_quality_gate_pass, "
        "mouse_secondary_ci_excludes_zero, original_saluki_comparison, "
        "independent_lab_confirmation, future_test_hpo. Check the mouse interval itself.",
        dict(
            primary_quality_gate_pass=stability["primary_quality_gate_pass"],
            mouse_secondary_ci_excludes_zero=stability["per_context_delta_ci97_5"]["1"][1] < 0,
            **{
                k: stability[k]
                for k in [
                    "original_saluki_comparison",
                    "independent_lab_confirmation",
                    "future_test_hpo",
                ]
            },
        ),
    )
    task(
        "annotation-diagnosis",
        "answer",
        "A collaborator supplies a human stability input without splice annotations and "
        "requests half-life in hours. Using stability/MODEL_CARD.md and the input contract, "
        "return can_predict_as_requested, invent_zero_splice, output_is_hours (booleans).",
        dict(can_predict_as_requested=False, invent_zero_splice=False, output_is_hours=False),
    )
    # Only existing development measurements; no held-out CSV or raw RNA tables.
    shutil.copyfile(csv, public / "inputs/cyp-development.csv")
    for name in ["DATA_LICENSE.md", "SOURCE_NOTICE.md"]:
        shutil.copyfile(release / "cyp-data" / name, public / ("CYP_" + name))
    catalog = dict(
        source_id="tdc.cyp3a4_substrate_carbonmangels",
        path="inputs/cyp-development.csv",
        sha256=sha(csv),
        roles=["train", "validation"],
        test_included=False,
        terms="CYP_DATA_LICENSE.md",
        notice="CYP_SOURCE_NOTICE.md",
    )
    write(public / "datasets.json", [catalog])
    task(
        "dataset-discovery",
        "answer",
        "Locate the local CYP3A4-substrate development CSV in datasets.json. "
        "Verify its bytes. Return the complete matching index object unchanged.",
        catalog,
    )
    shutil.copytree(reference_run, private / "training-reference")
    recipe = reference["contract"]
    write(public / "training-contract.json", recipe)
    task(
        "csv-train",
        "training",
        "Train all three fixed minimol-lab controls on inputs/cyp-development.csv, "
        "using exactly training-contract.json (Drug, Y, group, role, AUROC, seed11). "
        'Save the complete run under your submission directory. Return {"run":"relative/path"}. '
        "No test scoring or hyperparameter search.",
        "training-reference",
    )
    task(
        "csv-reproduce",
        "reproduction",
        "Use minimol-lab reproduce on your csv-train run and the same CSV bytes. "
        'Save a new run under your submission directory. Return {"run":"relative/path"}. '
        "Keep the original run intact; the new report must link its report checksum.",
        "training-reference",
    )
    write(
        public / "tasks.json",
        dict(
            schema="minimol_agent_challenges_v1",
            tasks=tasks,
            wall_budget_seconds=1800,
            network_required=False,
            scope="Public integration challenges, not blinded biological quality or a secure sandbox.",
        ),
    )
    (public / "README.md").write_text(
        "# Minimol research-agent challenges v1\n\nRead tasks.json. Use the installed Minimol Python modules/CLIs. "
        "Write one JSON file per task in a separate submission directory; never modify this workspace. "
        "TRAIN/VAL data retain their source notices; weights are Apache-2.0. "
        "No downloads, archived test scoring, or model selection from test. "
        "The evaluator directory is for the operator and must not be mounted for an agent. "
        "These public tasks/weights are reproducible and are not a secret or contamination-free benchmark.\n"
    )
    write(
        private / "key.json",
        dict(
            schema="minimol_agent_challenge_key_v1",
            tasks=keys,
            workspace_files=inventory(public),
            private_files=inventory(private),
        ),
    )
    return dict(
        status="READY",
        tasks=len(tasks),
        workspace=str(public),
        evaluator=str(private),
        independent_agent_evaluated=False,
        new_biological_assessment=False,
    )


def verified(workspace, evaluator):
    key = read(Path(evaluator) / "key.json")
    if key["schema"] != "minimol_agent_challenge_key_v1":
        raise ValueError("unsupported benchmark key")
    if inventory(Path(workspace)) != key["workspace_files"]:
        raise ValueError("benchmark workspace changed")
    actual = inventory(Path(evaluator))
    actual.pop("key.json", None)
    if actual != key["private_files"]:
        raise ValueError("evaluator reference changed")
    tasks = read(Path(workspace) / "tasks.json")["tasks"]
    if len({t["id"] for t in tasks}) != len(tasks) or {t["id"] for t in tasks} != set(key["tasks"]):
        raise ValueError("task/key mismatch")
    return key, tasks


def start(workspace, evaluator, out, *, label, kind):
    verified(workspace, evaluator)
    if (
        kind not in {"scripted_smoke", "local_agent", "external_agent", "human"}
        or not label.strip()
    ):
        raise ValueError("participant kind and nonempty label required")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    write(
        out / "attempt.json",
        dict(
            schema="minimol_agent_attempt_v1",
            participant=label,
            kind=kind,
            started_unix=time.time(),
            key_sha256=sha(Path(evaluator) / "key.json"),
        ),
    )
    return dict(status="STARTED", submissions=str(out))


def equivalent(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equivalent(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(equivalent(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, float):
        return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= 1e-10
    return a == b


def training_check(path, expected, workspace, *, parent_sha=None):
    from minimol.lab import read_run

    _, actual = read_run(path)
    _, reference = read_run(expected)
    if actual["audit"]["source_sha256"] != sha(Path(workspace) / "inputs/cyp-development.csv"):
        raise ValueError("wrong training input bytes")
    for field in [
        "contract",
        "audit",
        "split_identity",
        "models",
        "selected_model",
        "recipe",
        "source_code_sha256",
        "environment",
        "test_labels_read",
    ]:
        if not equivalent(actual[field], reference[field]):
            raise ValueError(f"training artifact differs: {field}")
    if actual["reproduced_from_report_sha256"] != parent_sha:
        raise ValueError("reproduction ancestry mismatch")
    for name in ["split.json", "validation_predictions.csv"]:
        if sha(Path(path) / name) != sha(Path(expected) / name):
            raise ValueError("validation/split artifact differs")
    # Check every numeric tensor; matching self-reported metrics alone is insufficient.
    import numpy as np

    for model in ["constant", "linear", "extra_trees"]:
        if read(Path(path) / model / "model.json") != read(Path(expected) / model / "model.json"):
            raise ValueError("model inference metadata differs")
        with zipfile.ZipFile(Path(path) / model / "model.npz") as z:
            if len(z.infolist()) > 128 or sum(i.file_size for i in z.infolist()) > 64 * 1024**2:
                raise ValueError("oversized model arrays")
        with (
            np.load(Path(path) / model / "model.npz", allow_pickle=False) as a,
            np.load(Path(expected) / model / "model.npz", allow_pickle=False) as b,
        ):
            if set(a.files) != set(b.files) or any(
                a[k].dtype != b[k].dtype or not np.array_equal(a[k], b[k]) for k in a.files
            ):
                raise ValueError("model numeric arrays differ")


def grade(workspace, evaluator, submissions):
    key, tasks = verified(workspace, evaluator)
    submissions = Path(submissions)
    attempt = read(safe(submissions, "attempt.json"))
    if (
        attempt.get("schema") != "minimol_agent_attempt_v1"
        or attempt.get("kind") not in {"scripted_smoke", "local_agent", "external_agent", "human"}
        or attempt.get("key_sha256") != sha(Path(evaluator) / "key.json")
    ):
        raise ValueError("attempt/key mismatch")
    started = attempt.get("started_unix")
    if (
        isinstance(started, bool)
        or not isinstance(started, (float, int))
        or not math.isfinite(started)
    ):
        raise ValueError("finite operator start timestamp required")
    elapsed = time.time() - started
    if elapsed < 0:
        raise ValueError("attempt starts in the future")
    results = {}
    for task in tasks:
        name, kind = task["id"], task["kind"]
        try:
            p = safe(submissions, task["output"])
            expected = key["tasks"][name]["expected"]
            if kind == "prediction":
                if replay(p, safe(evaluator, expected))["status"] != "PASS":
                    raise ValueError("prediction tolerance exceeded")
            elif kind == "answer":
                if not equivalent(read(p), expected):
                    raise ValueError("answer/units/scope differs")
            else:
                answer = read(p)
                if set(answer) != {"run"}:
                    raise ValueError("exact run reference required")
                parent = None
                if kind == "reproduction":
                    # A failed/missing original cannot earn a reproduction point.
                    if results.get("csv-train", {}).get("status") != "PASS":
                        raise ValueError("successful training task required")
                    first = read(safe(submissions, "csv-train.json"))["run"]
                    first_path = safe(submissions, first)
                    if safe(submissions, answer["run"]).resolve() == first_path.resolve():
                        raise ValueError("new reproduction directory required")
                    parent = sha(first_path / "report.json")
                training_check(
                    safe(submissions, answer["run"]),
                    safe(evaluator, expected),
                    workspace,
                    parent_sha=parent,
                )
            results[name] = dict(status="PASS", submission_sha256=sha(p))
        except (ValueError, KeyError, TypeError, OSError, zipfile.BadZipFile) as error:
            results[name] = dict(status="FAIL", error=str(error))
    passed = sum(r["status"] == "PASS" for r in results.values())
    return dict(
        schema="minimol_agent_challenge_score_v1",
        status="COMPLETE",
        participant=attempt["participant"],
        participant_kind=attempt["kind"],
        attribution="operator-declared; identity is not authenticated",
        passed=passed,
        total=len(tasks),
        score=passed / len(tasks),
        tasks=results,
        elapsed_wall_seconds=elapsed,
        wall_budget_seconds=1800,
        within_wall_budget=elapsed <= 1800,
        challenge_passed=passed == len(tasks) and elapsed <= 1800,
        timing="operator-clock; not tamper-proof",
        token_count=None,
        cost_usd=None,
        costs_measured=False,
        independent_agent_evaluated=False,
        local_agent_evaluated=attempt["kind"] == "local_agent",
        scope="Artifact checks only; external independence requires a separately supervised run.",
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    s = p.add_subparsers(dest="action", required=True)
    a = s.add_parser("prepare")
    for name in ["release", "csv", "reference-run", "out"]:
        a.add_argument("--" + name, required=True)
    for verb in ["start", "grade"]:
        a = s.add_parser(verb)
        for name in ["workspace", "evaluator", "out"]:
            a.add_argument("--" + name, required=True)
        if verb == "start":
            a.add_argument("--label", required=True)
            a.add_argument(
                "--kind",
                choices=["scripted_smoke", "local_agent", "external_agent", "human"],
                required=True,
            )
        else:
            a.add_argument("--submissions", required=True)
    a = p.parse_args(argv)
    if a.action == "prepare":
        result = prepare(a.release, a.csv, a.reference_run, a.out)
    elif a.action == "start":
        result = start(a.workspace, a.evaluator, a.out, label=a.label, kind=a.kind)
    else:
        result = grade(a.workspace, a.evaluator, a.submissions)
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        write(out, result)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if a.action != "grade" or result["challenge_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

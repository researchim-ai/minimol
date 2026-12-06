"""Versioned public tasks and separate host-only outcome files."""

import hashlib
import json
import math
import random
from pathlib import Path

import pyarrow.parquet as pq

from minimol.environments.types import Candidate, Edit, SelectionTask, TaskContext
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import atomic_json


def _safe(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("bundle path escapes root")
    return path


def write_bundle(root, tasks, outcomes, source):
    root = Path(root)
    if root.exists():
        raise ValueError("preserve existing environment bundle")
    if (
        not tasks
        or len({t.split for t in tasks}) != 1
        or len({t.task_id for t in tasks}) != len(tasks)
    ):
        raise ValueError("nonempty unique single-split tasks required")
    if set(outcomes) != {t.task_id for t in tasks}:
        raise ValueError("task/outcome identity mismatch")
    for task in tasks:
        if set(outcomes[task.task_id]) != {c.id for c in task.candidates}:
            raise ValueError("candidate/outcome identity mismatch")
        if not all(math.isfinite(float(v)) for v in outcomes[task.task_id].values()):
            raise ValueError("finite outcomes required")
    root.mkdir(parents=True)
    public = root / "public/tasks.jsonl"
    private = root / "private/outcomes.json"
    public.parent.mkdir()
    private.parent.mkdir()
    public.write_text("".join(t.model_dump_json() + "\n" for t in tasks))
    atomic_json(private, outcomes)
    manifest = {
        "schema_version": "minimol_env_bundle_v1",
        "split": tasks[0].split,
        "tasks": len(tasks),
        "source": source,
        "private_outcomes_are_host_only": True,
        "files": {
            "public/tasks.jsonl": sha256_file(public),
            "private/outcomes.json": sha256_file(private),
        },
    }
    atomic_json(root / "manifest.json", manifest)
    return manifest


def load_bundle(root, mode="training"):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["schema_version"] != "minimol_env_bundle_v1" or mode not in {
        "training",
        "evaluation",
    }:
        raise ValueError("unsupported bundle or mode")
    if mode == "training" and manifest["split"] != "train":
        raise ValueError(
            "training loader rejects evaluation splits before reading private outcomes"
        )
    if set(manifest["files"]) != {"public/tasks.jsonl", "private/outcomes.json"}:
        raise ValueError("manifest must checksum both public tasks and private outcomes")
    for name, digest in manifest["files"].items():
        if sha256_file(_safe(root, name)) != digest:
            raise ValueError("environment bundle checksum mismatch")
    public = _safe(root, "public/tasks.jsonl")
    tasks = [SelectionTask.model_validate_json(line) for line in public.read_text().splitlines()]
    if len(tasks) != manifest["tasks"] or len({t.task_id for t in tasks}) != len(tasks):
        raise ValueError("bundle task count/identity mismatch")
    if any(t.split != manifest["split"] for t in tasks):
        raise ValueError("bundle split mismatch")
    outcomes = json.loads(_safe(root, "private/outcomes.json").read_text())
    if set(outcomes) != {t.task_id for t in tasks}:
        raise ValueError("private task identity mismatch")
    return {t.task_id: t for t in tasks}, outcomes, manifest


def build_measured_bundle(
    kind, root, split="train", pool_size=16, query_budget=4, max_tasks=32, seed=11
):
    if split not in {"train", "validation"}:
        raise ValueError("initial builders do not open test/heldout labels")
    if not 1 <= query_budget <= pool_size or pool_size < 2 or max_tasks < 1:
        raise ValueError("feasible pool/query/task limits required")
    if kind == "satmut":
        path = Path("data/processed/satmut_decision_v1/variants.parquet")
        columns = [
            "variant_id",
            "reference_id",
            "family",
            "context",
            "cell",
            "condition",
            "reference_sequence",
            "alternative_sequence",
            "position_zero_based",
            "ref",
            "alt",
            "delta",
            "split",
            "label_kind",
        ]
        frame = pq.read_table(path, columns=columns, filters=[("split", "=", split)]).to_pandas()
        groups = list(frame.groupby(["family", "context", "reference_id"], sort=True))
        if any(group["reference_sequence"].nunique() != 1 for _, group in groups):
            raise ValueError(
                "one reference sequence per SatMut task family/context/reference required"
            )
        label = "experimental_fit"
        units = "fitted log2 variant-effect coefficient"
    elif kind == "lipophilicity":
        path = Path("data/processed/tdc_admet/lipophilicity_astrazeneca/data.parquet")
        columns = [
            "sample_id",
            "smiles_canonical",
            "measurement",
            "units",
            "assay_id",
            "split",
            "relation",
        ]
        frame = pq.read_table(path, columns=columns, filters=[("split", "=", split)]).to_pandas()
        frame = frame.loc[frame["relation"] == "="].copy()
        groups = list(frame.groupby(["assay_id", "units"], sort=True))
        label = "experimental_measurement"
    else:
        raise ValueError("unsupported measured environment source")
    source_hash = sha256_file(path)
    queues = []
    for key, group in groups:
        group = group.sort_values("variant_id" if kind == "satmut" else "sample_id")
        ids = list(range(len(group)))
        stable = int(hashlib.sha256(str(key).encode()).hexdigest()[:12], 16) + seed
        random.Random(stable).shuffle(ids)
        queues.append(
            [
                group.iloc[ids[start : start + pool_size]]
                for start in range(0, len(ids), pool_size)
                if len(ids[start : start + pool_size]) == pool_size
            ]
        )
    tasks, outcomes = [], {}
    while len(tasks) < max_tasks and any(queues):
        for queue in queues:
            if not queue or len(tasks) >= max_tasks:
                continue
            group = queue.pop(0)
            candidates, values = [], {}
            first = group.iloc[0]
            for _, row in group.iterrows():
                if kind == "satmut":
                    position = int(row["position_zero_based"])
                    reference = row["reference_sequence"]
                    expected = reference[:position] + row["alt"] + reference[position + 1 :]
                    if reference[position] != row["ref"] or expected != row["alternative_sequence"]:
                        raise ValueError("SatMut reference/alternative alignment mismatch")
                    candidate = Candidate(
                        id=str(row["variant_id"]),
                        edit=Edit(
                            position_zero_based=position,
                            reference=row["ref"],
                            alternative=row["alt"],
                        ),
                    )
                    value = float(row["delta"])
                else:
                    candidate = Candidate(id=str(row["sample_id"]), smiles=row["smiles_canonical"])
                    value = float(row["measurement"])
                candidates.append(candidate)
                values[candidate.id] = value
            signature = json.dumps([kind, split, [c.id for c in candidates]], sort_keys=True)
            task_id = kind + "_" + hashlib.sha256(signature.encode()).hexdigest()[:24]
            context = (
                TaskContext(
                    assay_id=str(first["context"]),
                    reference_sequence=first["reference_sequence"],
                    family=str(first["family"]),
                    cell=first["cell"],
                    condition=first["condition"],
                )
                if kind == "satmut"
                else TaskContext(
                    assay_id=str(first["assay_id"]), endpoint="lipophilicity_astrazeneca"
                )
            )
            task = SelectionTask(
                task_id=task_id,
                split=split,
                domain="dna" if kind == "satmut" else "molecule",
                context=context,
                candidates=tuple(candidates),
                outcome_kind=label,
                source=str(path),
                source_sha256=source_hash,
                license_status="LOCAL_USE",
                units=units if kind == "satmut" else str(first["units"]),
                query_budget=query_budget,
                step_budget=query_budget * 3 + 1,
                public_baseline=0.0 if kind == "satmut" else -10.0,
                success_threshold=0.25 if kind == "satmut" else None,
            )
            tasks.append(task)
            outcomes[task_id] = values
    return write_bundle(
        root,
        tasks,
        outcomes,
        {
            "kind": kind,
            "path": str(path),
            "sha256": source_hash,
            "seed": seed,
            "scope": "retrospective subset of local measured train/validation library",
            "new_wet_lab_experiments": False,
            "test_labels_opened": False,
        },
    )

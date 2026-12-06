"""Bridge verified measured assemblies into the existing selection environment."""

import hashlib

import numpy as np
import pandas as pd

from minimol.environments.bundles import write_bundle
from minimol.environments.types import Candidate, Edit, SelectionTask, TaskContext
from minimol.hub.assembly import load_assembly
from minimol.hub.core import cache_destination
from minimol.tracking import sha256_file


def export_environment(assembly, out, *, direction, split="train", pool_size=16, queries=4, tasks=32, seed=11):
    if direction not in {"maximize", "minimize"} or split not in {"train", "validation"}:
        raise ValueError("explicit native-unit direction and train/validation split required")
    if not 1 <= queries <= pool_size or pool_size < 2 or tasks < 1:
        raise ValueError("feasible pool/query/task counts required")
    root, manifest = load_assembly(assembly)
    out = cache_destination(out, "data/processed")
    frame = pd.read_parquet(root/f"{split}.parquet")
    source = manifest["source"]
    biological = source["domain"] == "sequence"
    train = pd.read_parquet(root/"train.parquet") if not biological else None
    keys = ["assay_id", "endpoint", "units"] + (["group_id", "reference_sequence"] if biological else [])
    rng = np.random.default_rng(seed)
    selected, outcomes = [], {}
    for _, group in frame.groupby(keys, sort=True, dropna=False):
        order = rng.permutation(len(group))
        for start in range(0, len(order)-pool_size+1, pool_size):
            if len(selected) >= tasks:
                break
            rows = group.iloc[order[start:start+pool_size]].to_dict("records")
            options, private = [], {}
            for row in rows:
                identity = hashlib.sha256((str(row["record_id"])+"|"+row["entity_id"]+"|"+row["assay_id"]).encode()).hexdigest()
                edit = Edit(position_zero_based=int(row["mutation_position"]), reference=row["mutation_ref"], alternative=row["mutation_alt"]) if biological else None
                candidate = Candidate(id=identity, sequence=row["sequence"] if biological else None,
                                      smiles=row["smiles"] if not biological else None, edit=edit)
                if identity in private:
                    raise ValueError("duplicate measurement candidate inside environment pool")
                options.append(candidate)
                private[identity] = float(row["value"])
            first = rows[0]
            if biological:
                baseline = 0.  # reference variant coefficient, not a hidden pool statistic
            else:
                matched = train[(train.assay_id == first["assay_id"]) & (train.endpoint == first["endpoint"]) & (train.units == first["units"])]
                if matched.empty:
                    raise ValueError("train-derived public baseline unavailable for this assay")
                baseline = float(matched.value.median())
            task_id = source["id"]+"_"+hashlib.sha256("|".join(private).encode()).hexdigest()[:24]
            task = SelectionTask(
                task_id=task_id, split=split, domain="dna" if biological else "molecule",
                context=TaskContext(assay_id=first["assay_id"], endpoint=first["endpoint"],
                                    family=first["group_id"] if biological else None,
                                    reference_sequence=first["reference_sequence"] if biological else None),
                candidates=tuple(options), outcome_kind=first["label_kind"], source=source["id"],
                source_sha256=sha256_file(root/"manifest.json"), license_status=source["decision"],
                units=first["units"], direction=direction, public_baseline=baseline,
                query_budget=queries, step_budget=queries+2,
            )
            selected.append(task)
            outcomes[task_id] = private
    if not selected:
        raise ValueError("no full measured pools at requested size; do not synthesize outcomes")
    return write_bundle(out, selected, outcomes, dict(
        assembly_identity=manifest["identity"], source_id=source["id"], split=split,
        direction=direction, measured_native_outcomes=True,
        scope="retrospective selection exercise; molecular property extrema do not imply drug quality",
        domain=source["domain"], seed=seed,
        public_baseline_source="reference coefficient zero" if biological else "assay-matched train median, not pool oracle or a drug-quality threshold",
    ))

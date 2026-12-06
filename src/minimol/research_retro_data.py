"""TRAIN-only positive demonstrations with chemically grouped internal partitions."""

import argparse
import collections
import json
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem.Scaffolds import MurckoScaffold

from minimol import research_retro_tools as tools
from minimol.hub.core import cache_destination, digest, read_json, write_json
from minimol.research_specs import workspace_path
from minimol.tracking import sha256_file


def family_groups(rows, stock, generic):
    parent = list(range(len(rows)))
    keys = {}
    molecules = collections.defaultdict(list)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(a, b):
        parent[find(a)] = find(b)

    for i, row in enumerate(rows):
        values = {("parent", row["parent_id"])}
        for route in row["reference_routes"]:
            if route["kind"] == "patent":
                values.update(
                    ("patent", str(s["patent"])) for s in route.get("source", []) if s.get("patent")
                )
            for step in route["steps"]:
                try:
                    product = tools.core.canonical(step["product"])
                    reactants = tuple(sorted(tools.core.canonical(s) for s in step["reactants"]))
                except ValueError:
                    continue
                values.add(("reaction", product + ">>" + ".".join(reactants)))
                if product not in stock:
                    values.add(("molecule", product))
                    molecules[product].append(i)
                    scaffold = MurckoScaffold.MurckoScaffoldSmiles(
                        smiles=product, includeChirality=False
                    )
                    if scaffold and scaffold not in generic:
                        values.add(("scaffold", scaffold))
        for key in values:
            if key in keys:
                join(i, keys[key])
            else:
                keys[key] = i
    # Near-duplicate closure over nonstock route products,not only the final target.
    mols = sorted(molecules)
    fps = [tools.FP.GetFingerprint(Chem.MolFromSmiles(s)) for s in mols]
    for i, s in enumerate(mols):
        similarities = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
        for j in np.flatnonzero(np.asarray(similarities) >= 0.9):
            join(molecules[s][0], molecules[mols[int(j)]][0])
    members = collections.defaultdict(list)
    for i, row in enumerate(rows):
        members[find(i)].append(row["parent_id"])
    return [digest(dict(retro_family=sorted(set(members[find(i)])))) for i in range(len(rows))]


def roles(groups):
    ordered = sorted(set(groups), key=lambda x: digest(dict(namespace="retro_family_v1", group=x)))
    if len(ordered) < 10:
        raise ValueError("at least ten independent family components required")
    a = int(0.7 * len(ordered))
    b = a + max(1, int(0.15 * len(ordered)))
    return {
        g: "train" if i < a else "validation" if i < b else "holdout" for i, g in enumerate(ordered)
    }


def depths(target, steps):
    by = {
        tools.core.canonical(s["product"]): [tools.core.canonical(x) for x in s["reactants"]]
        for s in steps
    }
    result = {target: 0}
    todo = [target]
    while todo:
        product = todo.pop()
        for s in by.get(product, []):
            d = result[product] + 1
            if s not in result or d < result[s]:
                result[s] = d
                todo.append(s)
    return result


def prepare(config, out):
    cfg = read_json(config)
    if cfg.get("schema") != "minimol_retro_data_plan_v1" or cfg["max_tasks"] != 512:
        raise ValueError("fixed TRAIN preparation plan required")
    source = workspace_path(cfg["source"], "data/raw")
    public = workspace_path(cfg["public_source"], "data/raw")
    src = read_json(source / "report.json")
    pin = src["files"]["tasks-private/train.jsonl"]["sha256"]
    if (
        src["private_evaluation_acquired"]
        or sha256_file(source / "tasks-private/train.jsonl") != pin
    ):
        raise ValueError("pinned private TRAIN only")
    tool = tools.Proposer.load(cfg["templates"], cfg["source"])
    public_pin = read_json("configs/data/retroenv_curated_v1.json")["files"][
        "tasks-public/train.jsonl"
    ]["sha256"]
    if sha256_file(public / "tasks-public/train.jsonl") != public_pin:
        raise ValueError("public TRAIN identity changed")
    publics = {
        r["task_id"]: r
        for r in [
            json.loads(line)
            for line in (public / "tasks-public/train.jsonl").read_text().splitlines()
        ]
    }
    rows = [
        json.loads(line) for line in (source / "tasks-private/train.jsonl").read_text().splitlines()
    ]
    rows = sorted(
        (r for r in rows if r["variant"] == "standard"),
        key=lambda r: digest(dict(namespace="retro512v1", parent=r["parent_id"])),
    )[:512]
    generic = set(read_json(public / "manifest.json")["leakage"]["generic_scaffolds"])
    groups = family_groups(rows, tool.stock, generic)
    split = roles(groups)
    evidence = tools.core.Evidence.load(source)
    audit = collections.Counter()
    records = {}
    labels = {}
    seen = set()
    for row, group in zip(rows, groups, strict=True):
        if row["split"] != "train":
            raise ValueError("original split must remain TRAIN")
        task = {k: v for k, v in row.items() if k not in ["reference_routes", "difficulty"]}
        if task != publics.get(row["task_id"]):
            raise ValueError("public/private TRAIN mismatch")
        role = split[group]
        try:
            tools.public_task(task)
        except ValueError:
            audit["unsupported_task"] += 1
            continue
        for reference in row["reference_routes"]:
            steps = [{k: s[k] for k in ["product", "reactants"]} for s in reference["steps"]]
            verdict = tools.core.verify(task, dict(routes=[dict(steps=steps)]), evidence)
            if not verdict["solved"]:
                audit["unsupported_reference_route"] += 1
                continue
            d = depths(tools.core.canonical(task["target_smiles"]), steps)
            for step in steps:
                product = tools.core.canonical(step["product"])
                depth = d[product]
                key = (row["task_id"], product, depth)
                if key not in seen:
                    audit["unique_demonstration_states"] += 1
                    seen.add(key)
                result = tool.propose(product)
                arrays = tools.state_features(tool, task, product, result["options"], depth=depth)
                demonstrated = sorted(tools.core.canonical(s) for s in step["reactants"])
                positive = (
                    np.array(
                        [o["reactants"] == demonstrated for o in result["options"]]
                        + [False] * (tools.OPTIONS - len(result["options"]))
                    )
                    & arrays[-1]
                )
                if not positive.any():
                    audit["uncovered_demonstration_steps"] += 1
                    continue
                rid = digest(dict(task=row["task_id"], product=product, depth=depth))
                if rid in records:
                    labels[rid] |= positive
                    continue
                records[rid] = dict(
                    record_id=rid,
                    family_id=group,
                    role=role,
                    original_split="train",
                    task=task,
                    product=product,
                    depth=depth,
                    options=result["options"],
                    template_calls=result["template_calls"],
                    arrays=arrays,
                )
                labels[rid] = positive
    if not records:
        raise ValueError("no generated positive demonstrations;do not invent actions")
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    counts = {}
    metadata = []
    for role in ["train", "validation", "holdout"]:
        part = sorted(
            (r for r in records.values() if r["role"] == role), key=lambda r: r["record_id"]
        )
        if len(part) < 10:
            raise ValueError("insufficient covered states in a family partition")
        arrays = [np.stack([r["arrays"][i] for r in part]) for i in range(5)]
        np.savez_compressed(
            out / f"{role}_inputs.npz",
            target=arrays[0].astype(np.uint8),
            options=arrays[1].astype(np.uint8),
            context=arrays[2],
            features=arrays[3],
            valid=arrays[4],
            record_ids=np.array([r["record_id"] for r in part]),
        )
        np.savez_compressed(
            out / f"{role}_labels.npz",
            positive=np.stack([labels[r["record_id"]] for r in part]),
            record_ids=np.array([r["record_id"] for r in part]),
        )
        counts[role] = dict(
            states=len(part),
            tasks=len({r["task"]["task_id"] for r in part}),
            families=len({r["family_id"] for r in part}),
            options=int(arrays[-1].sum()),
        )
        metadata += [{k: v for k, v in r.items() if k != "arrays"} for r in part]
    write_json(out / "states.json", metadata)
    result = dict(
        schema="minimol_retro_demonstrations_v1",
        counts=counts,
        audit=dict(audit),
        selected_original_TRAIN_tasks=len(rows),
        family_components=len(set(groups)),
        largest_family_tasks=max(collections.Counter(groups).values()),
        family_policy="union patent,parent,exact reaction,nonstock molecule/non-generic Murcko scaffold,and Morgan2048>=0.90 route-product near-duplicates across512sampled TRAIN parents",
        original_task_split_preserved=True,
        private_evaluation_read=False,
        source_ingestion_demonstrations_seen_all_internal_roles=True,
        labels="multi-positive behavior cloning demonstrations only;unlabelled options unknown chemistry,not invalidity negatives",
        proposal_contract=dict(
            max_template_calls=tools.CALLS,
            max_options=tools.OPTIONS,
            max_outcomes=tools.OUTCOMES,
            precedent_retrieval=False,
        ),
        assets=tool.pins,
        source_train_sha256=pin,
        code_sha256=sha256_file(__file__),
        tools_sha256=sha256_file(tools.__file__),
        files={p.name: sha256_file(p) for p in out.iterdir()},
        rights="LOCAL_USE",
        publication=False,
        scope="Achiral standard original-TRAIN demonstration pilot;internal family-blocked assessment,not original dataset heldout or biological synthesis truth",
    )
    write_json(out / "report.json", result)
    return result


def load(path):
    root = workspace_path(path, "artifacts")
    r = read_json(root / "report.json")
    if r.get("schema") != "minimol_retro_demonstrations_v1":
        raise ValueError("measured-provenance demonstrations required")
    for n, pin in r["files"].items():
        if Path(n).name != n or sha256_file(root / n) != pin:
            raise ValueError("demonstration data changed")
    return root, r


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    r = prepare(a.config, a.out)
    print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()

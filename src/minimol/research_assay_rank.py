"""Measured Tox21 multiobjective listwise ranker;no actor or generated labels."""

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from torch import nn

from minimol.hub import panel_data
from minimol.hub.core import cache_destination, digest, read_json, write_json
from minimol.research_gb1 import setup
from minimol.research_specs import workspace_path
from minimol.tracking import sha256_file

ASSAYS = ["SR-ARE", "SR-MMP", "SR-p53"]
SEEDS = [11, 29, 47]
WEIGHTS = [list(w) for w in itertools.product([-1, 0, 1], repeat=3) if np.count_nonzero(w) >= 2]


def features(smiles):
    fp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024, includeChirality=True)
    values, mass = [], []
    for value in smiles:
        m = Chem.MolFromSmiles(value)
        if m is None or len(Chem.GetMolFrags(m)) != 1:
            raise ValueError("single valid molecular structure required")
        x = np.zeros(1024, np.float32)
        DataStructs.ConvertToNumpyArray(fp.GetFingerprint(m), x)
        values.append(x)
        mass.append(Descriptors.MolWt(m))
    return np.array(values), np.array(mass)


def queries():
    return [dict(weights=w, max_mw=limit) for w in WEIGHTS for limit in [None, 500.0]]


def prepare(assembly, out):
    root, manifest = panel_data.load(workspace_path(assembly, "data/processed"))
    archive = workspace_path(manifest["payload"], "data/raw")
    if sha256_file(archive) != panel_data.ARCHIVE_SHA:
        raise ValueError("original reviewed training archive required")
    frame, audit = panel_data.normalize(archive, manifest["seed"])
    # Require exact replay of all previously materialized development rows.
    for role in ["train", "calibration", "validation"]:
        old = (
            pd.read_parquet(root / f"{role}.parquet")
            .sort_values("entity_id")
            .reset_index(drop=True)
        )
        new = frame.loc[frame.split.eq(role)].sort_values("entity_id").reset_index(drop=True)
        pd.testing.assert_frame_equal(old, new, check_like=True)
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    complete = frame.loc[frame[ASSAYS].notna().all(axis=1)].copy()
    complete = complete.sort_values("entity_id").reset_index(drop=True)
    x, mass = features(complete.smiles)
    np.savez_compressed(out / "features.npz", fingerprints=x, mass=mass)
    entities = complete[["entity_id", "group_id", "smiles", "split"]].to_dict("records")
    write_json(out / "entities.json", entities)
    counts = {}
    groups = {}
    # Each scaffold goes into exactly one pool;large scaffolds are not split to improve CI.
    for role, original in [("train", "train"), ("validation", "validation"), ("test", "heldout")]:
        part = complete.loc[complete.split.eq(original)]
        by_group = {g: p.index.tolist() for g, p in part.groupby("group_id", sort=True)}
        ordered = sorted(
            by_group, key=lambda g: digest(dict(namespace="tox21_rank_pools_v1", group=g))
        )
        pools, current = [], []
        excluded_large = 0
        for g in ordered:
            ids = by_group[g]
            if len(ids) > 16:
                excluded_large += len(ids)
                continue
            if len(current) + len(ids) > 16:
                if len(current) >= 2:
                    pools.append(current)
                current = []
            current += ids
        if len(current) >= 2:
            pools.append(current)
        inputs, labels = [], []
        for pi, ids in enumerate(pools):
            for qi, q in enumerate(queries()):
                rid = digest(dict(split=role, pool=pi, query=q))
                inputs.append(
                    dict(record_id=rid, pool_id=f"{role}:{pi}", indices=ids, query_index=qi)
                )
                utility = (
                    complete.loc[ids, ASSAYS].to_numpy(float)
                    @ np.array(q["weights"])
                    / sum(abs(v) for v in q["weights"])
                )
                labels.append(dict(record_id=rid, utility=utility.tolist()))
        if len(pools) < 5:
            raise ValueError("at least five independent pools per split required")
        pd.DataFrame(inputs).to_parquet(out / f"{role}_inputs.parquet", index=False)
        pd.DataFrame(labels).to_parquet(out / f"{role}_labels.parquet", index=False)
        selected = set(i for ids in pools for i in ids)
        groups[role] = set(complete.loc[sorted(selected), "group_id"])
        counts[role] = dict(
            complete_molecules=len(part),
            selected_molecules=len(selected),
            pools=len(pools),
            queries=len(inputs),
            scaffolds=len(groups[role]),
            large_scaffold_molecules_excluded=excluded_large,
        )
    for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        if groups[a] & groups[b]:
            raise ValueError("crosssplit scaffold leakage")
    r = dict(
        schema="minimol_assay_rank_data_v1",
        assays=ASSAYS,
        queries=queries(),
        counts=counts,
        source_assembly_identity=manifest["identity"],
        source_archive_sha256=sha256_file(archive),
        source="NIH Tox21 original TRAINING archive;own internal heldout,not official challenge test",
        missing_is_negative=False,
        source_label_QC_all_roles=True,
        calibration_excluded=True,
        complete_panel_molecules=len(complete),
        all_source_molecules=len(frame),
        audit=audit,
        code_sha256=sha256_file(__file__),
        source_runtime_sha256=sha256_file(panel_data.__file__),
        files={p.name: sha256_file(p) for p in out.iterdir()},
        rights="LOCAL_USE",
        publication=False,
        scope="Three in-vitro assay activities,40fixed signed queries,16candidate pools;not clinical safety,experimental preferences or generic all-property ranker",
    )
    write_json(out / "report.json", r)
    return r


def load(path):
    root = workspace_path(path, "artifacts")
    r = read_json(root / "report.json")
    if (
        r.get("schema") != "minimol_assay_rank_data_v1"
        or r["assays"] != ASSAYS
        or r["queries"] != queries()
    ):
        raise ValueError("fixed measured assay rank data required")
    for name, pin in r["files"].items():
        if Path(name).name != name or sha256_file(root / name) != pin:
            raise ValueError("rank data changed")
    return root, r


class Ranker(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(1024, 128), nn.LayerNorm(128), nn.SiLU(), nn.Linear(128, 64), nn.SiLU()
        )
        self.head = nn.Sequential(nn.Linear(64 + 3, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, x, q, valid):
        h = self.encoder(x)
        q = q[:, None, :].expand(-1, x.shape[1], -1)
        return self.head(torch.cat([h, q], -1)).squeeze(-1).masked_fill(~valid, -torch.inf)


def packed(frame, fp, mass):
    n = len(frame)
    x = np.zeros((n, 16, 1024), np.float32)
    mask = np.zeros((n, 16), bool)
    q = []
    for i, row in enumerate(frame.itertuples()):
        ids = np.asarray(row.indices, int)
        query = queries()[row.query_index]
        x[i, : len(ids)] = fp[ids]
        mask[i, : len(ids)] = True if query["max_mw"] is None else mass[ids] <= query["max_mw"]
        w = np.array(query["weights"], np.float32)
        q.append(w / abs(w).sum())
    return x, np.array(q, np.float32), mask


def rewards(labels):
    result = np.zeros((len(labels), 16), np.float32)
    for i, u in enumerate(labels.utility):
        result[i, : len(u)] = u
    return result


def summary(frame, utility, score, valid):
    feasible = valid.any(1)
    safe = np.where(valid, score, -np.inf)
    chosen = safe.argmax(1)
    best = np.where(valid, utility, -np.inf).max(1)
    selected = utility[np.arange(len(utility)), chosen]
    regret = np.where(feasible, best - selected, 0.0)
    optimal = np.isclose(regret, 0, atol=1e-7) & feasible
    return dict(
        queries=len(utility),
        feasible_queries=int(feasible.sum()),
        abstentions=int((~feasible).sum()),
        mean_regret=float(regret[feasible].mean()),
        optimal_choice_rate=float(optimal[feasible].mean()),
        mean_selected_utility=float(selected[feasible].mean()),
        constraint_violations=int((~valid[np.arange(len(valid)), chosen] & feasible).sum()),
        regret_by_pool=pd.DataFrame(dict(pool=frame.pool_id, regret=regret, feasible=feasible))
        .loc[feasible]
        .groupby("pool")
        .regret.mean()
        .to_dict(),
    )


def infer(model, arrays, device="cpu"):
    model.eval()
    values = []
    with torch.inference_mode():
        for i in range(0, len(arrays[0]), 128):
            values.append(
                model(*[torch.as_tensor(a[i : i + 128], device=device) for a in arrays])
                .cpu()
                .numpy()
            )
    return np.concatenate(values)


def train(protocol, out, *, seed=11, device="cpu", seconds=120):
    if seed not in SEEDS or not 1 <= seconds <= 120:
        raise ValueError("fixed bounded seed budget required")
    setup(device)
    p = read_json(protocol)
    if (
        p.get("schema") != "minimol_assay_rank_protocol_v1"
        or p["seeds"] != SEEDS
        or p["epochs"] != 60
        or p["batch"] != 128
        or p["lr"] != 0.001
        or p["temperature"] != 0.15
        or p["weights"] != [1 / 3] * 3
    ):
        raise ValueError("predeclared fixed recipe required")
    root, dr = load(p["data"])
    if sha256_file(root / "report.json") != p["data_report_sha256"]:
        raise ValueError("data pin changed")
    fp = np.load(root / "features.npz")
    features_, mass = fp["fingerprints"], fp["mass"]
    t, v = [pd.read_parquet(root / f"{s}_inputs.parquet") for s in ["train", "validation"]]
    ty, vy = [
        rewards(pd.read_parquet(root / f"{s}_labels.parquet")) for s in ["train", "validation"]
    ]
    tx = packed(t, features_, mass)
    vx = packed(v, features_, mass)
    # Keep tensors on CPU and transfer bounded batches;no full repeated option dataset on GPU.
    tx = [torch.from_numpy(a) for a in tx]
    ty = torch.from_numpy(ty)
    torch.manual_seed(seed)
    model = Ranker().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=p["lr"], weight_decay=0.001)
    rng = torch.Generator().manual_seed(seed)
    history = []
    best = None
    key = float("inf")
    best_epoch = 0
    started = time.monotonic()
    for epoch in range(1, 61):
        model.train()
        complete = True
        losses = []
        for ix in torch.randperm(len(t), generator=rng).split(128):
            if time.monotonic() - started >= seconds:
                complete = False
                break
            x, q, mask = [a[ix].to(device) for a in tx]
            u = ty[ix].to(device)
            feasible = mask.any(1)
            if not feasible.any():
                continue
            x, q, mask, u = x[feasible], q[feasible], mask[feasible], u[feasible]
            target = (u / p["temperature"]).masked_fill(~mask, -torch.inf).softmax(-1)
            score = model(x, q, mask).log_softmax(-1).masked_fill(~mask, 0.0)
            loss = -(target * score).sum(-1).mean()
            if not torch.isfinite(loss):
                raise ValueError("nonfinite ranking loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
            losses.append(float(loss.detach()))
        if not complete:
            break
        metric = summary(v, vy, infer(model, vx, device), vx[2])
        regret = metric["mean_regret"]
        history.append(dict(epoch=epoch, loss=float(np.mean(losses)), validation_regret=regret))
        if regret < key:
            key = regret
            best_epoch = epoch
            best = {k: w.detach().cpu().clone() for k, w in model.state_dict().items()}
        if epoch >= 20 and epoch - best_epoch >= 15:
            break
    if best is None:
        raise ValueError("no complete epoch")
    model.load_state_dict(best)
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    torch.save(best, out / "model.pt")
    scores = infer(model, vx, device)
    np.savez_compressed(out / "validation_scores.npz", scores=scores)
    r = dict(
        schema="minimol_assay_rank_model_v1",
        seed=seed,
        parameters=sum(w.numel() for w in model.parameters()),
        device=device,
        completed_epochs=len(history),
        best_epoch=best_epoch,
        fit_seconds=time.monotonic() - started,
        history=history,
        validation=summary(v, vy, scores, vx[2]),
        protocol_sha256=sha256_file(protocol),
        data_report_sha256=sha256_file(root / "report.json"),
        code_sha256=sha256_file(__file__),
        rdkit_version=rdBase.rdkitVersion,
        weights_sha256=sha256_file(out / "model.pt"),
        test_labels_read=False,
        source=dr["source"],
        rights="LOCAL_USE",
        publication=False,
        scope=dr["scope"],
    )
    write_json(out / "report.json", r)
    return r


def runtime(run):
    root = workspace_path(run, "artifacts")
    r = read_json(root / "report.json")
    if (
        r.get("schema") != "minimol_assay_rank_model_v1"
        or r["code_sha256"] != sha256_file(__file__)
        or r["rdkit_version"] != rdBase.rdkitVersion
        or sha256_file(root / "model.pt") != r["weights_sha256"]
    ):
        raise ValueError("rank model/runtime/library identity changed")
    model = Ranker()
    model.load_state_dict(torch.load(root / "model.pt", map_location="cpu", weights_only=True))
    model.eval()
    return model, r


def predict(run, records):
    setup("cpu")
    model, r = runtime(run)
    outputs = []
    for row in records:
        if set(row.get("weights", {})) != set(ASSAYS) or len(row["candidates"]) not in range(1, 17):
            raise ValueError("one to16candidates and allthree assayweights required")
        w = [row["weights"][a] for a in ASSAYS]
        limit = row.get("max_mw")
        if w not in WEIGHTS or limit not in [None, 500.0]:
            raise ValueError("only40predeclared assayqueries supported")
        fp, mass = features(row["candidates"])
        mask = np.ones(len(fp), bool) if limit is None else mass <= limit
        if not mask.any():
            outputs.append(
                dict(option_index=-1, abstain=True, eligible=mask.tolist(), scores=[None] * len(fp))
            )
            continue
        q = np.array(w, np.float32)
        q /= abs(q).sum()
        values = infer(model, [fp[None], q[None], mask[None]])[0]
        outputs.append(
            dict(
                option_index=int(values.argmax()),
                abstain=False,
                eligible=mask.tolist(),
                scores=[float(x) if ok else None for x, ok in zip(values, mask, strict=True)],
                scope=r["scope"],
            )
        )
    if not outputs:
        raise ValueError("nonempty ranking inputs required")
    return outputs


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser("prepare")
    q.add_argument("assembly")
    q.add_argument("--out", required=True)
    q = sub.add_parser("train")
    q.add_argument("protocol")
    q.add_argument("--out", required=True)
    q.add_argument("--seed", type=int, required=True)
    q.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    q.add_argument("--seconds", type=int, default=120)
    q = sub.add_parser("verify")
    q.add_argument("run")
    a = p.parse_args(argv)
    if a.command == "prepare":
        r = prepare(a.assembly, a.out)
    elif a.command == "train":
        r = train(a.protocol, a.out, seed=a.seed, device=a.device, seconds=a.seconds)
    else:
        r = dict(status="VERIFIED_ASSAY_RANK", parameters=runtime(a.run)[1]["parameters"])
    print(json.dumps(r, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

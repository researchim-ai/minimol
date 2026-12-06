"""Bounded multi-positive demonstration imitation;not chemical validity learning."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from minimol import research_retro_data as data
from minimol import research_retro_tools as tools
from minimol.hub.core import cache_destination, read_json, write_json
from minimol.models.retro_rank import RetroRank
from minimol.research_gb1 import setup
from minimol.research_specs import workspace_path
from minimol.tracking import sha256_file

SEEDS = [11, 29, 47]
KEYS = ["target", "options", "context", "features", "valid"]


class Linear(nn.Module):
    def __init__(self):
        super().__init__()
        self.out = nn.Linear(2064, 1)

    def forward(self, target, options, context, features, valid):
        return (
            self.out(torch.cat([options, features], -1)).squeeze(-1).masked_fill(~valid, -torch.inf)
        )


def network(kind):
    if kind == "retro_rank":
        return RetroRank()
    if kind == "linear":
        return Linear()
    raise ValueError("fixed retro_rank/linear architecture required")


def dependencies():
    return {
        name: sha256_file(path)
        for name, path in dict(
            data=data.__file__,
            tools=tools.__file__,
            architecture=Path(__file__).parent / "models/retro_rank.py",
            setup=Path(__file__).with_name("research_gb1.py"),
        ).items()
    }


def protocol(path):
    p = read_json(path)
    expected = dict(
        schema="minimol_retro_rank_protocol_v1",
        seeds=SEEDS,
        epochs=80,
        batch=32,
        lr=0.0003,
        weight_decay=0.001,
        patience=12,
        min_epochs=20,
        selection="validation_demonstration_nll",
        weights=[1 / 3] * 3,
        objective="multi_positive_demonstration_mass_not_chemical_negative_labels",
    )
    if any(p.get(k) != v for k, v in expected.items()) or set(p) != set(expected) | {
        "data",
        "data_report_sha256",
        "templates",
        "source",
    }:
        raise ValueError("fixed RetroRank recipe required")
    root, r = data.load(p["data"])
    if sha256_file(root / "report.json") != p["data_report_sha256"]:
        raise ValueError("TRAIN data pin changed")
    return p, root, r


def partition(root, role, labels=True):
    with np.load(root / f"{role}_inputs.npz", allow_pickle=False) as f:
        arrays = [f[k].astype(bool if k == "valid" else np.float32) for k in KEYS]
        ids = f["record_ids"]
    if not labels:
        return arrays, ids
    with np.load(root / f"{role}_labels.npz", allow_pickle=False) as f:
        positive = f["positive"]
        if not np.array_equal(ids, f["record_ids"]):
            raise ValueError("demonstration labels misaligned")
    if (
        positive.shape != arrays[-1].shape
        or not (positive & arrays[-1]).any(1).all()
        or (positive & ~arrays[-1]).any()
    ):
        raise ValueError("nonempty valid demonstrated actions required")
    return arrays, positive


def metrics(scores, positive, valid):
    if (
        scores.shape != positive.shape
        or positive.shape != valid.shape
        or not np.isfinite(scores[valid]).all()
    ):
        raise ValueError("aligned finite valid scores required")
    x = torch.tensor(scores).masked_fill(~torch.tensor(valid), -torch.inf)
    pos = torch.tensor(positive)
    nll = (torch.logsumexp(x, -1) - torch.logsumexp(x.masked_fill(~pos, -torch.inf), -1)).numpy()
    order = np.argsort(-scores, axis=1, kind="stable")
    ranks = np.argmax(np.take_along_axis(positive, order, 1), axis=1) + 1
    return dict(
        states=len(scores),
        demonstration_nll=float(nll.mean()),
        demonstrated_top1=float(positive[np.arange(len(scores)), scores.argmax(1)].mean()),
        demonstrated_mrr=float((1 / ranks).mean()),
        interpretation="agreement with known positive demonstrations,not invalidity/synthetic feasibility of unlabelled alternatives",
    )


def infer(model, arrays, device="cpu"):
    model.eval()
    values = []
    with torch.inference_mode():
        for i in range(0, len(arrays[0]), 64):
            values.append(
                model(*[torch.as_tensor(a[i : i + 64], device=device) for a in arrays])
                .cpu()
                .numpy()
            )
    return np.concatenate(values)


def control_scores(arrays):
    f = arrays[3]
    valid = arrays[-1]
    return dict(
        frequency=np.where(valid, f[:, :, 6], -np.inf),
        stock=np.where(valid, 2 * f[:, :, 5] + f[:, :, 4] + 0.01 * f[:, :, 6], -np.inf),
    )


def train(path, out, *, seed=11, kind="retro_rank", device="cpu", seconds=120):
    if seed not in SEEDS or not 1 <= seconds <= 120:
        raise ValueError("fixed bounded training budget required")
    setup(device)
    p, root, dr = protocol(path)
    tx, ty = partition(root, "train")
    vx, vy = partition(root, "validation")
    tx = [torch.tensor(a, device=device) for a in tx]
    ty = torch.tensor(ty, device=device)
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    model = network(kind).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
    history = []
    best = None
    key = float("inf")
    best_epoch = 0
    started = time.monotonic()
    for epoch in range(1, 81):
        model.train()
        losses = []
        complete = True
        for batch in torch.randperm(len(tx[0]), generator=g).split(32):
            if time.monotonic() - started >= seconds:
                complete = False
                break
            ix = batch.to(device)
            opt.zero_grad(set_to_none=True)
            scores = model(*[a[ix] for a in tx])
            positive = ty[ix]
            loss = (
                torch.logsumexp(scores, -1)
                - torch.logsumexp(scores.masked_fill(~positive, -torch.inf), -1)
            ).mean()
            if not torch.isfinite(loss):
                raise ValueError("nonfinite demonstration loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
            losses.append(float(loss.detach()))
        if not complete:
            break
        m = metrics(infer(model, vx, device), vy, vx[-1])
        history.append(dict(epoch=epoch, loss=float(np.mean(losses)), validation=m))
        if m["demonstration_nll"] < key:
            key = m["demonstration_nll"]
            best_epoch = epoch
            best = {k: w.detach().cpu().clone() for k, w in model.state_dict().items()}
        if epoch >= 20 and epoch - best_epoch >= 12:
            break
    if best is None:
        raise ValueError("no complete epoch")
    model.load_state_dict(best)
    pred = infer(model, vx, device)
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    torch.save(best, out / "model.pt")
    np.savez_compressed(out / "validation_scores.npz", scores=pred)
    r = dict(
        schema="minimol_retro_rank_model_v1",
        kind=kind,
        seed=seed,
        parameters=sum(w.numel() for w in model.parameters()),
        device=device,
        completed_epochs=len(history),
        best_epoch=best_epoch,
        fit_seconds=time.monotonic() - started,
        history=history,
        validation=metrics(pred, vy, vx[-1]),
        controls={k: metrics(s, vy, vx[-1]) for k, s in control_scores(vx).items()},
        protocol_sha256=sha256_file(path),
        data_report_sha256=sha256_file(root / "report.json"),
        code_sha256=sha256_file(__file__),
        dependencies=dependencies(),
        weights_sha256=sha256_file(out / "model.pt"),
        assets=dict(templates=p["templates"], source=p["source"], pins=dr["assets"]),
        internal_holdout_labels_read=False,
        private_evaluation_read=False,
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
        r.get("schema") != "minimol_retro_rank_model_v1"
        or r["code_sha256"] != sha256_file(__file__)
        or r["dependencies"] != dependencies()
        or sha256_file(root / "model.pt") != r["weights_sha256"]
    ):
        raise ValueError("RetroRank model/runtime changed")
    model = network(r["kind"])
    model.load_state_dict(torch.load(root / "model.pt", map_location="cpu", weights_only=True))
    model.eval()
    return model, r


def predict(run, records):
    setup("cpu")
    model, r = runtime(run)
    if not records:
        raise ValueError("nonempty public state records required")
    proposer = tools.Proposer.load(r["assets"]["templates"], r["assets"]["source"])
    if proposer.pins != r["assets"]["pins"]:
        raise ValueError("proposal assets changed")
    arrays = []
    counts = []
    for row in records:
        options = row["options"]
        for o in options:
            if (
                not proposer.confirms(row["product"], o["reactants"], o["template_id"])
                or o["frequency"] != proposer.entries[o["template_id"]][1]
            ):
                raise ValueError("only verified visible options allowed")
        arrays.append(
            tools.state_features(
                proposer, row["task"], row["product"], options, depth=row.get("depth", 0)
            )
        )
        counts.append(len(options))
    x = [np.stack([a[i] for a in arrays]) for i in range(5)]
    score = infer(model, x)
    out = []
    for s, valid, n in zip(score, x[-1], counts, strict=True):
        feasible = bool(valid.any())
        prob = np.zeros(16, float)
        if feasible:
            v = s[valid]
            p = np.exp(v - v.max())
            prob[valid] = p / p.sum()
        out.append(
            dict(
                option_index=int(s.argmax()) if feasible else -1,
                abstain=not feasible,
                choice_probability=prob[:n].tolist(),
                scope="demonstration choice likelihood,not chemical validity or lab success probability",
            )
        )
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser("train")
    q.add_argument("protocol")
    q.add_argument("--out", required=True)
    q.add_argument("--seed", type=int, required=True)
    q.add_argument("--kind", choices=["retro_rank", "linear"], default="retro_rank")
    q.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    q.add_argument("--seconds", type=int, default=120)
    q = sub.add_parser("verify")
    q.add_argument("run")
    a = p.parse_args(argv)
    r = (
        train(a.protocol, a.out, seed=a.seed, kind=a.kind, device=a.device, seconds=a.seconds)
        if a.command == "train"
        else dict(status="VERIFIED_RETRO_RANK", parameters=runtime(a.run)[1]["parameters"])
    )
    print(json.dumps(r, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

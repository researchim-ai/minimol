"""Bounded fresh-only RNA training with deterministic length buckets and exact resumable steps."""

import argparse
import copy
import os
import time

import numpy as np
import torch
from torch import nn

from minimol import research_rna_castillo_fast as fast
from minimol import research_rna_castillo_models as models
from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_admet_continuous_checks import metrics
from minimol.research_rna_castillo_data import load
from minimol.tracking import sha256_file


def batches(lengths, seed, epoch, batch):
    rng = np.random.default_rng(seed + 100003 * epoch)
    result = []
    for length in [25, 50]:
        ids = np.flatnonzero(lengths == length)
        rng.shuffle(ids)
        result.extend(ids[i : i + batch] for i in range(0, len(ids), batch))
    rng.shuffle(result)
    return result


def arrays(frame, device):
    x, mask = models.encode(frame.sequence)
    lengths = mask.sum((1, 2)).astype(np.int64)
    return torch.from_numpy(x).to(device), lengths


def predictions(net, x, lengths, state, batch=1024):
    net.eval()
    result = np.empty(len(x), float)
    with torch.inference_mode():
        for length in [25, 50]:
            ids = np.flatnonzero(lengths == length)
            for i in range(0, len(ids), batch):
                index = ids[i : i + batch]
                tx = torch.from_numpy(index).to(x.device)
                pred = net.bucket(x[tx, :, -length:]).cpu().numpy().astype(float)
                result[index] = pred * state["scale"] + state["mean"]
    if not np.isfinite(result).all():
        raise ValueError("nonfinite RNA output")
    return result


def scores(frame, pred):
    result = metrics(frame.value.to_numpy(float), pred)
    result["cohorts"] = {
        name: metrics(f.value.to_numpy(float), pred[frame.cohort.to_numpy() == name])
        for name, f in frame.groupby("cohort", sort=True)
    }
    return result


def protocol(path):
    c = read_json(path)
    if (
        c["schema"] != "minimol_rna_castillo_fresh_training_protocol_v1"
        or c["families"] != models.FAMILIES
        or c["seeds"] != [11, 29, 47]
    ):
        raise ValueError("fixed two-family three-seed fresh protocol required")
    if (
        c["epochs"] != 30
        or c["batch"] not in {1024, 2048}
        or c["initialization"] != "fresh_xavier_no_state_import"
    ):
        raise ValueError("fresh initialization and fixed30epoch schedule required")
    for name, digest in c["pins"].items():
        if sha256_file(WORKSPACE / name) != digest:
            raise ValueError("frozen fresh-training dependency changed")
    profile = read_json(WORKSPACE / c["profile"])
    if c["batch"] != profile["chosen_batch"] or c["implementations"] != profile["implementations"]:
        raise ValueError("synthetic-only batch/kernel selection required")
    return c


def atomic_checkpoint(path, state):
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    os.replace(temp, path)


def fit_chunk(
    net,
    optimizer,
    x,
    lengths,
    y,
    validation,
    state,
    seed,
    epochs,
    batch,
    progress,
    seconds,
    max_steps=None,
):
    """Returns a fully resumable boundary;best checkpoints are complete-epoch only."""
    start = time.monotonic()
    steps_in_chunk = 0
    while progress["epoch"] <= epochs:
        net.train()
        plan = batches(lengths, seed, progress["epoch"], batch)
        while progress["next_batch"] < len(plan):
            if time.monotonic() - start >= seconds or (
                max_steps is not None and steps_in_chunk >= max_steps
            ):
                return False, time.monotonic() - start
            ids = plan[progress["next_batch"]]
            index = torch.from_numpy(ids).to(x.device)
            length = int(lengths[ids[0]])
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(net.bucket(x[index, :, -length:]), y[index])
            if not torch.isfinite(loss):
                raise ValueError("nonfinite fresh RNA loss")
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            progress["next_batch"] += 1
            progress["optimizer_steps"] += 1
            steps_in_chunk += 1
        frame, vx, vl = validation
        pred = predictions(net, vx, vl, state, batch)
        score = scores(frame, pred)
        epoch = progress["epoch"]
        progress["history"].append(dict(epoch=epoch, **score))
        if score["mae"] < progress["best_mae"]:
            progress.update(
                best_mae=score["mae"], best_epoch=epoch, best_state=copy.deepcopy(net.state_dict())
            )
        progress["epoch"] += 1
        progress["next_batch"] = 0
        if "on_epoch" in progress:
            progress["on_epoch"]()
    return True, time.monotonic() - start


def run(config, family, seed, out, device="cpu", resume=None, seconds=180):
    c = protocol(config)
    if family not in c["families"] or seed not in c["seeds"] or not 1 <= seconds <= 180:
        raise ValueError("fixed family/seed and bounded chunk required")
    models.setup(device)
    _, parts = load(c["data"], ("train", "validation"))
    train, validation = parts["train"], parts["validation"]
    if set(train.group_id) & set(validation.group_id):
        raise ValueError("training and validation groups overlap")
    state = dict(
        mean=float(train.value.mean()),
        scale=max(float(train.value.to_numpy(float).std()), 1e-6),
        fit_split="train",
    )
    x, lengths = arrays(train, device)
    vx, vl = arrays(validation, device)
    y = torch.from_numpy(
        ((train.value.to_numpy(float) - state["mean"]) / state["scale"]).astype(np.float32)
    ).to(device)
    net = fast.build(
        family, seed, c["implementations"][family] if family == "gated37k" else "expanded_dense"
    ).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
    progress = dict(
        epoch=1,
        next_batch=0,
        optimizer_steps=0,
        best_mae=float("inf"),
        best_epoch=0,
        best_state=None,
        history=[],
    )
    elapsed = 0.0
    parent = None
    if resume:
        parent = (WORKSPACE / resume).resolve()
        if not parent.is_relative_to((WORKSPACE / "artifacts").resolve()):
            raise ValueError("new-only local resume artifact required")
        old = read_json(parent / "report.json")
        if (
            old["status"] == "COMPLETED_FRESH_TRAINING"
            or sha256_file(parent / "checkpoint.pt") != old["files"]["checkpoint.pt"]
        ):
            raise ValueError("verified incomplete checkpoint required")
        ck = torch.load(parent / "checkpoint.pt", map_location="cpu", weights_only=True)
        if (
            ck["schema"] != "minimol_rna_castillo_fresh_checkpoint_v1"
            or ck["protocol_sha256"] != sha256_file(config)
            or ck["family"] != family
            or ck["seed"] != seed
            or ck["device"] != device
            or ck["normalization"] != state
        ):
            raise ValueError(
                "resume must preserve protocol,family,seed,device and TRAIN normalization"
            )
        net.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        progress = ck["progress"]
        if progress["best_state"] is not None:
            progress["best_state"] = {k: v.to(device) for k, v in progress["best_state"].items()}
        elapsed = ck["fit_seconds"]
        torch.set_rng_state(ck["torch_rng"])
        if device == "cuda:0":
            torch.cuda.set_rng_state(ck["cuda_rng"], 0)
    if elapsed >= 900:
        raise ValueError("per-model total fit budget exhausted;do not auto-expand")
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    write_json(out / "protocol.json", c)
    write_json(out / "normalization.json", state)

    def save():
        p = {k: v for k, v in progress.items() if k != "on_epoch"}
        atomic_checkpoint(
            out / "checkpoint.pt",
            dict(
                schema="minimol_rna_castillo_fresh_checkpoint_v1",
                protocol_sha256=sha256_file(config),
                family=family,
                seed=seed,
                device=device,
                normalization=state,
                model=net.state_dict(),
                optimizer=optimizer.state_dict(),
                progress=p,
                torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(0) if device == "cuda:0" else None,
                fit_seconds=elapsed + time.monotonic() - started,
            ),
        )

    started = time.monotonic()
    progress["on_epoch"] = save
    complete, chunk_time = fit_chunk(
        net,
        optimizer,
        x,
        lengths,
        y,
        (validation, vx, vl),
        state,
        seed,
        c["epochs"],
        c["batch"],
        progress,
        min(seconds, 900 - elapsed),
    )
    save()
    if progress["best_state"] is not None:
        net.load_state_dict(progress["best_state"])
        torch.save({k: v.cpu() for k, v in net.state_dict().items()}, out / "model.pt")
        pred = predictions(net, vx, vl, state, c["batch"])
        np.savez(
            out / "validation_predictions.npz",
            record_id=validation.record_id.to_numpy(str),
            prediction=pred,
        )
        score = scores(validation, pred)
    else:
        score = None
    result = dict(
        schema="minimol_rna_castillo_fresh_model_v1",
        status="COMPLETED_FRESH_TRAINING" if complete else "INCOMPLETE_RESUMABLE",
        family=family,
        seed=seed,
        parameters=sum(p.numel() for p in net.parameters()),
        completed_epochs=progress["epoch"] - 1,
        next_batch=progress["next_batch"],
        optimizer_steps=progress["optimizer_steps"],
        best_epoch=progress["best_epoch"],
        validation=score,
        history=progress["history"],
        fit_seconds=elapsed + chunk_time,
        initialization="fresh_xavier_no_state_import",
        source_only_license="CC-BY-4.0",
        resume_parent=None if parent is None else str(parent.relative_to(WORKSPACE)),
        device=device,
        protocol_sha256=sha256_file(config),
        future_test_labels_read=False,
        transfer_data_used=False,
        old_sample2019_weights_or_data_imported=False,
        automatic_publication=False,
        files={p.name: sha256_file(p) for p in out.iterdir()},
    )
    write_json(out / "report.json", result)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config")
    p.add_argument("--family", choices=models.FAMILIES, required=True)
    p.add_argument("--seed", type=int, choices=[11, 29, 47], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    p.add_argument("--resume")
    p.add_argument("--seconds", type=int, default=180)
    args = p.parse_args(argv)
    run(args.config, args.family, args.seed, args.out, args.device, args.resume, args.seconds)


if __name__ == "__main__":
    main()

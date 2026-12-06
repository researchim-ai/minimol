"""Fresh own encoder training, with active exposure and fixed own-only pair evaluation."""

import copy
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from minimol.data.normalize import LabelScaler
from minimol.models.reg_construct_window import WindowConstructReg as ConstructRegV2
from minimol.reg_ensemble_runtime import _checkpoint_flanks
from minimol.seeding import set_seed
from minimol.tracking import sha256_file
from minimol.training.construct_reg_train import learning_rate, train_loader
from minimol.training.decision_workflow import atomic_json
from minimol.training.loop import move_batch
from minimol.training.reg_array_train import forward_batch, predict
from minimol.training.reg_mae_refine import EMAReg
from minimol.training.reg_multisource_resume import ReplayStream, restore, save_resume


def fresh_model(config, arrays, device):
    context = Path(config["assay_context_checkpoint"])
    if sha256_file(context) != config["assay_context_sha256"]:
        raise ValueError("assay context file changed")
    blob = torch.load(context, map_location="cpu", weights_only=False)
    flanks = _checkpoint_flanks(
        {k: blob["model_state"]["construct." + k] for k in ["left", "right"]}
    )
    del blob
    # No learned tensor is assigned from the context checkpoint.
    set_seed(config["seed"])
    model = ConstructRegV2("construct_2m", flanks=flanks, window_bp=config["window_bp"]).to(device)
    with torch.no_grad():
        for head, mean in zip(model.heads, np.asarray(arrays["y"]).mean(0), strict=True):
            head[-1].bias.fill_(float(mean))
    scaler = LabelScaler().fit(arrays["y"], arrays["mask"])
    return model, scaler


def measured_loss(mu, batch):
    if mu.shape != batch["y_raw"].shape or not bool(batch["y_mask"].bool().all()):
        raise ValueError("complete matching measured Nx3 labels required")
    return (mu.float() - batch["y_raw"].float()).abs().mean()


def step(model, optimizer, batch):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=next(model.parameters()).is_cuda):
        loss = measured_loss(forward_batch(model, batch), batch)
    if not torch.isfinite(loss):
        raise ValueError("nonfinite scratch training loss")
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return float(loss.detach())


def profile(model, batch, config):
    trial = copy.deepcopy(model).train()
    optimizer = torch.optim.AdamW(trial.parameters(), lr=config["lr"], weight_decay=0.01)
    elapsed = []
    torch.cuda.reset_peak_memory_stats()
    for i in range(9):
        torch.cuda.synchronize()
        tick = time.monotonic()
        step(trial, optimizer, batch)
        torch.cuda.synchronize()
        if i >= 3:
            elapsed.append(time.monotonic() - tick)
    stem = float(trial.stem[0].weight.grad.float().norm())
    if not math.isfinite(stem) or stem <= 0:
        raise ValueError("fresh encoder must receive real gradients")
    seconds = float(np.mean(elapsed))
    return dict(
        status="PASS",
        batch_size=len(batch["x"]),
        mean_update_seconds=seconds,
        examples_per_second=len(batch["x"]) / seconds,
        peak_bytes=torch.cuda.max_memory_allocated(),
        stem_gradient_norm=stem,
    )


def admit(cases, exposures, validation_seconds, config, remaining):
    safe = [
        c
        for c in cases
        if c["status"] == "PASS" and c["peak_bytes"] <= config["memory_cap_gib"] * 1024**3
    ]
    if not safe:
        return dict(status="NOT_ADMITTED", reason="no memory safe profile", cases=cases)
    peak = max(c["examples_per_second"] for c in safe)
    best = min(
        (c for c in safe if c["examples_per_second"] >= peak * 0.95), key=lambda c: c["batch_size"]
    )
    updates = math.ceil(exposures / best["batch_size"]) * config["epochs"]
    required = (
        updates * best["mean_update_seconds"] + config["epochs"] * validation_seconds
    ) * 1.3 + 120
    return dict(
        status="PASS" if required < remaining else "NOT_ADMITTED",
        batch_size=best["batch_size"],
        maximum_epochs=config["epochs"],
        minimum_epochs=config["minimum_epochs"],
        patience=config["patience"],
        exposures_per_epoch=exposures,
        maximum_updates=updates,
        required_seconds=required,
        remaining_seconds=remaining,
        horizon_cut=False,
        cases=cases,
        validation_seconds=validation_seconds,
    )


def fit(config, arrays, folder, deadline, evaluate):
    folder = Path(folder)
    key = hashlib.sha256(
        json.dumps(dict(config=config, trainer=sha256_file(__file__)), sort_keys=True).encode()
    ).hexdigest()
    student, scaler = fresh_model(config, arrays["train"], torch.device("cuda:0"))
    initial_stem_sha = hashlib.sha256(
        student.stem[0].weight.detach().cpu().numpy().tobytes()
    ).hexdigest()
    ema = EMAReg(student, decay=0.999 ** (config["batch_size"] / 128)).to("cuda:0")
    best = copy.deepcopy(student).requires_grad_(False).eval()
    paired = copy.deepcopy(best)
    bundle = nn.ModuleDict(dict(ema=ema, best=best, paired=paired))
    optimizer = torch.optim.AdamW(ema.student.parameters(), lr=config["lr"], weight_decay=0.01)
    loader = train_loader(config, arrays["train"], scaler, config["seed"])
    stream = ReplayStream(loader)
    state = dict(
        step=0,
        epoch=0,
        presentations=0,
        best=None,
        best_epoch=None,
        bad_epochs=0,
        pair=None,
        pair_epoch=None,
        pair_qualified=False,
        history=[],
        terminal=False,
        reason=None,
    )
    latest = folder / "resume.pt"
    if latest.exists():
        state = restore(latest, bundle, optimizer, key, "independent_own", {"train": stream})

    def save():
        state["streams"] = {"train": stream.state_dict()}
        save_resume(latest, bundle, optimizer, key, "independent_own", state)
        atomic_json(
            folder / "progress.json",
            dict(
                phase="scratch_full_train",
                step=state["step"],
                epoch=state["epoch"],
                maximum_epochs=config["epochs"],
                presentations=state["presentations"],
                unique_train_rows=len(arrays["train"]["y"]),
                exposures_per_epoch=len(loader.dataset),
                best=state["best"],
                best_epoch=state["best_epoch"],
                pair=state["pair"],
                pair_epoch=state["pair_epoch"],
            ),
        )

    while not state["terminal"]:
        if time.monotonic() >= deadline - 90:
            save()
            raise TimeoutError("saved exact replay; full scratch horizon not completed")
        batch = move_batch(next(stream), torch.device("cuda:0"))
        optimizer.param_groups[0]["lr"] = learning_rate(
            state["step"], len(loader), config["epochs"], config["lr"]
        )
        loss = step(ema.student, optimizer, batch)
        ema.decay = 0.999 ** (len(batch["x"]) / 128)
        ema.update()
        state["step"] += 1
        state["presentations"] += len(batch["x"])
        end = state["step"] % len(loader) == 0
        if end:
            state["epoch"] += 1
            mu, _, _, _ = predict(
                ema.average, arrays["validation"], scaler, torch.device("cuda:0"), 128
            )
            result = evaluate(mu, state["epoch"])
            own = result["standalone"]
            if state["best"] is None or own["macro_mae"] < state["best"]["macro_mae"]:
                best.load_state_dict(ema.average.state_dict())
                state["best"], state["best_epoch"], state["bad_epochs"] = own, state["epoch"], 0
            else:
                state["bad_epochs"] += 1
            pair = result["pair"]
            # Qualified pair always wins over an unqualified lower-MAE endpoint.
            replace = (
                state["pair"] is None
                or (result["pair_qualified"] and not state["pair_qualified"])
                or (
                    result["pair_qualified"] == state["pair_qualified"]
                    and pair["macro_mae"] < state["pair"]["macro_mae"]
                )
            )
            if replace:
                paired.load_state_dict(ema.average.state_dict())
                state["pair"], state["pair_epoch"], state["pair_qualified"] = (
                    pair,
                    state["epoch"],
                    result["pair_qualified"],
                )
            if replace:
                state["bad_epochs"] = 0
            state["history"].append(
                result
                | dict(step=state["step"], presentations=state["presentations"], last_loss=loss)
            )
            print(json.dumps(state["history"][-1]), flush=True)
            if state["epoch"] >= config["epochs"]:
                state["terminal"], state["reason"] = True, "max_epochs"
            elif (
                state["epoch"] >= config["minimum_epochs"]
                and state["bad_epochs"] >= config["patience"]
            ):
                state["terminal"], state["reason"] = True, "fixed_patience"
        if end or state["step"] % config["save_steps"] == 0:
            save()
    if state["presentations"] != state["epoch"] * len(loader.dataset):
        raise ValueError("all unique rows plus declared active repetitions required")
    save()
    metadata = dict(
        model_family="own_independent_window_v1",
        window_bp=config["window_bp"],
        biological_insert_truncated=False,
        recipe="construct_2m",
        seed=config["seed"],
        clean_from_scratch=True,
        learned_weights_copied=False,
        foreign_model_loaded=False,
        foreign_teacher_targets_used=False,
        test_labels_used=False,
        parameters=student.parameter_count,
        scaler=scaler.state_dict(),
        context_source_sha256=config["assay_context_sha256"],
        initial_stem_sha256=initial_stem_sha,
        identity=key,
        full_training_completed=state["terminal"],
        training_epochs=state["epoch"],
        stop_reason=state["reason"],
        license_status="LOCAL_USE",
    )
    for name, model, epoch in [
        ("expert", best, state["best_epoch"]),
        ("pair_expert", paired, state["pair_epoch"]),
    ]:
        torch.save(
            dict(
                model_state={k: v.detach().cpu() for k, v in model.state_dict().items()},
                metadata=dict(metadata, selection=name, selected_epoch=epoch),
            ),
            folder / (name + ".pt"),
        )
    return best, paired, scaler, {k: v for k, v in state.items() if k != "streams"}

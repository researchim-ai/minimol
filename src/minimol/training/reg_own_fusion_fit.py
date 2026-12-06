"""Full measured-label fitting for a bounded own-only cross-feature fusion."""

import copy
import math
import time

import torch

from minimol.training.loop import move_batch
from minimol.training.reg_array_train import make_loader


@torch.no_grad()
def extract(model, arrays, scaler, device, deadline, progress=None):
    sizes = {"construct": 384, "expanded": 144, "a": 3, "b": 3}
    cache = {k: torch.empty(len(arrays["y"]), width, device=device) for k, width in sizes.items()}
    position = 0
    model.eval()
    for batch in make_loader(arrays, scaler, batch_size=256):
        if time.monotonic() >= deadline - 90:
            raise TimeoutError("full-data fusion feature extraction exceeded admission budget")
        inputs = move_batch({k: batch[k] for k in ["x", "pad_mask"]}, device)
        features = model.features(
            inputs["x"], None if batch["full_length_batch"] else inputs["pad_mask"]
        )
        count = len(batch["x"])
        for name, value in features.items():
            cache[name][position : position + count] = value
        position += count
        if progress and position % 8192 == 0:
            progress(position)
    if position != len(arrays["y"]):
        raise ValueError("incomplete own encoder feature cache")
    cache["y"] = torch.tensor(arrays["y"], dtype=torch.float32, device=device)
    return cache


def objective(mu, data):
    y = data["y"]
    if mu.shape != y.shape or y.ndim != 2 or y.shape[1] != 3 or not torch.isfinite(y).all():
        raise ValueError("finite complete measured Nx3 labels required")
    anchor = (data["a"] + data["b"]) * 0.5
    error = mu.float() - y
    return error.abs().mean() + 0.25 * error.square().mean() + 0.05 * (mu - anchor).square().mean()


@torch.no_grad()
def outputs(model, data, batch_size=8192):
    model.eval()
    return torch.cat(
        [
            model.forward_features({k: v[i : i + batch_size] for k, v in data.items() if k != "y"})
            for i in range(0, len(data["y"]), batch_size)
        ]
    )


def fit(model, train, validation, config, deadline, evaluate, progress=None):
    model.base.requires_grad_(False).eval()
    optimizer = torch.optim.AdamW(model.fusion.parameters(), lr=config["lr"], weight_decay=0.01)
    device = next(model.parameters()).device
    generator = torch.Generator().manual_seed(config["seed"])
    n = len(train["y"])
    total = math.ceil(n / config["batch_size"]) * config["epochs"]
    steps, presentations = 0, 0
    history = []
    initial = evaluate(outputs(model, validation), 0)
    best = None
    last_state = None
    for epoch in range(config["epochs"]):
        model.train()
        order = torch.randperm(n, generator=generator).to(device)
        for ids in order.split(config["batch_size"]):
            if time.monotonic() >= deadline - 45:
                raise TimeoutError("fusion fixed horizon not completed")
            data = {k: v[ids] for k, v in train.items()}
            optimizer.param_groups[0]["lr"] = (
                config["lr"] * 0.5 * (1 + math.cos(math.pi * steps / max(1, total - 1)))
            )
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model.forward_features(data), data)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite measured fusion loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.fusion.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            presentations += len(ids)
        if epoch + 1 in config["validation_epochs"]:
            result = evaluate(outputs(model, validation), epoch + 1)
            history.append(result)
            if result["quality_pass"] and (
                best is None
                or result["metrics"]["macro_mae"] < best["result"]["metrics"]["macro_mae"]
            ):
                best = dict(result=result, state=copy.deepcopy(model.fusion.state_dict()))
            print(result, flush=True)
        if progress:
            progress(
                dict(
                    epoch=epoch + 1,
                    steps=steps,
                    presentations=presentations,
                    last_loss=float(loss.detach()),
                )
            )
    last_state = copy.deepcopy(model.fusion.state_dict())
    if presentations != n * config["epochs"]:
        raise ValueError("fusion training full-row coverage mismatch")
    if best is not None:
        model.fusion.load_state_dict(best["state"])
    return dict(
        status="COMPLETED",
        steps=steps,
        presentations=presentations,
        epochs=config["epochs"],
        initial=initial,
        history=history,
        selected_epoch=best["result"]["epoch"] if best else None,
        quality_pass=best is not None,
    ), last_state

"""Eight-fit GB1 development screen: transformed targets, ranking and factorized epistasis."""

import argparse
import copy
import itertools
import json
import time

import numpy as np
import torch
from torch import nn

from minimol import research_gb1 as gb1
from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_gb1_checks import development
from minimol.tracking import sha256_file

RECIPES = ["mlp_log_mse", "mlp_log_rank", "factor_log_mse", "factor_log_rank"]
PAIRS = list(itertools.combinations(range(4), 2))


class RankNet(nn.Module):
    def __init__(self, recipe):
        super().__init__()
        if recipe not in RECIPES:
            raise ValueError("fixed GB1 recipe required")
        self.recipe = recipe
        if recipe.startswith("factor"):
            self.embedding = nn.Embedding(80, 16)
            self.network = nn.Sequential(nn.LayerNorm(160), nn.Linear(160, 128), nn.SiLU(), nn.Dropout(.1),
                                         nn.Linear(128, 64), nn.SiLU(), nn.Dropout(.1), nn.Linear(64, 1))
        else:
            self.network = gb1.network()

    def forward(self, codes):
        if self.recipe.startswith("factor"):
            emb = self.embedding(codes + torch.arange(4, device=codes.device) * 20)
            products = [emb[:, a] * emb[:, b] for a, b in PAIRS]
            x = torch.cat([emb.flatten(1), *products], dim=1)
        else:
            x = nn.functional.one_hot(codes, num_classes=20).flatten(1).float()
        return self.network(x).squeeze(1)


def objective(raw, target, recipe, scale):
    z = nn.functional.softplus(raw)
    if recipe.endswith("mse"):
        return nn.functional.mse_loss(z / scale, target / scale)
    value = nn.functional.smooth_l1_loss(z / scale, target / scale)
    # O(batch) paired ranking, not a quadratic matrix. Tiny target differences are ties.
    difference = target - target.roll(1)
    eligible = difference.abs() >= .1
    if eligible.any():
        margin = (raw - raw.roll(1)) * difference.sign()
        value = value + .2 * nn.functional.softplus(-margin[eligible]).mean()
    return value


def infer(model, codes, device="cpu"):
    model.eval()
    with torch.no_grad():
        raw = torch.cat([model(codes[i:i+4096].to(device)).cpu() for i in range(0, len(codes), 4096)])
        # softplus(raw)>=0; log1p target link inverted in native score units.
        values = .01 * torch.expm1(nn.functional.softplus(raw).double())
    if not torch.isfinite(values).all():
        raise ValueError("nonfinite decoded GB1 predictions")
    return values.numpy()


def protocol(config_path):
    c = read_json(config_path)
    if c.get("schema") != "minimol_gb1_rank_protocol_v1" or c["recipes"] != RECIPES or c["seeds"] != [11, 29]:
        raise ValueError("fixed eight-fit GB1 rank protocol required")
    if c["batch"] != 4096 or c["epochs"] != 100 or c["fit_seconds"] != 90 or c["confirmation_seconds"] != 180:
        raise ValueError("fixed bounded GB1 rank budget required")
    for path, digest in c["code_pins"].items():
        if sha256_file(WORKSPACE / path) != digest:
            raise ValueError("frozen rank code changed")
    parent = WORKSPACE / c["development_protocol"]
    if sha256_file(parent) != c["development_protocol_sha256"]:
        raise ValueError("reviewed development binding changed")
    parent_config, metadata, parts = development(parent)
    controls = WORKSPACE / c["controls"]
    if sha256_file(controls / "report.json") != c["controls_report_sha256"]:
        raise ValueError("strong controls changed")
    if read_json(controls / "protocol.json") != parent_config:
        raise ValueError("matched strong controls required")
    return c, metadata, parts, read_json(controls / "report.json")


def setup(device):
    gb1.setup(device)
    torch.use_deterministic_algorithms(True)


def fit(recipe, seed, parts, seconds, device):
    torch.manual_seed(seed)
    model = RankNet(recipe).to(device)
    parameters = sum(p.numel() for p in model.parameters())
    if parameters > 100000:
        raise ValueError("GB1 rank parameter cap exceeded")
    x = torch.from_numpy(gb1.codes(parts["train"].amino_acids)).to(device)
    vx = torch.from_numpy(gb1.codes(parts["validation"].amino_acids))
    y = parts["train"].value.to_numpy(float)
    if not np.isfinite(y).all() or y.min() < 0:
        raise ValueError("nonnegative measured TRAIN scores required")
    target = np.log1p(y / .01).astype(np.float32)
    scale = max(float(target.std()), 1e-6)
    target = torch.from_numpy(target).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
    generator = torch.Generator().manual_seed(seed)
    history, best, best_key, best_epoch = [], None, None, 0
    start, stop = time.monotonic(), "epoch_cap"
    for epoch in range(1, 101):
        model.train()
        complete = True
        for ids in torch.randperm(len(x), generator=generator).split(4096):
            if time.monotonic() - start >= seconds:
                complete = False
                break
            ids = ids.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model(x[ids]), target[ids], recipe, scale)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite GB1 ranking loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
        if not complete:
            stop = "fit_time_cap"
            break
        values = infer(model, vx, device)
        score = gb1.metrics(parts["validation"].value.to_numpy(float), values)
        history.append(dict(epoch=epoch, **score))
        key = (-(score["spearman"] if score["spearman"] is not None else -1), score["mae"])
        if best_key is None or key < best_key:
            best, best_key, best_epoch = copy.deepcopy(model.state_dict()), key, epoch
        if epoch >= 20 and epoch - best_epoch >= 15:
            stop = "validation_patience"
            break
    if best is None:
        raise ValueError("no complete epoch;no candidate saved")
    model.load_state_dict(best)
    values = infer(model, vx, device)
    report = dict(recipe=recipe, seed=seed, parameters=parameters, best_epoch=best_epoch, history=history,
                  completed_epochs=len(history), fit_seconds=time.monotonic()-start, stop=stop,
                  validation=gb1.metrics(parts["validation"].value.to_numpy(float), values),
                  status="FIT_COMPLETE" if len(history) >= 5 else "INSUFFICIENT_EPOCHS", train_target_std=scale)
    return report, {k: v.cpu() for k, v in best.items()}, values


def run(config_path, out, device="cpu", screen=None):
    c, metadata, parts, controls = protocol(config_path)
    setup(device)
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    write_json(out / "protocol.json", c)
    if screen is None:
        candidates = [(r, s) for r in RECIPES for s in [11, 29]]
        selected, source = None, None
    else:
        root = WORKSPACE / screen
        source = read_json(root / "report.json")
        if source["schema"] != "minimol_gb1_rank_screen_v1" or read_json(root / "protocol.json") != c:
            raise ValueError("matching frozen screen required")
        if sha256_file(root / "protocol.json") != source["files"]["protocol.json"] or source["selected"] is None:
            raise ValueError("eligible pinned screen required")
        selected = source["selected"]
        candidates = [(selected["recipe"], 47)]
    results = []
    for recipe, seed in candidates:
        row, weights, values = fit(recipe, seed, parts, c["fit_seconds"] if screen is None else c["confirmation_seconds"], device)
        name = f"{recipe}_{seed}"
        torch.save(weights, out / f"{name}.pt")
        np.savez(out / f"{name}_validation.npz", record_id=parts["validation"].record_id.to_numpy(str), prediction=values)
        row["name"] = name
        results.append(row)
        write_json(out / "progress.json", dict(results=results, test_inputs_read=False, test_labels_read=False))
        print(json.dumps({k: v for k, v in row.items() if k != "history"}), flush=True)
        if device != "cpu":
            torch.cuda.empty_cache()
    groups = []
    if screen is None:
        for recipe in RECIPES:
            rows = [r for r in results if r["recipe"] == recipe]
            if all(r["status"] == "FIT_COMPLETE" and r["validation"]["spearman"] is not None for r in rows):
                groups.append(dict(recipe=recipe, mean_validation_spearman=float(np.mean([r["validation"]["spearman"] for r in rows]))))
        selected = max(groups, key=lambda g: g["mean_validation_spearman"]) if groups else None
    rank_reference = controls["validation"][controls["selected_rank_control"]]
    report = dict(schema="minimol_gb1_rank_screen_v1" if screen is None else "minimol_gb1_rank_confirmation_v1",
                  results=results, selected=selected, groups=groups, reference=metadata["reference"],
                  sites_zero_based=metadata["sites_zero_based"], rank_reference=rank_reference,
                  screen=None if screen is None else dict(path=screen, report_sha256=sha256_file(root / "report.json")),
                  status="DEVELOPMENT_COMPLETE" if selected and all(r["status"] == "FIT_COMPLETE" for r in results) else "INCOMPLETE_DEVELOPMENT",
                  total_fit_seconds=sum(r["fit_seconds"] for r in results), test_inputs_read=False, test_labels_read=False,
                  independent_claim=False, automatic_publication=False, files={p.name: sha256_file(p) for p in out.iterdir()})
    write_json(out / "report.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    parser.add_argument("--screen")
    args = parser.parse_args(argv)
    run(args.config, args.out, args.device, args.screen)


if __name__ == "__main__":
    main()

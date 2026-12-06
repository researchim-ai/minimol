"""One fixed third seed for the validation-selected B3DB architecture."""

import argparse
import copy
import json
import time

import numpy as np
import torch

from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_b3db_data import load
from minimol.research_b3db_screen import Model, batch, loss, metrics, predict, representation, setup
from minimol.tracking import sha256_file


def run(config_path, out, device="cpu"):
    config = read_json(config_path)
    if config.get("schema") != "minimol_b3db_confirmation_config_v1" or config["seed"] != 47:
        raise ValueError("fixed third seed protocol required")
    if config["fit_seconds"] != 180 or config["epochs"] != 120:
        raise ValueError("fixed bounded confirmation required")
    if sha256_file(__file__) != config["code_sha256"]:
        raise ValueError("confirmation code changed")
    root = WORKSPACE / config["screen"]
    if sha256_file(root / "report.json") != config["screen_report_sha256"]:
        raise ValueError("screen changed")
    report, protocol = read_json(root / "report.json"), read_json(root / "protocol.json")
    for path, digest in protocol["code_pins"].items():
        if sha256_file(WORKSPACE / path) != digest:
            raise ValueError("numerical runtime changed")
    if sha256_file(root / "protocol.json") != report["files"]["protocol.json"]:
        raise ValueError("screen protocol changed")
    data = WORKSPACE / protocol["data"]
    if sha256_file(data / "report.json") != protocol["data_report_sha256"]:
        raise ValueError("data changed")
    selected = report["selected"]
    if selected is None:
        raise ValueError("eligible selection required")
    setup(device)
    torch.manual_seed(47)
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    write_json(out / "protocol.json", config)
    _, parts = load(protocol["data"], ("train", "validation"))
    if sha256_file(root / "train_normalization.npz") != report["files"]["train_normalization.npz"]:
        raise ValueError("TRAIN normalization changed")
    with np.load(root / "train_normalization.npz", allow_pickle=False) as arrays:
        state = {k: arrays[k] for k in arrays.files}
    x, graphs = {}, {}
    for role, part in parts.items():
        x[role], graphs[role] = representation(part["smiles"], selected["family"] == "stereo_dmpnn")
        x[role][:, 2048:] = np.clip((x[role][:, 2048:] - state["descriptor_mean"]) / state["descriptor_scale"], -10, 10)
    mean, scale = float(state["regression_mean"]), float(state["regression_scale"])
    target = parts["train"]["y"].astype(np.float32).copy()
    target[:, 1] = (target[:, 1] - mean) / scale
    model = Model(selected["family"], selected["size"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    rng = np.random.default_rng(47)
    best, best_score, stale, history = None, -1., 0, []
    start = time.monotonic()
    stopped = "epoch_cap"
    for epoch in range(config["epochs"]):
        model.train()
        order = rng.permutation(len(target))
        complete = True
        for offset in range(0, len(order), 64):
            if time.monotonic() - start >= config["fit_seconds"]:
                complete = False
                break
            ids = order[offset:offset + 64]
            optimizer.zero_grad(set_to_none=True)
            value = loss(batch(model, x["train"], graphs["train"], ids, device),
                         torch.from_numpy(target[ids]).to(device))
            if not torch.isfinite(value):
                raise ValueError("nonfinite training loss")
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
        if not complete:
            stopped = "fit_time_cap"
            break
        prediction = predict(model, x["validation"], graphs["validation"], device, mean, scale)
        score = metrics(parts["validation"]["y"], prediction)
        history.append(dict(epoch=epoch + 1, **score))
        if score["auroc"] > best_score:
            best, best_score, stale = copy.deepcopy(model.state_dict()), score["auroc"], 0
        else:
            stale += 1
        if epoch >= 14 and stale >= 10:
            stopped = "validation_patience"
            break
    if best is None:
        raise ValueError("no complete confirmation epoch")
    model.load_state_dict(best)
    prediction = predict(model, x["validation"], graphs["validation"], device, mean, scale)
    torch.save({k: v.cpu() for k, v in best.items()}, out / "weights.pt")
    np.savez(out / "validation_predictions.npz", prediction=prediction, entity_id=parts["validation"]["entity_id"])
    result = dict(schema="minimol_b3db_confirmation_v1", family=selected["family"], size=selected["size"],
                  seed=47, parameters=sum(p.numel() for p in model.parameters()), history=history,
                  status="CONFIRMATION_COMPLETE" if len(history) >= 5 else "INSUFFICIENT_EPOCHS",
                  validation=metrics(parts["validation"]["y"], prediction),
                  fit_seconds=time.monotonic() - start, stop=stopped, holdout_scored=False,
                  screen_report_sha256=config["screen_report_sha256"], automatic_publication=False,
                  files={p.name: sha256_file(p) for p in out.iterdir()})
    write_json(out / "report.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    args = parser.parse_args(argv)
    print(json.dumps(run(args.config, args.out, args.device), indent=2))


if __name__ == "__main__":
    main()

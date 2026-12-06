"""Verify all18fresh CYP fits,TRAIN normalizers,VAL selection and numeric-control replay."""

import argparse

import numpy as np
import torch

from minimol import cyp_inference as native
from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_cyp_data import load
from minimol.research_cyp_train import metrics, protocol
from minimol.tracking import sha256_file


def files(root, report):
    for name, digest in report["files"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or sha256_file(path) != digest:
            raise ValueError("CYP artifact changed")


def verify(config, out):
    c = read_json(config)
    if c["schema"] != "minimol_cyp_verification_protocol_v1" or list(c["runs"]) != native.ENDPOINTS:
        raise ValueError("all six fixed training runs required")
    for path, digest in c["pins"].items():
        if sha256_file(WORKSPACE / path) != digest:
            raise ValueError("CYP verification dependency changed")
    p = protocol(WORKSPACE / c["training_protocol"])
    reports = {}
    errors = {}
    torch.set_num_threads(2)
    for endpoint, path in c["runs"].items():
        root = (WORKSPACE / path).resolve()
        if not root.is_relative_to((WORKSPACE / "artifacts").resolve()):
            raise ValueError("local training cache required")
        r = read_json(root / "report.json")
        files(root, r)
        if (
            r["schema"] != "minimol_cyp_endpoint_training_v1"
            or r["status"] != "COMPLETED_THREE_SEEDS_AND_CONTROLS"
            or r["endpoint"] != endpoint
            or r["protocol_sha256"] != sha256_file(WORKSPACE / c["training_protocol"])
            or r["test_targets_read"]
        ):
            raise ValueError("complete pre-test fresh CYP run required")
        dr, parts = load(p["data"], endpoint)
        x, y, _ = parts["train"]
        vx, vy, vf = parts["validation"]
        state = native.normalization(x, y)
        if read_json(root / "normalization.json") != state:
            raise ValueError("TRAIN-only normalizer mismatch")
        nv = native.normalize(vx, state)
        with np.load(root / "validation_predictions.npz", allow_pickle=False) as z:
            if not np.array_equal(z["record_id"], vf.record_id.to_numpy(str)):
                raise ValueError("VAL prediction alignment mismatch")
            pred = {name: z[name].copy() for name in z.files if name != "record_id"}
        expected = {
            "train_prior",
            "logistic",
            "extra_trees",
            "seed11",
            "seed29",
            "seed47",
            "ensemble",
        }
        if set(pred) != expected:
            raise ValueError("all models and controls required")
        scores = {name: metrics(vy, value) for name, value in pred.items()}
        if scores != r["validation"]:
            raise ValueError("CYP validation metrics mismatch")
        selected = max(["logistic", "extra_trees"], key=lambda name: scores[name][dr["primary"]])
        if selected != r["selected_control"]:
            raise ValueError("primary control must be selected by VAL only")
        with np.load(root / "controls.npz", allow_pickle=False) as z:
            arrays = {k: z[k].copy() for k in z.files}
        controls = native.control_predictions(arrays, nv)
        for name, value in controls.items():
            np.testing.assert_allclose(value, pred[name], atol=1e-12, rtol=0)
        np.testing.assert_array_equal(
            pred["train_prior"], np.full(len(vy), state["train_positive_prior"])
        )
        np.testing.assert_array_equal(
            pred["ensemble"], np.mean([pred[f"seed{s}"] for s in native.SEEDS], axis=0)
        )
        for seed in native.SEEDS:
            folder = root / f"seed{seed}"
            card = read_json(folder / "report.json")
            files(folder, card)
            history = read_json(folder / "history.json")
            if (
                card["status"] != "COMPLETED_FIXED_RECIPE"
                or not card["fresh_initialization"]
                or card["test_targets_read"]
                or card["seed"] != seed
            ):
                raise ValueError("completed fresh-only seed required")
            best = max(history, key=lambda h: h[dr["primary"]])
            if (
                card["best_epoch"] != best["epoch"]
                or card["completed_epochs"] != len(history)
                or [h["epoch"] for h in history] != list(range(1, len(history) + 1))
                or card["optimizer_steps"]
                != len(history) * ((len(x) + p["batch"] - 1) // p["batch"])
            ):
                raise ValueError("full-epoch/step/selection mismatch")
            net = native.Network()
            net.load_state_dict(
                torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
            )
            if sum(v.numel() for v in net.parameters()) != card["parameters"]:
                raise ValueError("parameter count mismatch")
            replay = native.probabilities(net, nv[:32], state)
            error = float(np.max(np.abs(replay - pred[f"seed{seed}"][:32])))
            if error > 1e-5:
                raise ValueError("CPU CYP replay mismatch")
            errors[f"{endpoint}_{seed}"] = error
        reports[endpoint] = dict(
            primary=dr["primary"],
            selected_control=selected,
            ensemble=scores["ensemble"],
            control=scores[selected],
            run=path,
            report_sha256=sha256_file(root / "report.json"),
        )
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    write_json(out / "protocol.json", c)
    result = dict(
        schema="minimol_cyp_development_verified_v1",
        status="PASS_18_MODELS_AND_12_CONTROLS",
        endpoints=reports,
        cpu_replay_max_absolute_errors=errors,
        test_targets_read=False,
        automatic_publication=False,
    )
    write_json(out / "report.json", result)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    verify(args.config, args.out)


if __name__ == "__main__":
    main()

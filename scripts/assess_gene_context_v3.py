"""Assess fixed paired recipes plus separate RC averaging and zero-branch diagnostics."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import brier_score_loss, f1_score
from train_gene_context_v3 import predict_32k
from train_gene_warmup_v1 import metrics, predict

from minimol.agent_rna import sha
from minimol.carbon_training_data import write
from minimol.gene_context_model import GeneContext
from minimol.gene_warmup_model import GeneWarmup


def restored_rc(probabilities):
    return probabilities[:, ::-1, ::-1].copy()


def checked_metrics(predictions, labels, codes, offsets):
    value = metrics(predictions, labels, codes, offsets)
    yy, pp = [[], []], [[], []]
    for i, offset in enumerate(offsets):
        mask = np.array(codes[i, offset : offset + 16384] < 4)
        mask[:256], mask[-256:] = False, False
        for strand in range(2):
            yy[strand].append(labels[i, strand, offset : offset + 16384][mask])
            pp[strand].append(predictions[i, strand, mask].astype(np.float64))
    f1, brier = [], []
    for strand in range(2):
        truth, prob = np.concatenate(yy[strand]), np.concatenate(pp[strand])
        f1.append(f1_score(truth, prob >= 0.5, zero_division=0))
        brier.append(brier_score_loss(truth, prob))
    if (
        abs(np.mean(f1) - value["macro_f1"]) > 1e-12
        or abs(np.mean(brier) - value["macro_brier"]) > 1e-12
    ):
        raise ValueError("independent sklearn replay mismatch")
    return value


def assess(out):
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 4 * 1024**3:
        raise ValueError("4GiB free host GPU required for assessment")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    validation = Path("artifacts/gene_warmup_v1/data")
    codes = np.load(validation / "validation_codes.npy", mmap_mode="r")
    labels = np.load(validation / "validation_labels.npy", mmap_mode="r")
    offsets = json.loads((validation / "validation_offsets.json").read_text())
    rc_codes = np.array([3, 2, 1, 0, 4], np.uint8)[codes[:, ::-1]].copy()
    rc_labels = labels[:, ::-1, ::-1].copy()
    rc_offsets = [98304 - offset - 16384 for offset in offsets]
    results, recipes, run_reports = {}, {}, {}
    for variant in ["control", "recurrent"]:
        config = Path(f"configs/research/gene_context_{variant}_v3.json")
        p = json.loads(config.read_text())
        root = Path("artifacts/gene_context_v3") / variant
        r = json.loads((root / "report.json").read_text())
        if r["config_sha256"] != sha(config) or r["model_sha256"] != sha(root / "best.pt"):
            raise ValueError("frozen run identity mismatch")
        for path, digest in p["code_sha256"].items():
            if sha(path) != digest:
                raise ValueError("executed code changed")
        recipes[variant], run_reports[variant] = p, r
        model = (GeneContext() if variant == "recurrent" else GeneWarmup()).cuda().eval()
        state = torch.load(root / "best.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        candidate = {}
        for length, native_file in [
            (16384, "validation_predictions.npz"),
            (32768, "validation_32k_predictions.npz"),
        ]:
            native = np.load(root / native_file, allow_pickle=False)["probabilities"]
            reversed_prediction = (
                predict(model, rc_codes, rc_labels, rc_offsets)
                if length == 16384
                else predict_32k(model, rc_codes, rc_offsets)
            )
            rc = restored_rc(reversed_prediction)
            average = (native + rc) / 2
            name = f"{variant}_rc_average_{length}"
            np.savez_compressed(out / f"{name}.npz", probabilities=average)
            candidate[str(length)] = dict(
                native=checked_metrics(native, labels, codes, offsets),
                rc_average=checked_metrics(average, labels, codes, offsets),
                mean_absolute_rc_disagreement=float(np.abs(native - rc).mean()),
                prediction_sha256=sha(out / f"{name}.npz"),
                inference_passes=2,
                checkpoint_parameters=r["parameters"],
                selection="secondary diagnostic, no checkpoint/threshold fitting",
            )
        if variant == "recurrent":
            del model
            torch.cuda.empty_cache()
            model = GeneWarmup().cuda().eval()
            model.load_state_dict(
                {
                    k: v
                    for k, v in state.items()
                    if not k.startswith(("token_embedding.", "recurrent.", "token_head."))
                }
            )
            for length, value in [
                (16384, predict(model, codes, labels, offsets)),
                (32768, predict_32k(model, codes, offsets)),
            ]:
                path = out / f"recurrent_without_branch_{length}.npz"
                np.savez_compressed(path, probabilities=value)
                candidate[str(length)]["same_checkpoint_without_branch"] = checked_metrics(
                    value, labels, codes, offsets
                )
        results[variant] = candidate
        del model
        torch.cuda.empty_cache()
    comparable_keys = [
        "data_report_sha256",
        "parent_checkpoint_sha256",
        "seed",
        "lr",
        "max_steps",
        "eval_every",
        "batch_by_length",
    ]
    if any(recipes["control"][key] != recipes["recurrent"][key] for key in comparable_keys):
        raise ValueError("paired recipe inputs differ")
    equal_steps = (
        run_reports["control"]["steps_completed"] == run_reports["recurrent"]["steps_completed"]
    )
    winner = max(
        run_reports,
        key=lambda variant: (
            run_reports[variant]["validation"]["macro_f1"],
            -run_reports[variant]["validation"]["macro_brier"],
        ),
    )
    write(
        out / "report.json",
        dict(
            status="COMPLETE_PAIRED_DEVELOPMENT_AND_SECONDARY_DIAGNOSTICS",
            primary_winner=winner,
            equal_steps_completed=equal_steps,
            results=results,
            native_delta_recurrent_minus_control=run_reports["recurrent"]["validation"]["macro_f1"]
            - run_reports["control"]["validation"]["macro_f1"],
            run_report_sha256={
                v: sha(Path("artifacts/gene_context_v3") / v / "report.json") for v in run_reports
            },
            independent_sklearn_metric_replay=True,
            independent_test=False,
            threshold_fitted=False,
            rc_averaging="fixed probability average, two forward passes, same weights; secondary development diagnostic",
            zero_branch="post-training intervention on selected recurrent checkpoint, not a separately trained architecture",
            carbon_reference_f1=0.9903626668486489,
            primary_context_bp=16384,
            comparison="recipe-level with higherLR for new branch; not architecture-only or matched pretraining",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    assess(parser.parse_args().out)

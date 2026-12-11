"""Frozen-checkpoint RC averaging after broader TRAIN; no fitting or new test."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from assess_gene_context_v3 import checked_metrics, restored_rc
from train_gene_context_v3 import predict_32k
from train_gene_warmup_v1 import predict

from minimol.agent_rna import sha
from minimol.carbon_training_data import write
from minimol.gene_context_model import GeneContext


def assess(config, run, out):
    p = json.loads(Path(config).read_text())
    run, out = Path(run), Path(out)
    r = json.loads((run / "report.json").read_text())
    if r["config_sha256"] != sha(config) or r["model_sha256"] != sha(run / "best.pt"):
        raise ValueError("frozen run identity mismatch")
    for path, digest in p["code_sha256"].items():
        if sha(path) != digest:
            raise ValueError("executed code changed")
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 4 * 1024**3:
        raise ValueError("4GiB free host GPU required")
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    model = GeneContext().cuda().eval()
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=True))
    validation = Path("artifacts/gene_warmup_v1/data")
    codes = np.load(validation / "validation_codes.npy", mmap_mode="r")
    labels = np.load(validation / "validation_labels.npy", mmap_mode="r")
    offsets = json.loads((validation / "validation_offsets.json").read_text())
    reverse = np.array([3, 2, 1, 0, 4], np.uint8)[codes[:, ::-1]].copy()
    reverse_y = labels[:, ::-1, ::-1].copy()
    reverse_offsets = [98304 - offset - 16384 for offset in offsets]
    results = {}
    for length, filename in [
        (16384, "validation_predictions.npz"),
        (32768, "validation_32k_predictions.npz"),
    ]:
        native = np.load(run / filename, allow_pickle=False)["probabilities"]
        rc = (
            predict(model, reverse, reverse_y, reverse_offsets)
            if length == 16384
            else predict_32k(model, reverse, reverse_offsets)
        )
        average = (native + restored_rc(rc)) / 2
        path = out / f"recurrent_rc_average_{length}.npz"
        np.savez_compressed(path, probabilities=average)
        results[str(length)] = dict(
            native=checked_metrics(native, labels, codes, offsets),
            rc_average=checked_metrics(average, labels, codes, offsets),
            inference_passes=2,
            checkpoint_parameters=r["parameters"],
            prediction_sha256=sha(path),
        )
    write(
        out / "report.json",
        dict(
            status="COMPLETE_EXPANDED_TRAIN_SECONDARY_RC_ASSESSMENT",
            run_report_sha256=dict(recurrent=sha(run / "report.json")),
            results=dict(recurrent=results),
            independent_sklearn_metric_replay=True,
            independent_test=False,
            threshold_fitted=False,
            rc_averaging="fixed probability average, two forward passes, same weights; secondary development diagnostic",
            reserved_sources_labels_read=False,
            carbon_reference_f1=0.9903626668486489,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    assess(args.config, args.run, args.out)

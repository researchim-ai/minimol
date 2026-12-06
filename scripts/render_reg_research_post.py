#!/usr/bin/env python3
"""Render a shareable public-test figure from verified prediction artifacts."""

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/minimol-post-mpl")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from minimol.evaluation.decision_repair import verify_receipts
from minimol.evaluation.reg_ensemble_metrics import paired_interval, regression_metrics
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import atomic_json


def verified(root):
    _, status = verify_receipts(root)
    report = json.loads((root / "report.json").read_text())
    if status["status"] != "completed":
        raise ValueError("completed benchmark required")
    for file, digest in report["output_hashes"].items():
        if sha256_file(file) != digest:
            raise ValueError("benchmark prediction changed: " + file)
    return report


def main():
    root = Path("artifacts/reg_dual_public_benchmark_v1")
    current = verified(root)
    old_root = Path("artifacts/reg_encoder_mix20_benchmark_v1")
    old = verified(old_root)
    with np.load(root / "test_malinois.npz") as ref:
        reference = {k: ref[k].copy() for k in ref.files}
    items = [
        dict(
            key="compact_anchor",
            label="Компактная",
            path=old_root / "test_candidate.npz",
            parameters=old["models"]["candidate"]["parameters"],
            color="#2563a6",
        ),
        dict(
            key="malinois",
            label="Malinois",
            path=root / "test_malinois.npz",
            parameters=current["parameters"]["malinois"],
            color="#575757",
        ),
        dict(
            key="mixture",
            label="Смесь с Malinois",
            path=root / "test_mixture.npz",
            parameters=current["parameters"]["mixture"],
            color="#b26a17",
        ),
    ]
    if current["student_eligible_from_validation"]:
        items.append(
            dict(
                key="student",
                label="Студент: полный train",
                path=root / "test_student.npz",
                parameters=current["parameters"]["student"],
                color="#288268",
            )
        )
    rows = []
    baseline_error = np.abs(reference["mu"] - reference["y"]).mean(1)
    for item in items:
        with np.load(item["path"]) as a:
            if not np.array_equal(
                a["sequence_hash"], reference["sequence_hash"]
            ) or not np.array_equal(a["y"], reference["y"]):
                raise ValueError("figure requires identical rows, assays and target precision")
            metric = regression_metrics(a["mu"], a["y"])
            interval = paired_interval(
                np.abs(a["mu"] - a["y"]).mean(1), baseline_error, reference["locus_group"]
            )
        rows.append(
            {k: str(v) if isinstance(v, Path) else v for k, v in item.items()}
            | dict(metrics=metric, interval=interval, prediction_sha256=sha256_file(item["path"]))
        )
    out = Path("docs/posts/assets")
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(12, 5.5), gridspec_kw={"width_ratios": [1, 1.25]}
    )
    baseline = next(r["metrics"]["macro_mae"] for r in rows if r["key"] == "malinois")
    left.axhline(baseline, color="#a0a0a0", linestyle="--", linewidth=0.8)
    for r in rows:
        x, y = r["parameters"] / 1e6, r["metrics"]["macro_mae"]
        left.scatter(x, y, s=72, color=r["color"], zorder=3)
        offsets = {
            "compact_anchor": (0, 24),
            "malinois": (0, -38),
            "mixture": (-10, 24),
            "student": (0, -38),
        }
        left.annotate(
            f"{r['label']}\nMAE {y:.5f}",
            (x, y),
            xytext=offsets[r["key"]],
            textcoords="offset points",
            ha="center",
            fontsize=9,
            color=r["color"],
            arrowprops=dict(arrowstyle="-", lw=0.6, color=r["color"]),
        )
    left.set_xlabel("Параметры, млн")
    left.set_ylabel("Средняя MAE, log₂FC (меньше — лучше)")
    left.set_title("Размер и ошибка на одних последовательностях", fontsize=11, pad=12)
    left.set_xlim(0.6, 9.3)
    ys = [r["metrics"]["macro_mae"] for r in rows]
    span = max(ys) - min(ys)
    left.set_ylim(min(ys) - max(0.007, span * 0.4), max(ys) + max(0.007, span * 0.4))
    left.set_xticks([2, 4, 6, 8])
    left.grid(axis="y", alpha=0.18)
    comparisons = [r for r in rows if r["key"] != "malinois"]
    for i, r in enumerate(comparisons):
        ci = r["interval"]["descriptive_locus_bootstrap_CI95"]
        value = r["interval"]["candidate_minus_reference"]
        right.errorbar(
            value,
            i,
            xerr=np.array([[value - ci[0]], [ci[1] - value]]),
            fmt="o",
            capsize=4,
            color=r["color"],
            markersize=6,
        )
    right.axvline(0, color="#777777", linestyle="--", linewidth=0.9)
    right.set_yticks(
        range(len(comparisons)),
        [f"{r['label']}\n{r['parameters'] / 1e6:.2f} млн" for r in comparisons],
    )
    right.invert_yaxis()
    right.set_ylim(len(comparisons) - 0.5, -0.5)
    right.set_title("Разница MAE с Malinois и описательный CI95", fontsize=11, pad=12)
    right.set_xlabel("Δ MAE к Malinois, log₂FC (левее — лучше)")
    right.grid(axis="x", alpha=0.18)
    fig.suptitle("Minimol: качество и размер моделей", fontsize=16, fontweight="bold", y=0.98)
    fig.text(
        0.5,
        0.065,
        "MPRA log₂FC · K562 / HepG2 / SK-N-SH · test chr7/13 · 62 582 последовательности",
        ha="center",
        fontsize=9,
    )
    fig.text(
        0.5,
        0.025,
        "Парный bootstrap по локусам, 2000 повторов. Публичный test использовался ранее; это не независимый holdout.",
        ha="center",
        fontsize=8,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.105, 1, 0.93), w_pad=2)
    for suffix in ["png", "svg"]:
        fig.savefig(out / f"minimol-public-test.{suffix}", dpi=200, facecolor="white")
    plt.close(fig)
    atomic_json(
        out / "minimol-public-test.sources.json",
        dict(
            scope="previously inspected public test, no test-based selection",
            rows=len(reference["y"]),
            models=rows,
            benchmark_sha256=sha256_file(root / "report.json"),
        ),
    )
    print(
        json.dumps(
            dict(status="rendered", png=str(out / "minimol-public-test.png"), models=len(rows))
        )
    )


if __name__ == "__main__":
    main()

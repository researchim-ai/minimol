"""Fixed projection experiment using only prior TRAIN rows; whole-protein development folds."""

import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from minimol.agent_rna import sha
from minimol.carbon_lab import write
from minimol.fluoro_model import network
from minimol.fluoro_projection import fit_projection, project

CONFIG = Path("configs/research/fluoro_protein_cv_v1.json")


def corr(a, b):
    value = float(spearmanr(a, b).statistic)
    if not np.isfinite(value):
        raise ValueError("finite development Spearman required")
    return value


def infer(model, x):
    model.eval()
    values = []
    with torch.inference_mode():
        for start in range(0, len(x), 2048):
            values.append(
                model(torch.from_numpy(x[start : start + 2048]).cuda()).squeeze(-1).cpu().numpy()
            )
    return np.concatenate(values)


def run():
    c = json.loads(CONFIG.read_text())
    for path, digest in c["pins"].items():
        if sha(path) != digest:
            raise ValueError("preregistered inputs/code changed")
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 2 * 1024**3:
        raise ValueError("explicit GPU0 with2GiB free required")
    root = Path(c["out"])
    root.mkdir(parents=True, exist_ok=False)
    write(root / "status.json", dict(status="RUNNING"))
    torch.set_num_threads(2)
    x = np.load(c["inputs"]["features"])
    raw_y = np.load(c["inputs"]["raw_targets"])
    a = np.load(c["inputs"]["assays"])
    if set(np.unique(a)) != {0, 1} or len(x) != 50400:
        raise ValueError("only the two prior TRAIN protein cohorts admitted")
    jobs = []
    tick = time.monotonic()
    for heldout in [0, 1]:
        train = a != heldout
        valid = ~train
        ordered = np.sort(raw_y[train])
        y = (
            (
                np.searchsorted(ordered, raw_y[train], "left")
                + np.searchsorted(ordered, raw_y[train], "right")
            )
            / (2 * len(ordered))
        ).astype(np.float32)
        fold = root / f"heldout_{heldout}"
        fold.mkdir()
        base = fit_projection(x[train], "train_zscore")
        nx = project(x[train], base)
        nv = project(x[valid], base)
        with threadpool_limits(limits=2):
            ridge = Ridge(alpha=10, solver="lsqr", tol=1e-4, max_iter=500).fit(nx, y)
            trees = ExtraTreesRegressor(
                n_estimators=64,
                max_depth=12,
                min_samples_leaf=8,
                max_features=0.5,
                n_jobs=2,
                random_state=11,
            ).fit(nx, y)
        controls = dict(
            ridge=ridge.predict(nv),
            extra_trees=trees.predict(nv),
            negative_mutation_count=-x[valid, -5],
        )
        np.savez_compressed(fold / "controls.npz", **controls)
        write(fold / "controls.json", {name: corr(raw_y[valid], p) for name, p in controls.items()})
        for variant in c["variants"]:
            state = fit_projection(x[train], variant)
            tx = project(x[train], state)
            vx = project(x[valid], state)
            for seed in c["seeds"]:
                if time.monotonic() - tick > c["total_wall_seconds"]:
                    raise TimeoutError("fixed development suite wall budget exceeded")
                out = fold / f"{variant}_seed{seed}"
                out.mkdir()
                torch.manual_seed(seed)
                rng = np.random.default_rng(seed)
                model = network().cuda()
                opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
                start = time.monotonic()
                for step in range(c["updates"]):
                    if time.monotonic() - start > c["fit_seconds"]:
                        raise TimeoutError("incomplete fixed-update fit; not comparable")
                    ids = rng.choice(len(tx), c["batch"], replace=True)
                    model.train()
                    opt.zero_grad(set_to_none=True)
                    prediction = model(torch.from_numpy(tx[ids]).cuda()).squeeze(-1)
                    loss = torch.nn.functional.mse_loss(prediction, torch.from_numpy(y[ids]).cuda())
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
                    opt.step()
                values = infer(model, vx)
                torch.save(
                    copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()}),
                    out / "weights.pt",
                )
                np.save(out / "predictions.npy", values)
                np.savez_compressed(
                    out / "projection.npz", **{k: v for k, v in state.items() if k != "variant"}
                )
                result = dict(
                    heldout_protein=heldout,
                    variant=variant,
                    seed=seed,
                    updates=c["updates"],
                    parameters=85377,
                    train_rows=int(train.sum()),
                    validation_rows=int(valid.sum()),
                    spearman=corr(raw_y[valid], values),
                    seconds=time.monotonic() - start,
                    path=str(out),
                    projection=variant,
                )
                write(out / "report.json", result)
                jobs.append(result)
    variants = {
        v: float(np.mean([r["spearman"] for r in jobs if r["variant"] == v])) for v in c["variants"]
    }
    selected = max(c["variants"], key=lambda v: variants[v])
    if any(sha(p) != digest for p, digest in c["pins"].items()):
        raise ValueError("executed input/code identity changed")
    report = dict(
        status="COMPLETE_TRAIN_ONLY_TWO_PROTEIN_PROJECTION_DEVELOPMENT",
        jobs=jobs,
        mean_spearman=variants,
        selected_projection=selected,
        total_seconds=time.monotonic() - tick,
        protein_folds=2,
        seeds=c["seeds"],
        consumed_q8wtc7_read=False,
        consumed_sarkisyan_read=False,
        prior_inner_validation_read=False,
        independent_test=False,
        heldout_family=False,
        config_sha256=sha(CONFIG),
        runner_sha256=sha(__file__),
        scope="Development selection on two original TRAIN proteins only; not new external superiority",
    )
    write(root / "report.json", report)
    (root / "status.json").unlink()
    write(root / "status.json", dict(status="COMPLETE"))
    print(json.dumps(dict(selected_projection=selected, mean_spearman=variants)))


if __name__ == "__main__":
    run()

"""Fixed two-arm development screen; no raw shard or TEST-target reads."""

import json
import time
from pathlib import Path

import numpy as np
import torch

from minimol.agent_rna import sha
from minimol.carbon_lab import write
from minimol.fluoro_data import reconstruct
from minimol.lab_runtime import numeric_predict
from minimol.protein_stability import metrics
from minimol.stability_candidates import (
    additive_network,
    residual_network,
    select_candidate,
    site_features,
)

CONFIG = Path("configs/research/stability_candidates_v1.json")


def run():
    c = json.loads(CONFIG.read_text())
    if c["arms"] != ["residual", "additive"] or c["seeds"] != [11, 29, 47]:
        raise ValueError("fixed two-arm, three-seed development screen required")
    for path, digest in c["pins"].items():
        if sha(path) != digest:
            raise ValueError(f"frozen input/runtime changed: {path}")
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 2 * 1024**3:
        raise ValueError("GPU0 with2GiB available required")
    root = Path(c["out"])
    root.mkdir(parents=True, exist_ok=False)
    write(root / "started.json", dict(status="RUNNING", protocol_sha256=sha(CONFIG)))
    torch.set_num_threads(2)
    data = Path(c["data"])
    lock = json.loads((data / "split_lock.json").read_text())
    arrays = {}
    ridge = {}
    with np.load(c["ridge"], allow_pickle=False) as archive:
        linear = {key: archive[key].copy() for key in archive.files}
    np.savez_compressed(root / "ridge.npz", **linear)
    for role in ["train", "validation"]:
        x = np.load(data / f"{role}_features.npy")
        y = np.load(data / f"{role}_targets.npy")
        a = np.load(data / f"{role}_assays.npy")
        rows = json.loads((data / f"{role}_rows.json").read_text())
        sites, masks = [], []
        for row in rows:
            if lock["roles"][row["assay"]] != role:
                raise ValueError("role membership mismatch")
            ref = lock["assays"][row["assay"]]["target_seq"]
            seq, _ = reconstruct(ref, row["mutant"])
            site, mask = site_features(ref, seq)
            sites.append(site)
            masks.append(mask)
        ridge[role] = numeric_predict(linear, x, "linear", False).astype(np.float32)
        arrays[role] = dict(x=x, y=y, a=a, site=np.stack(sites), mask=np.stack(masks))
    train, val = arrays["train"], arrays["validation"]
    _, inverse, counts = np.unique(train["a"], return_inverse=True, return_counts=True)
    weights = (len(inverse) / (len(counts) * counts[inverse])).astype(np.float32)
    scales = dict(
        residual=float((train["y"] - ridge["train"]).std(dtype=np.float64)),
        additive=float(train["y"].std(dtype=np.float64)),
    )
    if any(not np.isfinite(v) or v < 1e-6 for v in scales.values()):
        raise ValueError("finite nonconstant TRAIN scales required")
    gpu = {
        role: {k: torch.from_numpy(v).cuda() for k, v in values.items() if k != "a"}
        for role, values in arrays.items()
    }
    weight = torch.from_numpy(weights).cuda()
    predictions, reports, sizes = {}, {}, {}
    tick = time.monotonic()
    for arm in c["arms"]:
        target = (train["y"] - ridge["train"]) if arm == "residual" else train["y"]
        target = torch.from_numpy((target / scales[arm]).astype(np.float32)).cuda()
        for seed in c["seeds"]:
            torch.manual_seed(seed)
            model = (residual_network() if arm == "residual" else additive_network()).cuda()
            sizes[arm] = sum(p.numel() for p in model.parameters())
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=c["learning_rate"], weight_decay=0.0001
            )
            for step in range(c["updates"]):
                if time.monotonic() - tick > c["wall_seconds"]:
                    raise TimeoutError("fixed screen wall budget exceeded")
                ids = torch.randint(len(train["y"]), (c["batch"],), device="cuda")
                model.train()
                optimizer.zero_grad(set_to_none=True)
                pred = (
                    model(gpu["train"]["x"][ids]).squeeze(-1)
                    if arm == "residual"
                    else model(gpu["train"]["site"][ids], gpu["train"]["mask"][ids])
                )
                loss = (((pred - target[ids]) ** 2) * weight[ids]).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
                optimizer.step()
            model.eval()
            parts = []
            with torch.inference_mode():
                for start in range(0, len(val["y"]), 4096):
                    sl = slice(start, start + 4096)
                    parts.append(
                        (
                            model(gpu["validation"]["x"][sl]).squeeze(-1)
                            if arm == "residual"
                            else model(gpu["validation"]["site"][sl], gpu["validation"]["mask"][sl])
                        )
                        .cpu()
                        .numpy()
                    )
            values = np.concatenate(parts) * scales[arm]
            if arm == "residual":
                values += ridge["validation"]
            name = f"{arm}_seed{seed}"
            predictions[name] = values
            reports[name] = metrics(val["y"], values, val["a"])
            torch.save({k: v.cpu() for k, v in model.state_dict().items()}, root / f"{name}.pt")
        name = f"{arm}_mean"
        predictions[name] = np.mean([predictions[f"{arm}_seed{s}"] for s in c["seeds"]], axis=0)
        reports[name] = metrics(val["y"], predictions[name], val["a"])
        print(json.dumps({name: reports[name]}), flush=True)
    predictions["ridge"] = ridge["validation"]
    reports["ridge"] = metrics(val["y"], predictions["ridge"], val["a"])
    previous = json.loads(Path(c["previous_report"]).read_text())
    for key in ["macro_mae", "macro_spearman"]:
        if abs(reports["ridge"][key] - previous["reports"]["ridge"][key]) > 1e-6:
            raise ValueError("matched frozen Ridge replay mismatch")
    selected = select_candidate(reports, reports["ridge"], c["rho_tolerance"])
    np.savez_compressed(root / "validation_predictions.npz", **predictions)
    write(
        root / "report.json",
        dict(
            schema="minimol_stability_candidates_v1",
            reports=reports,
            selected_candidate=selected,
            train_scales=scales,
            neural_parameters=sizes,
            linear_parameters=602,
            seeds=c["seeds"],
            seconds=time.monotonic() - tick,
            protocol_sha256=sha(CONFIG),
            test_assessed=False,
            release_promoted=False,
            training_fits=len(c["arms"]) * len(c["seeds"]),
            source_notice="LICENSES/Protein_Stability_v1.md",
            weights_license="Apache-2.0",
            gpu=torch.cuda.get_device_name(0),
            torch_version=torch.__version__,
            numpy_version=np.__version__,
        ),
    )
    write(root / "completion.json", dict(status="COMPLETED_DEVELOPMENT_ONLY"))
    write(
        root / "manifest.json", dict(files={p.name: sha(p) for p in root.iterdir() if p.is_file()})
    )
    print(json.dumps(dict(selected=selected, seconds=time.monotonic() - tick)), flush=True)


if __name__ == "__main__":
    run()

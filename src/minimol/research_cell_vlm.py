"""Closed-vocabulary cell image/text retrieval pilot,not a generative VLM."""

import argparse
import hashlib
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score
from torch import nn
from torch.nn import functional as F

from minimol.hub.core import cache_destination, read_json, write_json
from minimol.research_gb1 import setup
from minimol.research_specs import workspace_path
from minimol.tracking import sha256_file

CLASSES = [
    "basophil",
    "eosinophil",
    "erythroblast",
    "immature granulocytes(myelocytes, metamyelocytes and promyelocytes)",
    "lymphocyte",
    "monocyte",
    "neutrophil",
    "platelet",
]
PROMPTS = [f"an image of {name}" for name in CLASSES]
ALPHABET = " abcdefghijklmnopqrstuvwxyz(),"
SEEDS = [11, 29, 47]


def text_codes(texts):
    if not texts or any(t not in PROMPTS for t in texts):
        raise ValueError("only eight published cell-type prompts supported;no open vocabulary")
    out = np.zeros((len(texts), max(len(t) for t in PROMPTS)), np.int64)
    lengths = []
    for i, t in enumerate(texts):
        lengths.append(len(t))
        out[i, : len(t)] = [ALPHABET.index(c) + 1 for c in t]
    return torch.from_numpy(out), torch.tensor(lengths)


def image_array(images):
    a = np.asarray(images)
    if a.dtype != np.uint8 or a.ndim != 4 or a.shape[1:] != (28, 28, 3) or len(a) == 0:
        raise ValueError("nonempty exact uint8 RGB28x28 images required;no implicit resizing")
    return a


def prepare(source, out):
    source = workspace_path(source, "data/raw")
    r = read_json(source / "report.json")
    path = source / "bloodmnist.npz"
    if r.get("schema") != "minimol_bloodmnist_source_v1" or sha256_file(path) != r["sha256"]:
        raise ValueError("reviewed pinned BloodMNIST source required")
    expected = {f"{s}_{k}.npy" for s in ["train", "val", "test"] for k in ["images", "labels"]}
    with zipfile.ZipFile(path) as z:
        if (
            set(z.namelist()) != expected
            or sum(x.file_size for x in z.infolist()) > 64 * 1024 * 1024
        ):
            raise ValueError("unexpected NPZ inventory/expanded size")
    parts = {}
    hashes = {}
    with np.load(path, allow_pickle=False) as data:
        for role, n in [("train", 11959), ("val", 1712), ("test", 3421)]:
            x = image_array(data[f"{role}_images"])
            y = np.asarray(data[f"{role}_labels"]).reshape(-1)
            if len(x) != n or len(y) != n or y.dtype.kind not in "iu" or set(y) != set(range(8)):
                raise ValueError("official role dimensions/classes mismatch")
            parts[role] = (x, y.astype(np.int64))
            hashes[role] = [hashlib.sha256(a.tobytes()).hexdigest() for a in x]
    held = set(hashes["val"]) | set(hashes["test"])
    owners = {}
    for h, y in zip(hashes["train"], parts["train"][1], strict=True):
        owners.setdefault(h, set()).add(int(y))
    retain = np.array([h not in held and len(owners[h]) == 1 for h in hashes["train"]])
    # Collapse redundant identical TRAIN images only;evaluation rows remain unchanged.
    seen = set()
    for i, h in enumerate(hashes["train"]):
        if h in seen:
            retain[i] = False
        seen.add(h)
    validation_retain = np.array([h not in set(hashes["test"]) for h in hashes["val"]])
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    for role, original in [("train", "train"), ("validation", "val"), ("test", "test")]:
        x, y = parts[original]
        if role == "train":
            x, y = x[retain], y[retain]
        elif role == "validation":
            x, y = x[validation_retain], y[validation_retain]
        if role == "test":
            np.savez_compressed(out / "test_inputs.npz", images=x)
            np.savez_compressed(out / "test_labels.npz", labels=y)
        else:
            np.savez_compressed(out / f"{role}.npz", images=x, labels=y)
    result = dict(
        schema="minimol_cell_vlm_data_v1",
        source_sha256=r["sha256"],
        classes=CLASSES,
        prompts=PROMPTS,
        counts=dict(train=int(retain.sum()), validation=int(validation_retain.sum()), test=3421),
        train_removed=int((~retain).sum()),
        validation_test_exact_pixel_overlap=len(set(hashes["val"]) & set(hashes["test"])),
        official_test_rows_unchanged=True,
        validation_removed=int((~validation_retain).sum()),
        official_validation_rows_unchanged=bool(validation_retain.all()),
        group_ids_available=False,
        patient_independence_verified=False,
        source_ingestion_label_QC=True,
        files={p.name: sha256_file(p) for p in out.iterdir()},
        code_sha256=sha256_file(__file__),
        rights="LOCAL_USE",
        publication=False,
        scope="BloodMNIST28RGB eight cell types;published image-level split,donor/slide IDs unavailable;closed vocabulary image/text retrieval,not generative captions,diagnosis or general VLM",
    )
    write_json(out / "report.json", result)
    return result


def load(path):
    root = workspace_path(path, "artifacts")
    r = read_json(root / "report.json")
    if (
        r.get("schema") != "minimol_cell_vlm_data_v1"
        or r["classes"] != CLASSES
        or r["prompts"] != PROMPTS
    ):
        raise ValueError("fixed cell image/text dataset required")
    for name, pin in r["files"].items():
        if Path(name).name != name or sha256_file(root / name) != pin:
            raise ValueError("cell dataset changed")
    return root, r


class ImageEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.SiLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.SiLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 96, 3, padding=1),
            nn.BatchNorm2d(96),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(96, 64),
        )

    def forward(self, x):
        return self.layers(x)


class CellModel(nn.Module):
    def __init__(self, kind="image_text"):
        super().__init__()
        self.kind = kind
        self.visual = ImageEncoder()
        if kind == "image_text":
            self.embedding = nn.Embedding(len(ALPHABET) + 1, 24, padding_idx=0)
            self.text = nn.GRU(24, 64, batch_first=True)
            self.log_scale = nn.Parameter(torch.tensor(2.3))
            self.bias = nn.Parameter(torch.zeros(8))
        elif kind == "vision_only":
            self.head = nn.Linear(64, 8)
        else:
            raise ValueError("fixed image_text/vision_only architecture required")

    def forward(self, x):
        image = self.visual(x)
        if self.kind == "vision_only":
            return self.head(image)
        codes, lengths = text_codes(PROMPTS)
        codes = codes.to(x.device)
        sequence, _ = self.text(self.embedding(codes))
        text = sequence[torch.arange(8, device=x.device), lengths.to(x.device) - 1]
        return (
            self.log_scale.exp().clamp(max=100)
            * F.normalize(image, dim=-1)
            @ F.normalize(text, dim=-1).T
            + self.bias
        )


def metrics(y, p):
    if (
        p.shape != (len(y), 8)
        or not np.isfinite(p).all()
        or not np.allclose(p.sum(1), 1, atol=1e-5)
    ):
        raise ValueError("aligned eight-class probabilities required")
    return dict(
        rows=len(y),
        accuracy=float(accuracy_score(y, p.argmax(1))),
        macro_f1=float(
            f1_score(y, p.argmax(1), labels=list(range(8)), average="macro", zero_division=0)
        ),
        macro_ovr_auroc=float(
            roc_auc_score(y, p, multi_class="ovr", average="macro", labels=list(range(8)))
        ),
        nll=float(log_loss(y, p, labels=list(range(8)))),
        multiclass_brier=float(np.square(p - np.eye(8)[y]).sum(1).mean()),
    )


def infer(model, images, device="cpu"):
    model.eval()
    out = []
    with torch.inference_mode():
        for i in range(0, len(images), 512):
            x = (
                torch.tensor(
                    images[i : i + 512].transpose(0, 3, 1, 2).copy(),
                    dtype=torch.float32,
                    device=device,
                )
                / 255.0
            )
            out.append(model(x).softmax(-1).cpu().numpy())
    return np.concatenate(out)


def protocol(path):
    p = read_json(path)
    expected = dict(
        schema="minimol_cell_vlm_protocol_v1",
        seeds=SEEDS,
        epochs=30,
        batch=256,
        lr=0.001,
        weight_decay=0.001,
        patience=8,
        min_epochs=15,
        selection="validation_nll",
        ensemble="fixed mean probabilities",
        weights=[1 / 3] * 3,
        validation_gate="all image_text seeds accuracy above TRAIN majority",
    )
    if any(p.get(k) != v for k, v in expected.items()) or set(p) != set(expected) | {
        "data",
        "data_report_sha256",
    }:
        raise ValueError("fixed cell pilot protocol required")
    root, r = load(p["data"])
    if sha256_file(root / "report.json") != p["data_report_sha256"]:
        raise ValueError("cell source pin changed")
    return p, root, r


def train(path, out, *, seed=11, kind="image_text", device="cpu", seconds=120):
    if seed not in SEEDS or not 1 <= seconds <= 120:
        raise ValueError("fixed seed and bounded budget required")
    setup(device)
    p, root, dr = protocol(path)
    with np.load(root / "train.npz", allow_pickle=False) as f:
        tx, ty = f["images"], f["labels"]
    with np.load(root / "validation.npz", allow_pickle=False) as f:
        vx, vy = f["images"], f["labels"]
    x = torch.from_numpy(tx.transpose(0, 3, 1, 2).copy())
    y = torch.tensor(ty, device=device)
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = CellModel(kind).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
    history = []
    best = None
    key = float("inf")
    best_epoch = 0
    started = time.monotonic()
    for epoch in range(1, 31):
        model.train()
        complete = True
        losses = []
        for ix in torch.randperm(len(x), generator=generator).split(256):
            if time.monotonic() - started >= seconds:
                complete = False
                break
            batch = x[ix].to(device, dtype=torch.float32) / 255.0
            # Reproducible flips preserve cell-type identity;no test statistics/augmentations.
            if torch.rand((), generator=generator) < 0.5:
                batch = batch.flip(-1)
            if torch.rand((), generator=generator) < 0.5:
                batch = batch.flip(-2)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(batch), y[ix.to(device)])
            if not torch.isfinite(loss):
                raise ValueError("nonfinite image/text loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
            losses.append(float(loss.detach()))
        if not complete:
            break
        m = metrics(vy, infer(model, vx, device))
        history.append(dict(epoch=epoch, loss=float(np.mean(losses)), validation=m))
        if m["nll"] < key:
            key = m["nll"]
            best_epoch = epoch
            best = {k: w.detach().cpu().clone() for k, w in model.state_dict().items()}
        if epoch >= 15 and epoch - best_epoch >= 8:
            break
    if best is None:
        raise ValueError("no complete epoch")
    model.load_state_dict(best)
    pred = infer(model, vx, device)
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    torch.save(best, out / "model.pt")
    np.savez_compressed(out / "validation_predictions.npz", probabilities=pred)
    r = dict(
        schema="minimol_cell_vlm_model_v1",
        kind=kind,
        seed=seed,
        parameters=sum(w.numel() for w in model.parameters()),
        device=device,
        completed_epochs=len(history),
        best_epoch=best_epoch,
        fit_seconds=time.monotonic() - started,
        history=history,
        validation=metrics(vy, pred),
        train_counts=np.bincount(ty, minlength=8).tolist(),
        weights_sha256=sha256_file(out / "model.pt"),
        code_sha256=sha256_file(__file__),
        protocol_sha256=sha256_file(path),
        classes=CLASSES,
        prompts=PROMPTS,
        test_labels_read=False,
        teacher_used=False,
        external_weights_used=False,
        rights="LOCAL_USE",
        publication=False,
        scope=dr["scope"],
    )
    write_json(out / "report.json", r)
    return r


def runtime(run):
    root = workspace_path(run, "artifacts")
    r = read_json(root / "report.json")
    if (
        r.get("schema") != "minimol_cell_vlm_model_v1"
        or r["code_sha256"] != sha256_file(__file__)
        or r["classes"] != CLASSES
        or sha256_file(root / "model.pt") != r["weights_sha256"]
    ):
        raise ValueError("cell model/runtime identity changed")
    model = CellModel(r["kind"])
    model.load_state_dict(torch.load(root / "model.pt", map_location="cpu", weights_only=True))
    model.eval()
    return model, r


def predict(run, records):
    setup("cpu")
    model, r = runtime(run)
    if not records:
        raise ValueError("nonempty image/text inputs required")
    images = []
    indices = []
    for row in records:
        if row.get("text") not in PROMPTS:
            raise ValueError("explicit supported cell-type prompt required")
        a = np.asarray(row["image"])
        if a.shape != (28, 28, 3) or a.dtype.kind not in "iu" or a.min() < 0 or a.max() > 255:
            raise ValueError("RGB28 integer pixels0..255 required;no silent resize")
        images.append(a.astype(np.uint8))
        indices.append(PROMPTS.index(row["text"]))
    p = infer(model, image_array(np.stack(images)))
    return [
        dict(
            class_name=CLASSES[int(v.argmax())],
            probabilities={c: float(z) for c, z in zip(CLASSES, v, strict=True)},
            queried_class=CLASSES[j],
            query_probability=float(v[j]),
            probability_scope="relative eight-class research score,not calibrated clinical probability",
            scope=r["scope"],
        )
        for v, j in zip(p, indices, strict=True)
    ]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser("prepare")
    q.add_argument("source")
    q.add_argument("--out", required=True)
    q = sub.add_parser("train")
    q.add_argument("protocol")
    q.add_argument("--out", required=True)
    q.add_argument("--seed", required=True, type=int)
    q.add_argument("--kind", choices=["image_text", "vision_only"], default="image_text")
    q.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    q.add_argument("--seconds", type=int, default=120)
    q = sub.add_parser("verify")
    q.add_argument("run")
    a = p.parse_args(argv)
    if a.command == "prepare":
        r = prepare(a.source, a.out)
    elif a.command == "train":
        r = train(a.protocol, a.out, seed=a.seed, kind=a.kind, device=a.device, seconds=a.seconds)
    else:
        r = dict(status="VERIFIED_CELL_VLM", parameters=runtime(a.run)[1]["parameters"])
    print(json.dumps(r, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

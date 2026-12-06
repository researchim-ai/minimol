"""Train-derived SNV neighbourhoods; teacher predictions never become measurements."""

import hashlib

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from minimol.training.reg_array_data import ArrayRegDataset
from minimol.training.reg_length_batches import RegLengthBatchSampler

SYMBOLS = np.frombuffer(b"ACGTN", dtype=np.uint8)
COMPLEMENT = bytes.maketrans(b"ACGTN", b"TGCAN")


def canonical_hash(dna):
    if isinstance(dna, str):
        dna = dna.encode("ascii")
    return hashlib.sha256(min(dna, dna.translate(COMPLEMENT)[::-1])).hexdigest()


def mutate_train(codes, lengths, blocked, seed=711, fraction=0.01):
    if not 0 < fraction <= 0.05 or len(codes) != len(lengths):
        raise ValueError("aligned inputs and conservative SNV fraction required")
    if (
        codes.ndim != 2
        or np.any(codes > 4)
        or np.any(np.asarray(lengths) < 1)
        or np.any(np.asarray(lengths) > codes.shape[1])
    ):
        raise ValueError("valid nonempty ACGTN codes and lengths required")
    result = np.array(codes, dtype=np.uint8, copy=True)
    counts = np.zeros(len(codes), dtype=np.int32)
    used = set(blocked)
    # Every original train sequence is blocked, including reverse complements.
    used.update(
        canonical_hash(SYMBOLS[row[: int(n)]].tobytes())
        for row, n in zip(codes, lengths, strict=True)
    )
    rng = np.random.default_rng(seed)
    rejected = 0
    for i, n in enumerate(lengths):
        n = int(n)
        valid = np.flatnonzero(codes[i, :n] < 4)
        if not len(valid):
            continue
        positions = rng.choice(
            valid, size=min(len(valid), max(1, round(n * fraction))), replace=False
        )
        result[i, positions] = (codes[i, positions] + rng.integers(1, 4, size=len(positions))) % 4
        key = canonical_hash(SYMBOLS[result[i, :n]].tobytes())
        if key in used:
            result[i] = codes[i]
            rejected += 1
        else:
            used.add(key)
            counts[i] = len(positions)
    return (
        result,
        counts,
        {
            "accepted": int((counts > 0).sum()),
            "collision_rejected": rejected,
            "no_mutable_bases": int(
                sum(not np.any(row[: int(n)] < 4) for row, n in zip(codes, lengths, strict=True))
            ),
        },
    )


def mixed_loader(arrays, scaler, batch_size, seed, probability=0.5):
    if not 0 <= probability <= 1:
        raise ValueError("augmentation probability must be in [0,1]")
    shape = np.asarray(arrays["y"]).shape
    for name in ["teacher_mu", "mutant_teacher_mu"]:
        if np.asarray(arrays[name]).shape != shape or not np.isfinite(arrays[name]).all():
            raise ValueError("finite aligned teacher targets required")
    if arrays["mutant_codes"].shape != arrays["codes"].shape or len(
        arrays["mutation_count"]
    ) != len(arrays["codes"]):
        raise ValueError("aligned mutant inputs required")
    generator = torch.Generator().manual_seed(seed)
    dataset = ArrayRegDataset(arrays, scaler)
    sampler = RegLengthBatchSampler(arrays["lengths"], batch_size, generator=generator)

    def collate(indices):
        ids = np.asarray(indices, dtype=np.int64)
        batch = dataset.collate(ids)
        # Stateless per-batch augmentation coin: do not consume sampler/model RNG.
        # Rebuilding a ReplayStream recreates the same epoch state and indices.
        digest = hashlib.sha256(generator.get_state().numpy().tobytes() + ids.tobytes()).digest()
        coin = torch.Generator().manual_seed(int.from_bytes(digest[:8], "little"))
        chosen = (torch.rand(len(ids), generator=coin) < probability) & torch.tensor(
            arrays["mutation_count"][ids] > 0
        )
        width = batch["x"].shape[-1]
        mutant = torch.tensor(np.asarray(arrays["mutant_codes"][ids, :width]), dtype=torch.int64)
        mutant_x = F.one_hot(mutant, 5).permute(0, 2, 1).float()
        batch["x"] = torch.where(chosen[:, None, None], mutant_x, batch["x"])
        batch["teacher_mask"] = batch["y_mask"].clone()
        batch["y_mask"] = batch["y_mask"] * (~chosen[:, None])
        # Remove original measurements from mutated examples, including raw fields.
        batch["y_raw"] = batch["y_raw"].clone().masked_fill(chosen[:, None], 0.0)
        batch["y"] = batch["y"].masked_fill(chosen[:, None], 0.0)
        clean = torch.tensor(np.asarray(arrays["teacher_mu"][ids]), dtype=torch.float32)
        augmented = torch.tensor(np.asarray(arrays["mutant_teacher_mu"][ids]), dtype=torch.float32)
        batch["teacher_mu"] = torch.where(chosen[:, None], augmented, clean)
        batch["augmented"] = chosen
        batch["parent_index"] = torch.from_numpy(ids.copy())
        batch["full_length_batch"] = bool(batch["pad_mask"].all())
        return batch

    return DataLoader(dataset, batch_sampler=sampler, generator=generator, collate_fn=collate)


def objective(mu, batch):
    mu = mu.float()
    teacher_mask = batch["teacher_mask"].bool()
    truth_mask = batch["y_mask"].bool()
    if mu.shape != batch["teacher_mu"].shape or mu.shape != truth_mask.shape:
        raise ValueError("aligned prediction/target tensors required")
    teacher = torch.where(teacher_mask, batch["teacher_mu"].detach().float(), mu.detach())
    measured = torch.where(truth_mask, batch["y_raw"].float(), mu.detach())
    imitation = (mu - teacher).square().sum() / teacher_mask.sum().clamp(min=1)
    anchor = F.smooth_l1_loss(mu, measured, beta=0.5, reduction="sum") / truth_mask.sum().clamp(
        min=1
    )
    return imitation + 0.1 * anchor

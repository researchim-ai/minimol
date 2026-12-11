"""Overlap valid native1,024bp CDS windows into a chromosome probability track."""

import numpy as np

WIDTH, EDGE = 1024, 129


def starts(length):
    if not isinstance(length, int) or isinstance(length, bool) or length < WIDTH:
        raise ValueError("chromosome length must be at least1024bp")
    values = list(range(0, length - WIDTH + 1, WIDTH - 2 * EDGE))
    if values[-1] != length - WIDTH:
        values.append(length - WIDTH)
    return values


def merge(length, offsets, predictions):
    if list(offsets) != starts(length):
        raise ValueError("complete deterministic tile coordinates required")
    p = np.asarray(predictions)
    if p.shape != (len(offsets), 2, WIDTH) or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("bounded two-strand native tile predictions required")
    sums, counts = np.zeros((2, length), np.float64), np.zeros(length, np.uint32)
    for offset, value in zip(offsets, p, strict=True):
        left = 0 if offset == 0 else EDGE
        right = WIDTH if offset + WIDTH == length else WIDTH - EDGE
        sums[:, offset + left : offset + right] += value[:, left:right]
        counts[offset + left : offset + right] += 1
    if not counts.all():
        raise ValueError("every nucleotide must be covered")
    return (sums / counts).astype(np.float32), counts


def predict(sequence, runs, device="cpu"):
    from minimol.research_cds_reference import probability, runtime

    if not sequence or set(sequence) - set("ACGTN"):
        raise ValueError("uppercase ACGTN genomic sequence required")
    if len(runs) != 3:
        raise ValueError("fixed three-seed ensemble required")
    offsets = starts(len(sequence))
    lookup = np.zeros(256, np.uint8)
    lookup[np.frombuffer(b"ACGTN", dtype=np.uint8)] = np.arange(5)
    codes = lookup[np.frombuffer(sequence.encode(), dtype=np.uint8)]
    values = []
    counts = None
    for run in runs:
        model, report = runtime(run)
        model.to(device)
        chunks = []
        for i in range(0, len(offsets), 32):
            batch = np.stack([codes[x : x + WIDTH] for x in offsets[i : i + 32]])
            chunks.append(probability(model, batch, device))
        track, counts = merge(len(sequence), offsets, np.concatenate(chunks))
        values.append(track)
        del model
    return np.mean(values, axis=0), dict(
        tiles=len(offsets),
        native_width=WIDTH,
        interior_edge=EDGE,
        min_coverage=int(counts.min()),
        max_coverage=int(counts.max()),
        boundary_policy="retain end-facing native predictions only at chromosome ends; average valid interior overlaps",
    )

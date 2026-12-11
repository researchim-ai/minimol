"""Protein-disjoint development for measured Tsuboyama stability substitutions.

This is a sequence-only research pilot, not a thermodynamic or clinical oracle.
The sequence screen below is an edit-distance proxy, not a family annotation.
"""

import hashlib

import numpy as np
from scipy.stats import spearmanr


def similarity(a, b):
    """One minus global unit-cost Levenshtein distance / maximum length."""
    if not a or not b:
        raise ValueError("nonempty references required")
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return 1 - previous[-1] / max(len(a), len(b))


def split_assays(assays, threshold=0.5):
    """Union same UniProt or similar reference; deterministically partition components."""
    ids = sorted(assays)
    if len(ids) < 10 or not 0 < threshold <= 1:
        raise ValueError("at least ten assays and a valid threshold required")
    parent = {key: key for key in ids}

    def find(key):
        while parent[key] != key:
            key = parent[key]
        return key

    edges = []
    for i, a in enumerate(ids):
        for b in ids[i + 1 :]:
            same = assays[a]["UniProt_ID"] == assays[b]["UniProt_ID"]
            score = similarity(assays[a]["target_seq"], assays[b]["target_seq"])
            if same or score >= threshold:
                parent[find(b)] = find(a)
                edges.append(dict(a=a, b=b, same_uniprot=same, edit_similarity=score))
    groups = {}
    for key in ids:
        groups.setdefault(find(key), []).append(key)
    ordered = sorted(
        groups.values(),
        key=lambda group: hashlib.sha256(("stability_v1:" + ":".join(group)).encode()).hexdigest(),
    )
    if len(ordered) < 10:
        raise ValueError("insufficient disjoint components")
    n = max(2, len(ordered) // 5)
    roles = {}
    for i, group in enumerate(ordered):
        role = "test" if i < n else "validation" if i < 2 * n else "train"
        roles.update({key: role for key in group})
    return dict(roles=roles, components=ordered, edges=edges, threshold=threshold)


def metrics(y, prediction, assays):
    y = np.asarray(y, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    assays = np.asarray(assays)
    if y.shape != prediction.shape or y.shape != assays.shape or not len(y):
        raise ValueError("matching nonempty vectors required")
    if not np.isfinite(y).all() or not np.isfinite(prediction).all():
        raise ValueError("finite targets/predictions required")
    scores = {}
    for assay in sorted(set(assays)):
        mask = assays == assay
        corr = (
            float(spearmanr(y[mask], prediction[mask]).statistic)
            if mask.sum() >= 2 and np.ptp(y[mask]) > 0 and np.ptp(prediction[mask]) > 0
            else float("nan")
        )
        scores[str(assay)] = dict(
            n=int(mask.sum()),
            spearman=corr if np.isfinite(corr) else None,
            mae=float(np.abs(y[mask] - prediction[mask]).mean()),
        )
    finite = [v["spearman"] for v in scores.values() if v["spearman"] is not None]
    return dict(
        per_assay=scores,
        macro_spearman=float(np.mean(finite)) if finite else None,
        defined_correlations=len(finite),
        macro_mae=float(np.mean([v["mae"] for v in scores.values()])),
    )


def select_development(reports):
    """Select only by finite protein-macro development correlation, deterministic ties."""
    eligible = {
        key: value["macro_spearman"]
        for key, value in reports.items()
        if value["macro_spearman"] is not None and np.isfinite(value["macro_spearman"])
    }
    if not eligible:
        raise ValueError("no finite development correlation")
    return sorted(eligible, key=lambda key: (-eligible[key], key))[0]

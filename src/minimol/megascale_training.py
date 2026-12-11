"""Hierarchical development evaluation for fresh measured stability contexts."""

import numpy as np

from minimol.protein_stability import metrics


def components(lock):
    result = {}
    for i, group in enumerate(lock["fresh_components"]):
        for reference in group:
            if reference in result:
                raise ValueError("reference occurs in multiple components")
            result[reference] = f"component{i}"
    return result


def weights(reference_ids, component_by_reference):
    ids = np.asarray(reference_ids)
    if ids.ndim != 1 or not len(ids):
        raise ValueError("nonempty reference vector required")
    references, inverse, counts = np.unique(ids, return_inverse=True, return_counts=True)
    by_group = {}
    for key in references:
        by_group.setdefault(component_by_reference[key], []).append(key)
    denominator = np.array(
        [
            len(by_group[component_by_reference[key]]) * n
            for key, n in zip(references, counts, strict=True)
        ],
        float,
    )
    return (len(ids) / (len(by_group) * denominator[inverse])).astype(np.float32)


def summarize(y, prediction, reference_ids, component_by_reference):
    reference = metrics(y, prediction, reference_ids)
    grouped = {}
    for key, score in reference["per_assay"].items():
        grouped.setdefault(component_by_reference[key], []).append(score)
    per_component = {}
    for key, values in sorted(grouped.items()):
        finite = [v["spearman"] for v in values if v["spearman"] is not None]
        per_component[key] = dict(
            references=len(values),
            rows=sum(v["n"] for v in values),
            mae=float(np.mean([v["mae"] for v in values])),
            spearman=float(np.mean(finite)) if finite else None,
        )
    finite = [v["spearman"] for v in per_component.values() if v["spearman"] is not None]
    return dict(
        reference=reference,
        per_component=per_component,
        component_macro_mae=float(np.mean([v["mae"] for v in per_component.values()])),
        component_macro_spearman=float(np.mean(finite)) if finite else None,
    )


def select(reports):
    baseline = min(["ridge", "extra_trees"], key=lambda k: (reports[k]["component_macro_mae"], k))
    control = reports[baseline]
    eligible = []
    for name in ["additive_mean", "router"]:
        score = reports[name]
        if (
            score["component_macro_spearman"] is not None
            and control["component_macro_spearman"] is not None
            and score["component_macro_mae"] < control["component_macro_mae"]
            and score["component_macro_spearman"] >= control["component_macro_spearman"] - 0.01
            and score["reference"]["macro_mae"] <= control["reference"]["macro_mae"] * 1.01
        ):
            eligible.append(name)
    return dict(
        strongest_mae_control=baseline,
        selected=min(eligible, key=lambda k: (reports[k]["component_macro_mae"], k))
        if eligible
        else None,
    )

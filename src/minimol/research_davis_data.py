"""Audited Davis WT binding and matched point-mutant deltas,with explicit bounds."""

import argparse
import collections
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

from minimol.hub.core import cache_destination, digest, read_json, write_json
from minimol.research_specs import workspace_path
from minimol.tracking import sha256_file

AA = "ACDEFGHIKLMNPQRSTVWY"
MUTATION = re.compile(r"([A-Z0-9]+)\(([A-Z])([1-9][0-9]*)([A-Z])\)")
BIND_ASSAY = "DAVIS2011|Kd_nM|WT_kinase_panel"
PRECISION_ASSAY = "DAVIS2011|delta_pKd|canonical_point_mutant"


def bound(kd):
    if not np.isfinite(kd):
        return None
    if not 0 < kd <= 10000:
        raise ValueError("reviewed positive Kd<=10000nM required")
    return ("<=", 5.0) if kd == 10000 else ("=", float(9 - np.log10(kd)))


def delta(wt, mutant):
    w, m = bound(wt), bound(mutant)
    if w is None or m is None or w[0] == m[0] == "<=":
        return None
    return ("<=" if m[0] == "<=" else ">=" if w[0] == "<=" else "=", m[1] - w[1])


def roles(groups, namespace):
    groups = sorted(set(groups), key=lambda x: digest({"namespace": namespace, "group": x}))
    if len(groups) < 7:
        raise ValueError("at least seven independent input groups required")
    a = int(0.7 * len(groups))
    b = a + max(1, int(0.15 * len(groups)))
    return {
        g: "train" if i < a else "validation" if i < b else "test" for i, g in enumerate(groups)
    }


def protein_clusters(proteins):
    n = len(proteins)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    kmers = [{s[j : j + 5] for j in range(len(s) - 4)} for s in [p["sequence"] for p in proteins]]
    for i in range(n):
        for j in range(i):
            intersection = len(kmers[i] & kmers[j])
            union = len(kmers[i]) + len(kmers[j]) - intersection
            if union and intersection / union >= 0.3:
                parent[find(i)] = find(j)
    groups = collections.defaultdict(list)
    for i in range(n):
        groups[find(i)].append(proteins[i]["id"])
    return [digest({"five_mer_jaccard_component": sorted(groups[find(i)])}) for i in range(n)]


def reconstruct(name, sequence, reference):
    match = MUTATION.fullmatch(name)
    if not match or match[1] not in reference:
        return None
    gene, a, position, b = match.groups()
    position = int(position) - 1
    wt = reference[gene]
    if a not in AA or b not in AA or a == b or not 0 <= position < len(wt) or wt[position] != a:
        return None
    mutant = wt[:position] + b + wt[position + 1 :]
    if sequence not in [wt, mutant]:
        return None
    return dict(
        id=name, gene=gene, position=position, wt=wt, mutant=mutant, provided_was_WT=sequence == wt
    )


def save_task(out, task, drug, protein, rows, audit, source_sha):
    out.mkdir(parents=True)
    write_json(out / "entities.json", dict(drugs=drug, proteins=protein))
    frame = pd.DataFrame(rows)
    counts = {}
    target_columns = [
        c for c in ["relation", "value", "kd_nm", "wt_kd_nm", "mut_kd_nm"] if c in frame
    ]
    for role in ["train", "validation", "test"]:
        part = (
            frame.loc[frame.split == role]
            .drop(columns="split")
            .sort_values("record_id")
            .reset_index(drop=True)
        )
        exact = int(part.relation.eq("=").sum())
        if len(part) < 10 or exact < 5:
            raise ValueError("insufficient observed labels for a frozen three-way pilot")
        counts[role] = dict(
            rows=len(part),
            exact=exact,
            bounds=int(part.relation.ne("=").sum()),
            compound_groups=int(part.compound_group.nunique()),
        )
        if "protein_group" in part:
            counts[role]["protein_groups"] = int(part.protein_group.nunique())
        if role == "test":
            part.drop(columns=target_columns).to_parquet(out / "test_inputs.parquet", index=False)
            part[["record_id"] + target_columns].to_parquet(
                out / "test_labels.parquet", index=False
            )
        else:
            part.to_parquet(out / f"{role}.parquet", index=False)
    report = dict(
        schema="minimol_davis_data_v1",
        task=task,
        counts=counts,
        source_report_sha256=source_sha,
        audit=audit,
        files={p.name: sha256_file(p) for p in out.iterdir()},
        code_sha256=sha256_file(__file__),
        rights="LOCAL_USE",
        assay_id=BIND_ASSAY if task == "bind" else PRECISION_ASSAY,
        scope="one kinase panel;double-cold scaffold/derived-protein-context binding"
        if task == "bind"
        else "matched point-mutant biochemical delta;scaffold-cold compounds,known mutation contexts,not clinical response",
        source_ingestion_label_QC=True,
        publication=False,
    )
    write_json(out / "report.json", report)
    return report


def prepare(source, out):
    source = workspace_path(source, "data/raw")
    src = read_json(source / "report.json")
    if src.get("schema") != "minimol_davis_source_v1" or src["rights"] != "LOCAL_USE":
        raise ValueError("reviewed Davis data required")
    for name, pin in src["files"].items():
        if Path(name).name != name or sha256_file(source / name) != pin["sha256"]:
            raise ValueError("source identity changed")
    ligands = read_json(source / "ligands_iso.txt")
    targets = read_json(source / "proteins.txt")
    matrix = np.loadtxt(source / "drug-target_interaction_affinities_Kd__Davis_et_al.2011v1.txt")
    if matrix.shape != (len(ligands), len(targets)) or matrix.shape != (68, 442):
        raise ValueError("original matrix/order dimensions mismatch")
    if not np.isfinite(matrix).all() or not ((matrix > 0) & (matrix <= 10000)).all():
        raise ValueError("unreviewed measurement/missing semantics")
    refrows = read_json(source / "canonical_references.json")
    references = {r["Gene Names (primary)"]: r["Sequence"] for r in refrows}
    if any(targets.get(gene) != sequence for gene, sequence in references.items()):
        raise ValueError("canonical WT reference differs from source")
    drugs = []
    skipped = collections.Counter()
    canonical_counts = collections.Counter()
    for original, (cid, smiles) in enumerate(ligands.items()):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or len(Chem.GetMolFrags(mol)) != 1:
            skipped["invalid_or_mixture_drugs"] += 1
            continue
        canonical = Chem.MolToSmiles(mol, isomericSmiles=True)
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False) or canonical
        drugs.append(dict(id=cid, smiles=canonical, scaffold=scaffold, original=original))
        canonical_counts[canonical] += 1
    drugs = [d for d in drugs if canonical_counts[d["smiles"]] == 1]
    d_roles = roles([d["scaffold"] for d in drugs], "davis_drug_scaffold_v1")
    for d in drugs:
        d["split"] = d_roles[d["scaffold"]]
    coordinate_bad = set()
    for name in targets:
        match = MUTATION.fullmatch(name)
        if match and match[1] in targets:
            base, a, pos, _ = match.groups()
            pos = int(pos) - 1
            if not 0 <= pos < len(targets[base]) or targets[base][pos] != a:
                coordinate_bad.add(base)
    proteins = []
    for original, (name, sequence) in enumerate(targets.items()):
        if (
            not re.fullmatch("[A-Z][A-Z0-9]*", name)
            or name in coordinate_bad
            or not 50 <= len(sequence) <= 6000
            or set(sequence) - set(AA)
        ):
            skipped["non_WT_complex_or_ambiguous_targets"] += 1
            continue
        proteins.append(dict(id=name, sequence=sequence, original=original))
    seq_counts = collections.Counter(p["sequence"] for p in proteins)
    proteins = [p for p in proteins if seq_counts[p["sequence"]] == 1]
    groups = protein_clusters(proteins)
    p_roles = roles(groups, "davis_protein_5mer_components_v1")
    for protein, group in zip(proteins, groups, strict=True):
        protein.update(group=group, split=p_roles[group])
    bind = []
    cross = 0
    for di, d in enumerate(drugs):
        for pi, p in enumerate(proteins):
            if d["split"] != p["split"]:
                cross += 1
                continue
            kd = float(matrix[d["original"], p["original"]])
            relation, value = bound(kd)
            bind.append(
                dict(
                    record_id=digest({"drug": d["id"], "WT_target": p["id"]}),
                    drug_index=di,
                    target_index=pi,
                    compound_group=d["scaffold"],
                    protein_group=p["group"],
                    relation=relation,
                    value=value,
                    kd_nm=kd,
                    split=d["split"],
                )
            )
    original_target = {name: i for i, name in enumerate(targets)}
    matched = []
    for name, sequence in targets.items():
        record = reconstruct(name, sequence, references)
        if record:
            matched.append(record)
    precision_proteins = []
    index = {}
    for gene, sequence in sorted(references.items()):
        index[gene] = len(precision_proteins)
        precision_proteins.append(dict(id=gene, sequence=sequence))
    precision = []
    unknown = 0
    for variant in matched:
        wi = index[variant["gene"]]
        mi = len(precision_proteins)
        precision_proteins.append(dict(id=variant["id"], sequence=variant["mutant"]))
        for di, d in enumerate(drugs):
            wt = float(matrix[d["original"], original_target[variant["gene"]]])
            mutant = float(matrix[d["original"], original_target[variant["id"]]])
            label = delta(wt, mutant)
            if label is None:
                unknown += 1
                continue
            relation, value = label
            precision.append(
                dict(
                    record_id=digest(
                        {"drug": d["id"], "WT": variant["gene"], "mutant": variant["id"]}
                    ),
                    drug_index=di,
                    wt_index=wi,
                    mut_index=mi,
                    position=variant["position"],
                    gene=variant["gene"],
                    mutation=variant["id"],
                    compound_group=d["scaffold"],
                    relation=relation,
                    value=value,
                    wt_kd_nm=wt,
                    mut_kd_nm=mutant,
                    split=d["split"],
                )
            )
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    audit = dict(
        original_matrix_shape=list(matrix.shape),
        source_capped_measurements=int((matrix == 10000).sum()),
        retained_drugs=len(drugs),
        WT_targets=len(proteins),
        derived_protein_groups=len(set(groups)),
        compound_scaffolds=len(d_roles),
        excluded_coordinate_inconsistent_genes=sorted(coordinate_bad),
        excluded=dict(skipped),
        bind_cross_role_pairs_quarantined=cross,
        matched_point_mutants=len(matched),
        canonical_genes=sorted(references),
        precision_both_capped_unknown=unknown,
        mutant_sequences_reconstructed_from_annotation=sum(m["provided_was_WT"] for m in matched),
        protein_grouping="5mer-Jaccard>=0.3 connected components,not sequence-identity or validated kinase-family groups",
    )
    summaries = {
        task: save_task(
            out / task, task, drugs, ps, rows, audit, sha256_file(source / "report.json")
        )
        for task, ps, rows in [
            ("bind", proteins, bind),
            ("precision", precision_proteins, precision),
        ]
    }
    result = dict(
        schema="minimol_davis_preparation_v1",
        audit=audit,
        tasks={task: r["counts"] for task, r in summaries.items()},
        code_sha256=sha256_file(__file__),
        rights="LOCAL_USE",
        publication=False,
    )
    write_json(out / "report.json", result)
    return result


def load(root):
    root = workspace_path(root, "artifacts")
    r = read_json(root / "report.json")
    if r.get("schema") != "minimol_davis_data_v1" or r["task"] not in ["bind", "precision"]:
        raise ValueError("audited Davis task required")
    for name, sha in r["files"].items():
        if Path(name).name != name or sha256_file(root / name) != sha:
            raise ValueError("task data identity changed")
    return root, r, read_json(root / "entities.json")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    print(json.dumps(prepare(args.source, args.out), indent=2))


if __name__ == "__main__":
    main()

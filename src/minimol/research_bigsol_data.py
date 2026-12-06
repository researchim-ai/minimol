"""Condition-preserving measured log-mole-fraction data; compound/scaffold holdouts."""

import argparse
import json
import re
from collections import Counter

import numpy as np
import pandas as pd
from rdkit import rdBase

from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_b3db_data import structure
from minimol.research_bigsol_source import verify
from minimol.tracking import sha256_file


def key(value):
    import hashlib
    return hashlib.sha256(value.encode()).hexdigest()


def doi(value):
    return re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", str(value).strip().lower())


def role(group):
    bucket = int(key("bigsol-context-v1:" + group)[:8], 16) % 100
    return "holdout" if bucket < 15 else "validation" if bucket < 30 else "train"


def join_metadata(main, methods, forms):
    main, methods, forms = main.copy(), methods.copy(), forms.copy()
    main["publication_id"] = main.Source.map(doi)
    methods["publication_id"] = methods.doi.map(doi)
    forms["publication_id"] = forms.doi.map(doi)
    # Full molecule identity preserved: no salt stripping or neutralization.
    all_smiles = set(main.SMILES_Solute) | set(main.SMILES_Solvent) | set(forms.SMILES_Solute)
    structures = {s: structure(s) for s in sorted(all_smiles)}
    main["solute_smiles"] = main.SMILES_Solute.map(lambda s: structures[s][0] if structures[s] else "")
    main["solvent_smiles"] = main.SMILES_Solvent.map(lambda s: structures[s][0] if structures[s] else "")
    forms["solute_smiles"] = forms.SMILES_Solute.map(lambda s: structures[s][0] if structures[s] else "")
    main["form_label_key"] = main.solid_form_label.str.strip().str.casefold()
    forms["form_label_key"] = forms.solid_form_label.str.strip().str.casefold()
    methods = methods.drop_duplicates()
    forms = forms.drop_duplicates()
    form_keys = ["publication_id", "solute_smiles", "form_label_key"]
    bad_methods = set(methods.loc[methods.publication_id.duplicated(False), "publication_id"])
    bad_forms = set(map(tuple, forms.loc[forms.duplicated(form_keys, False), form_keys].to_numpy()))
    methods = methods.loc[~methods.publication_id.isin(bad_methods)]
    forms = forms.loc[~forms[form_keys].apply(tuple, axis=1).isin(bad_forms)]
    main["ambiguous_metadata"] = main.publication_id.isin(bad_methods) | main[form_keys].apply(tuple, axis=1).isin(bad_forms)
    # Keep main table row count/order. Missing/ambiguous joins are quarantined, never guessed.
    result = main.merge(methods.drop(columns="doi"), on="publication_id", how="left", validate="m:1", indicator="method_join")
    form_columns = form_keys + [c for c in forms.columns if c not in form_keys and c not in result.columns]
    result = result.merge(forms[form_columns], on=form_keys, how="left", validate="m:1", indicator="form_join")
    if len(result) != len(main) or result.source_row.tolist() != main.source_row.tolist():
        raise ValueError("metadata join multiplied or reordered measurements")
    return result, structures, dict(ambiguous_method_keys=len(bad_methods), ambiguous_form_keys=len(bad_forms))


def prepare(config_path, out):
    c = read_json(config_path)
    if c.get("schema") != "minimol_bigsol_data_config_v2" or c["split"] != "compound_scaffold_hash_v1":
        raise ValueError("condition-preserving BigSolDB contract required")
    raw, source = verify(c["source"])
    if sha256_file(raw / "report.json") != c["source_report_sha256"]:
        raise ValueError("source identity changed")
    frames = [pd.read_csv(raw / n, dtype=str, keep_default_na=False) for n in
              ["BigSolDBv2.2.csv", "BigSolDBv2.2_methods.csv", "BigSolDBv2.2_solid_forms.csv"]]
    main, methods, forms = frames
    main["source_row"] = np.arange(len(main))
    frame, structures, joins = join_metadata(main, methods, forms)
    # Assign all roles using structure only, before reading numerical outcomes.
    info = {s: structure(s) for s in set(frame.solute_smiles) if s}
    frame["family_id"] = frame.solute_smiles.map(lambda s: key("scaffold:" + info[s][1]) if s and info[s][1]
                                                else key("connectivity:" + info[s][2]) if s else "invalid")
    frame["role"] = frame.family_id.map(role)
    good, excluded = [], []
    for row in frame.to_dict("records"):
        solute = structures.get(row["SMILES_Solute"])
        solvent = structures.get(row["SMILES_Solvent"])
        reason = None
        if not solute or not solvent:
            reason = "invalid_structure"
        elif max(solute[3], solvent[3]) > 256:
            reason = "over_atom_bound"
        elif row["ambiguous_metadata"]:
            reason = "ambiguous_metadata"
        elif row["method_join"] != "both" or row["form_join"] != "both":
            reason = "missing_protocol_or_form"
        elif row["solubility_type"] != "equilibrium":
            reason = "outside_equilibrium_scope"
        elif row["solid_phase_control"] not in {"xrd_before_after", "dsc_before_after"} or row["phase_change_observed"] != "none":
            reason = "solid_phase_not_verified_stable"
        try:
            temperature = float(row["Temperature_K"])
            fraction = float(row["Solubility(mole_fraction)"])
            reported_log = float(row["LogS(mole_fraction)"])
        except (ValueError, TypeError):
            temperature, fraction, reported_log = np.nan, np.nan, np.nan
        if reason is None:
            if not np.isfinite(temperature) or not 200 <= temperature <= 500:
                reason = "temperature_outside_200_500K"
            elif not np.isfinite(fraction) or not 0 < fraction <= 1:
                reason = "nonpositive_or_invalid_fraction_no_imputation"
            elif not np.isfinite(reported_log) or abs(np.log10(fraction) - reported_log) > 1e-4:
                reason = "reported_log_fraction_disagreement"
        if reason:
            excluded.append(dict(source_row=row["source_row"], role=row["role"], reason=reason))
            continue
        context = f"{row['publication_id']}|{row['solute_smiles']}|{row['solvent_smiles']}|{temperature:.12g}|{row['form_label_key']}"
        good.append(dict(source_row=row["source_row"], record_id=key("bigsol22:"+str(row["source_row"])),
            family_id=row["family_id"], role=row["role"], solute_smiles=row["solute_smiles"],
            solvent_smiles=row["solvent_smiles"], temperature_K=temperature, publication_id=row["publication_id"],
            condition_id=key(context), solid_form_label=row["solid_form_label"], solid_form=row["solid_form"],
            solid_phase_control=row["solid_phase_control"], phase_change_observed=row["phase_change_observed"],
            method=row["method"], solubility_type=row["solubility_type"],
            value=float(np.log10(fraction)), reported_mole_fraction=fraction))
    if not good:
        raise ValueError("no eligible measured data;preserve source and review explicit contract")
    table = pd.DataFrame(good)
    # Exact repeated records are flagged,not silently averaged. All remain in one family.
    table["duplicate_condition_and_value"] = table.duplicated(["condition_id", "value"], keep=False)
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    stats, sets, sources_by_role = {}, {}, {}
    for name in ["train", "validation", "holdout"]:
        part = table.loc[table.role == name].drop(columns="role").reset_index(drop=True)
        stats[name] = dict(rows=len(part), families=int(part.family_id.nunique()),
                           solutes=int(part.solute_smiles.nunique()), publications=int(part.publication_id.nunique()))
        sets[name] = set(part.family_id)
        sources_by_role[name] = set(part.publication_id)
        part.drop(columns=["value", "reported_mole_fraction", "duplicate_condition_and_value"]).to_parquet(out / f"{name}_inputs.parquet", index=False)
        part[["record_id", "value", "reported_mole_fraction"]].to_parquet(out / f"{name}_labels.parquet", index=False)
    if any(sets[a] & sets[b] for a, b in [("train", "validation"), ("train", "holdout"), ("validation", "holdout")]):
        raise ValueError("chemical family leakage")
    pd.DataFrame(excluded).to_parquet(out / "quarantine.parquet", index=False)
    status = "READY_COMPOUND_HOLDOUT_NOT_STUDY_INDEPENDENT"
    if any(stats[r]["rows"] < n or stats[r]["families"] < 3 for r, n in [("train", 500), ("validation", 100), ("holdout", 100)]):
        status = "NO_GO_INSUFFICIENT_FAMILY_COHORT"
    result = dict(schema="minimol_bigsol_data_v2", source_report_sha256=c["source_report_sha256"], config=c,
        status=status, source_rows=len(main), retained_rows=len(table), counts=stats, metadata_join=joins,
        quarantine_reasons=dict(Counter(r["reason"] for r in excluded)),
        repeated_condition_rows=int(table.condition_id.duplicated(False).sum()),
        exact_duplicate_measurement_rows=int(table.duplicate_condition_and_value.sum()),
        target="log10(reported solute mole fraction)", temperature_units="K", conditions_retained=True,
        numerical_roles_assigned_before_label_qc=True, outcomes_inspected_for_qc=True, model_metrics_scored=False,
        source_study_disjoint=False, train_holdout_publication_overlap=len(sources_by_role["train"] & sources_by_role["holdout"]),
        source_license=source["license"], not_aqsoldb_endpoint=True, automatic_training=False,
        automatic_publication=False, code_sha256=sha256_file(__file__), files={p.name: sha256_file(p) for p in out.iterdir()})
    write_json(out / "report.json", result)
    return result


def load(run, roles=("train", "validation")):
    root = (WORKSPACE / run).resolve()
    if not root.is_relative_to((WORKSPACE / "artifacts").resolve()):
        raise ValueError("prepared artifact contract required")
    report = read_json(root / "report.json")
    if report.get("schema") != "minimol_bigsol_data_v2" or not report["status"].startswith("READY_"):
        raise ValueError("ready BigSol context contract required")
    result = {}
    for role in roles:
        if role not in {"train", "validation", "holdout"}:
            raise ValueError("known role required")
        parts = []
        for suffix in ["inputs", "labels"]:
            path = root / f"{role}_{suffix}.parquet"
            if sha256_file(path) != report["files"][path.name]:
                raise ValueError("data part changed")
            parts.append(pd.read_parquet(path))
        if not np.array_equal(parts[0].record_id, parts[1].record_id):
            raise ValueError("input/label alignment changed")
        result[role] = parts[0].merge(parts[1], on="record_id", validate="1:1")
    return report, result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    with rdBase.BlockLogs():
        print(json.dumps(prepare(args.config, args.out), indent=2))


if __name__ == "__main__":
    main()

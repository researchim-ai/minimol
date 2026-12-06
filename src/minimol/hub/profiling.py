"""Development-only dataset diagnostics, including repeated assay measurements."""

import pandas as pd

from minimol.hub.assembly import load_assembly
from minimol.hub.core import cache_destination, write_json
from minimol.tracking import sha256_file


def profile(assembly, out):
    root, manifest = load_assembly(assembly)
    out = cache_destination(out,"artifacts")
    result = dict(schema="minimol_dataset_profile_v1", assembly_identity=manifest["identity"],
                  test_labels_read=False, splits={}, source_notes=manifest["source"]["notes"],
                  scope="development diagnostics, not a release-quality gate or new scientific measurement")
    keys = ["entity_id","assay_id","endpoint","units","relation"]
    for split in ["train","validation"]:
        frame = pd.read_parquet(root/f"{split}.parquet")
        grouped = frame.groupby(keys,dropna=False).value
        sizes, unique = grouped.size(), grouped.nunique()
        result["splits"][split] = dict(
            rows=len(frame), unique_entities=int(frame.entity_id.nunique()), groups=int(frame.group_id.nunique()),
            assays=int(frame.assay_id.nunique()), targets=int(frame.target_id.nunique()),
            repeated_measurement_groups=int((sizes>1).sum()), conflicting_measurement_groups=int((unique>1).sum()),
            rows_in_conflicting_measurement_groups=int(sizes[unique>1].sum()),
            value_min=float(frame.value.min()), value_median=float(frame.value.median()), value_max=float(frame.value.max()),
            units=sorted(frame.units.unique().tolist()), label_kinds=sorted(frame.label_kind.unique().tolist()),
            data_sha256=sha256_file(root/f"{split}.parquet"),
        )
    result["cautions"] = []
    val = result["splits"]["validation"]
    if val["groups"] < 20:
        result["cautions"].append("fewer20validationgroups: limited independent evidence")
    if val["rows"] < 100:
        result["cautions"].append("small validation cohort: report uncertainty, no broad quality claim")
    if val["conflicting_measurement_groups"]:
        result["cautions"].append("same entity/assay has different evaluation measurements; eval rows preserved, not independent entities")
    write_json(out,result)
    return result

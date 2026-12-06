"""Frozen-model numerical replay without decoding assessment labels."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from minimol import research_davis_ensemble as ensemble
from minimol import research_davis_models as models
from minimol.hub.core import write_json
from minimol.tracking import sha256_file


def verify(device="cpu"):
    models.setup(device)
    results = {}
    for task in ["bind", "precision"]:
        base = Path("artifacts/davis_pilot_v1") / task
        _, root, _, entities = models.protocol(f"configs/research/davis_{task}_protocol_v1.json")
        validation = pd.read_parquet(root / "validation.parquet")
        checks = []
        for seed in models.SEEDS:
            run = base / f"seed{seed}"
            model, stats, _ = models.runtime(run)
            arrays = models.inputs(validation, entities, stats, task)
            cpu = models.infer(model, arrays, stats)
            other = models.infer(model.to(device), arrays, stats, device)
            saved = pd.read_parquet(run / "validation_predictions.parquet")
            err = float(np.max(abs(cpu - other)))
            replay = float(np.max(abs(cpu - saved.prediction.to_numpy())))
            assert err <= 1e-5 and replay <= 1e-5
            checks.append(dict(seed=seed, cpu_device_max_abs=err, saved_validation_max_abs=replay))
        frame = pd.read_parquet(root / "test_inputs.parquet")
        records = []
        for x in frame.itertuples():
            r = dict(smiles=entities["drugs"][x.drug_index]["smiles"])
            if task == "bind":
                r.update(
                    assay_id=models.data.BIND_ASSAY,
                    protein_sequence=entities["proteins"][x.target_index]["sequence"],
                )
            else:
                r.update(
                    assay_id=models.data.PRECISION_ASSAY,
                    protein_wt=entities["proteins"][x.wt_index]["sequence"],
                    protein_mut=entities["proteins"][x.mut_index]["sequence"],
                )
            records.append(r)
        native = np.array([x["prediction"] for x in ensemble.predict(base / "ensemble", records)])
        saved = pd.read_parquet(base / "assessment/predictions_before_labels.parquet")
        assert frame.record_id.tolist() == saved.record_id.tolist()
        error = float(np.max(abs(native - saved.ensemble.to_numpy())))
        assert error <= 1e-5
        symmetry = None
        if task == "precision":
            x = records[0]
            z = ensemble.predict(
                base / "ensemble",
                [
                    x,
                    dict(x, protein_wt=x["protein_mut"], protein_mut=x["protein_wt"]),
                    dict(x, protein_mut=x["protein_wt"]),
                ],
            )
            symmetry = dict(
                swap_sum_abs=abs(z[0]["prediction"] + z[1]["prediction"]),
                identity_abs=abs(z[2]["prediction"]),
            )
            assert symmetry["swap_sum_abs"] <= 1e-5 and symmetry["identity_abs"] == 0
        groups = {}
        for split in ["train", "validation", "test"]:
            f = frame if split == "test" else pd.read_parquet(root / f"{split}.parquet")
            groups[split] = {
                k: set(f[k])
                for k in ["compound_group"] + (["protein_group"] if task == "bind" else [])
            }
        for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
            for k in groups[a]:
                assert not groups[a][k] & groups[b][k]
        results[task] = dict(
            status="PASS",
            device=device,
            validation=checks,
            native_ensemble_test_predictions_max_abs=error,
            split_groups_disjoint=True,
            symmetry=symmetry,
            test_labels_decoded=False,
            tolerance=1e-5,
        )
    return dict(
        schema="minimol_davis_native_parity_v1",
        results=results,
        code_sha256=sha256_file(__file__),
        original_strict_swap_assertion="FAILED:batch floating-point swap sum~1.94e-8;identity=0;no weights changed;corrected numerical tolerance1e-5",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    r = verify(a.device)
    write_json(a.out, r)
    print({k: v["status"] for k, v in r["results"].items()})

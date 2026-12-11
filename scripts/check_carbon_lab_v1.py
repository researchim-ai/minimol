"""Bounded real-weight integration smoke of all implemented Carbon-A tasks on TRAIN."""

import argparse
import json
from pathlib import Path

from minimol import carbon_lab as lab


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="/home/user/workspace/models/Carbon-A-1.2B")
    p.add_argument("--snapshot", default="configs/lab/carbon_a_local_v1.json")
    p.add_argument("--input", default="artifacts/carbon_lab_v1/input.json")
    p.add_argument("--labels", default="artifacts/carbon_lab_v1/labels.npz")
    p.add_argument("--variants", default="artifacts/carbon_lab_v1/variants.json")
    p.add_argument("--out", default="artifacts/carbon_lab_v1/all_scenarios")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    records = lab.read_records(args.input, max_bases=4096)
    labels = lab.reference_labels(args.labels, records)
    variants = json.loads(Path(args.variants).read_text())
    scenarios = [k for k, v in lab.SCENARIOS.items() if v[0] == "implemented"]
    for scenario in scenarios:
        lab.validate_task(records, scenario, labels, variants)
    inventory = lab.inspect_model(args.model, args.snapshot)
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=False)
    code_hashes = {p: lab.sha(p) for p in [__file__, lab.__file__]}
    predictor = lab.CarbonPredictor(args.model, args.device)
    results = {}
    for scenario in scenarios:
        out = root / scenario
        out.mkdir()
        results[scenario] = lab.execute(
            records, scenario, predictor, out, labels=labels, variants=variants
        )
    if any(lab.sha(p) != digest for p, digest in code_hashes.items()):
        raise ValueError("executed source changed during smoke")
    lab.write(
        root / "report.json",
        dict(
            status="PASS_ALL_SEVEN_REAL_WEIGHT_SCENARIOS",
            parameters=predictor.parameters,
            forward_calls=predictor.calls,
            scenarios=results,
            model=inventory,
            inputs_sha256={p: lab.sha(p) for p in [args.input, args.labels, args.variants]},
            source_sha256=code_hashes,
            scope="Functional integration on one2040bp previously used TRAIN crop; not independent quality or broad task validation",
            decoder_executed=False,
            training_executed=False,
            independent_test=False,
        ),
    )
    lab.write(
        root / "manifest.json",
        dict(files={str(p.relative_to(root)): lab.sha(p) for p in root.rglob("*") if p.is_file()}),
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Audit every development task cohort using a frozen, bounded v2 workflow."""
import argparse
from pathlib import Path

from minimol.decision_lora import fingerprint, load_records
from minimol.decision_runtime import DecisionModel
from minimol.evaluation.decision_robustness import audit_robustness
from minimol.training.decision_workflow import atomic_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', required=True)
    p.add_argument('--data', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--device', default='cpu')
    p.add_argument('--groups-per-cohort', type=int, default=16)
    p.add_argument('--seed', type=int, default=11)
    args = p.parse_args()
    if Path(args.out).exists():
        raise ValueError('refusing to overwrite audit')
    records = load_records(args.data)
    model = DecisionModel.load(args.run, device=args.device)
    result = audit_robustness(records, model.predict,
                              groups_per_cohort=args.groups_per_cohort, seed=args.seed)
    result.update(data_sha256=fingerprint(args.data), model_version=model.model_version,
                  source_sha256={str(path): fingerprint(path) for path in [
                      Path(__file__), Path(__file__).parents[1]/'src/minimol/evaluation/decision_robustness.py']})
    atomic_json(args.out, result)


if __name__ == '__main__':
    main()

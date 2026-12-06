#!/usr/bin/env python3
"""Audit all development rule conjunctions separately, without test labels."""
import argparse
from pathlib import Path

from minimol.data.decision_compositions import DEV_MASKS, rule_mask
from minimol.decision_lora import fingerprint, load_records
from minimol.decision_runtime import DecisionModel
from minimol.evaluation.decision_robustness import audit_robustness
from minimol.training.decision_workflow import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    if Path(args.out).exists():
        raise ValueError('new audit output required')
    records = load_records(args.data)
    if any(r.split == 'test' for r in records):
        raise ValueError('closed-test labels not allowed')
    records = [r for r in records if r.split == 'development']
    if {rule_mask(r.state) for r in records} != set(DEV_MASKS):
        raise ValueError('unexpected development conjunctions')
    model = DecisionModel.load(args.run, device=args.device)
    by_rule = {}
    for mask in DEV_MASKS:
        subset = [r for r in records if rule_mask(r.state) == mask]
        if len({r.group_id for r in subset}) < 128:
            raise ValueError('128 groups per rule required')
        result = audit_robustness(subset, model.predict, groups_per_cohort=128, seed=11)
        result.update(model_version=model.model_version, data_sha256=fingerprint(args.data))
        by_rule[str(mask)] = result
    atomic_json(args.out, {'model_version': model.model_version, 'data_sha256': fingerprint(args.data),
                           'by_rule': by_rule, 'scope': 'Gold-free development consistency by held-out conjunction; not correctness.'})


if __name__ == '__main__':
    main()

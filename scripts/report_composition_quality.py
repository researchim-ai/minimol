#!/usr/bin/env python3
"""Report/watch a synthetic composition screen without altering its workflow."""
import argparse
from functools import partial

import yaml

from minimol.evaluation.composition_quality import CompositionPolicy, composition_snapshot
from minimol.training.decision_observer import observe_stage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--policy', default='configs/evaluation/decision_compositions.yaml')
    parser.add_argument('--manifest')
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    with open(args.policy) as handle:
        policy = CompositionPolicy.model_validate(yaml.safe_load(handle))
    result = observe_stage(args.stage, args.out, partial(composition_snapshot, policy=policy),
                           manifest=args.manifest, watch=args.watch)
    print(result['development_decision'])


if __name__ == '__main__':
    main()

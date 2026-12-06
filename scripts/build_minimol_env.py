#!/usr/bin/env python3
"""Build a train/development environment bundle from existing measured caches."""

import argparse
import json

from minimol.environments.bundles import build_measured_bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["satmut", "lipophilicity"], required=True)
    parser.add_argument("--split", choices=["train", "validation"], default="train")
    parser.add_argument("--out", required=True)
    parser.add_argument("--tasks", type=int, default=32)
    parser.add_argument("--pool-size", type=int, default=16)
    parser.add_argument("--queries", type=int, default=4)
    args = parser.parse_args()
    print(
        json.dumps(
            build_measured_bundle(
                args.source, args.out, args.split, args.pool_size, args.queries, args.tasks
            )
        )
    )


if __name__ == "__main__":
    main()

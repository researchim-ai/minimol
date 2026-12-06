#!/usr/bin/env python3
"""Local single-worker environment server; public JSON tools, host-only labels."""

import argparse

from minimol.environments.bundles import load_bundle
from minimol.environments.server import create_app


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--mode", choices=["training", "evaluation"], default="training")
    parser.add_argument("--port", type=int, default=8008)
    args = parser.parse_args()
    tasks, outcomes, _ = load_bundle(args.bundle, args.mode)
    uvicorn.run(create_app(tasks, outcomes, args.mode), host="127.0.0.1", port=args.port, workers=1)


if __name__ == "__main__":
    main()

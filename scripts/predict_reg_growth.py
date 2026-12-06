#!/usr/bin/env python3
"""Reuse the strict JSONL activity CLI with the mean-only growth checkpoint loader."""

import importlib.util
from pathlib import Path

from minimol.reg_growth_runtime import load_growth


def main():
    spec = importlib.util.spec_from_file_location(
        "strict_reg_cli", Path(__file__).with_name("predict_reg_lowrank.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.load_lowrank = load_growth
    module.main()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Strict-FP32 JSONL activity inference for the self-contained folded checkpoint."""

import importlib.util
from pathlib import Path

import torch

from minimol.reg_folded_runtime import load_folded


def main():
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    spec = importlib.util.spec_from_file_location(
        "strict_reg_cli", Path(__file__).with_name("predict_reg_lowrank.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.load_lowrank = load_folded
    module.main()


if __name__ == "__main__":
    main()

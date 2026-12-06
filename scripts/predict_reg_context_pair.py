#!/usr/bin/env python3
"""JSONL DNA inference with self-contained own context pair research weights."""

import importlib.util
from pathlib import Path

import torch

from minimol.reg_context_pair_runtime import load_context_pair


def main():
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    spec = importlib.util.spec_from_file_location(
        "own_fusion_jsonl_cli", Path(__file__).with_name("predict_reg_lowrank.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.__doc__ = __doc__
    module.load_lowrank = load_context_pair
    module.main()


if __name__ == "__main__":
    main()

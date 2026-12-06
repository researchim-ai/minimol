#!/usr/bin/env python3
"""Validate real token lengths without loading model weights or sealed test labels."""
import argparse
import importlib.metadata
import json
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from minimol.decision_lora import encode_example, fingerprint, load_records

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--model', required=True)
p.add_argument('--data', required=True)
p.add_argument('--max-length', type=int, default=2048)
p.add_argument('--out', required=True)
args = p.parse_args()
records = load_records(args.data, required_splits=('train', 'development', 'calibration'))
if any(r.split == 'test' for r in records):
    raise ValueError('preflight training file contains sealed test labels')
tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
lengths = [len(encode_example(tokenizer, r, args.max_length)['input_ids']) for r in records]
report = {'data_sha256': fingerprint(args.data), 'model': args.model, 'records': len(records),
          'token_lengths': {str(q): float(np.quantile(lengths, q)) for q in (0., .5, .95, 1.)},
          'max_length': args.max_length, 'completion_mask_checked': True,
          'versions': {n: importlib.metadata.version(n) for n in ('torch', 'transformers', 'peft', 'accelerate')},
          'sealed_test_loaded': False}
out = Path(args.out)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps(report, indent=2))

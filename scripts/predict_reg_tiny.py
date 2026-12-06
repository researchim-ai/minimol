#!/usr/bin/env python3
"""Predict DNA regulatory activity from a local research bundle."""
import argparse
import json
from pathlib import Path

from minimol.reg_tiny_runtime import TinyRegPredictor

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--bundle', required=True)
p.add_argument('--input', required=True, help='JSON: candidates and optional thresholds_log2fc')
p.add_argument('--out', required=True)
p.add_argument('--device', default='cpu')
p.add_argument('--batch-size', type=int, default=128)
p.add_argument('--allow-out-of-domain', action='store_true')
a = p.parse_args()
source, out = Path(a.input), Path(a.out)
if out.exists() or out.resolve().is_relative_to(Path(a.bundle).resolve()):
    raise ValueError('new output outside the immutable bundle required')
request = json.loads(source.read_text())
if not isinstance(request, dict) or not {'candidates'} <= set(request) or set(request)-{'candidates', 'thresholds_log2fc'}:
    raise ValueError('input expects candidates and optional thresholds_log2fc only')
model = TinyRegPredictor.load(a.bundle, device=a.device)
result = model.predict(request['candidates'], thresholds=request.get('thresholds_log2fc', [.25, .75, 1.25, 1.75]),
    batch_size=a.batch_size, allow_out_of_domain=a.allow_out_of_domain)
out.parent.mkdir(parents=True, exist_ok=True)
with out.open('x') as f:
    json.dump(result, f, indent=2, allow_nan=False)
    f.write('\n')
print(json.dumps({'model_id': model.model_id, 'candidates': len(result['predictions']), 'output': str(out)}))

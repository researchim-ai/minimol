"""Content identities for local model weights and probability calibration."""
from __future__ import annotations

import json
from pathlib import Path

from minimol.decision_lora import fingerprint


def source_identity(model, revision):
    import hashlib
    if Path(model).is_dir():
        files = {p.name: fingerprint(p) for p in sorted(Path(model).iterdir())
                 if p.is_file() and p.suffix in {'.json', '.safetensors', '.jinja', '.txt'}}
        return {'kind': 'local_snapshot', 'files': files,
                'sha256': hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()}
    return {'kind': 'hub_revision', 'model': model, 'revision': revision}


def scoring_identity(args, tokenizer):
    import hashlib
    return {'base': source_identity(args.model, args.revision),
            'tokenizer_sha256': hashlib.sha256(json.dumps(tokenizer.get_vocab(), sort_keys=True).encode()).hexdigest(),
            'chat_template_sha256': hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
            'quantization': 'nf4' if args.qlora else 'none',
            'compute_dtype': args.compute_dtype,
            'max_length': args.max_length, 'policy': 'sum_completion_and_eos_v1',
            'adapter_sha256': fingerprint(Path(args.adapter) / 'adapter_model.safetensors') if getattr(args, 'adapter', None) else None}


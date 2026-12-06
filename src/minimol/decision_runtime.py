"""Local gold-free SDK for finite-answer Decision adapters."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from minimol.decision_lora import InferenceRequest, canonical, fingerprint, predict_request
from minimol.decision_provenance import scoring_identity, source_identity


class DecisionModel:
    def __init__(self, model, tokenizer, *, identity, max_length=2048, calibration=None):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.identity = identity
        self.max_length = max_length
        self.temperature = 1.
        self.calibration_version = None
        if calibration:
            artifact = json.loads(Path(calibration).read_text())
            if artifact.get('identity') != identity or artifact.get('fit_split') != 'calibration':
                raise ValueError('calibration does not match model/tokenizer/adapter/scoring identity')
            self.temperature = artifact['temperature']
            self.calibration_version = fingerprint(calibration)
        self.model_version = 'minimol-decision-' + hashlib.sha256(canonical(identity).encode()).hexdigest()[:12]

    @classmethod
    def load(cls, run, *, device='cpu', calibration=None):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        run = Path(run)
        metadata = json.loads((run/'run.json').read_text())
        signature = metadata['signature']
        base, revision = metadata.get('base_local_path') or signature['model'], signature['revision']
        if source_identity(base, revision) != signature['base_identity']:
            raise ValueError('base snapshot changed since training')
        tokenizer = AutoTokenizer.from_pretrained(base, revision=revision, trust_remote_code=False, local_files_only=True)
        cuda = device.startswith('cuda')
        dtype = torch.bfloat16 if cuda and torch.cuda.is_bf16_supported() else torch.float32
        kwargs = {'revision': revision, 'trust_remote_code': False, 'local_files_only': True, 'torch_dtype': dtype}
        if signature['qlora']:
            if not cuda:
                raise ValueError('NF4 adapter runtime requires a CUDA device for this recipe')
            kwargs['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
            kwargs['device_map'] = {'': device}
        model = AutoModelForCausalLM.from_pretrained(base, **kwargs)
        if not signature['qlora']:
            model.to(device)
        model = PeftModel.from_pretrained(model, run/'adapter')
        args = SimpleNamespace(model=base, revision=revision, qlora=signature['qlora'],
                               max_length=signature['max_length'], adapter=str(run/'adapter'), compute_dtype=str(dtype))
        identity = scoring_identity(args, tokenizer)
        model.config.use_cache = False
        return cls(model, tokenizer, identity=identity, max_length=signature['max_length'], calibration=calibration)

    def predict(self, request):
        request = request if isinstance(request, InferenceRequest) else InferenceRequest.model_validate(request)
        if any(q.schema_version != 'minimol.decision.v1' for q in request.questions):
            raise ValueError('unsupported decision schema_version')
        result = predict_request(self.model, self.tokenizer, request, self.max_length, self.temperature)
        result.update(model_version=self.model_version, calibration_version=self.calibration_version,
                      calibration_status='calibrated' if self.calibration_version else 'uncalibrated',
                      scope='research prototype; biological quality requires domain validation')
        return result

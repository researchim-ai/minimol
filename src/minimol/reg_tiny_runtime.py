"""Portable research inference for compact Reg models; no training-data access."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator

from minimol.data.sequences import normalize_sequence
from minimol.models.blocks import count_parameters
from minimol.models.tiny_screen import TinyScreen, event_probability


class TinyRegManifest(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    format: Literal['minimol.reg.tiny.v1'] = 'minimol.reg.tiny.v1'
    recipe: Literal['huber', 'distribution', 'positional']
    assays: list[str] = Field(min_length=1, max_length=32)
    seed: int
    param_count: int = Field(gt=0)
    weights_sha256: str = Field(pattern='^[0-9a-f]{64}$')
    data_sha256: str = Field(pattern='^[0-9a-f]{64}$')
    source_checkpoint_sha256: str = Field(pattern='^[0-9a-f]{64}$')
    architecture_hashes: dict[str, str]
    temperature: float = Field(gt=0)
    constant_scale: list[float] | None = None
    calibration_thresholds: list[float] = Field(min_length=1)
    training_length_min: int = Field(ge=1)
    training_length_max: int = Field(ge=1, le=4096)
    calibration_device_type: Literal['cpu', 'cuda']
    output_space: Literal['raw_log2fc'] = 'raw_log2fc'
    license_status: Literal['LOCAL_USE'] = 'LOCAL_USE'
    evidence_status: Literal['research_development_only'] = 'research_development_only'
    release_decision: Literal['NOT_READY'] = 'NOT_READY'

    @model_validator(mode='after')
    def validate_metadata(self):
        if len(set(self.assays)) != len(self.assays) or any(not a.strip() for a in self.assays):
            raise ValueError('unique nonempty assay names required')
        if self.training_length_min > self.training_length_max:
            raise ValueError('invalid training sequence length range')
        if self.recipe == 'huber':
            if (self.constant_scale is None or len(self.constant_scale) != len(self.assays)
                    or any(not math.isfinite(v) or v <= 0 for v in self.constant_scale)):
                raise ValueError('Huber requires positive frozen per-assay calibration scales')
        elif self.constant_scale is not None:
            raise ValueError('distribution recipes use their own predicted scales')
        if not all(math.isfinite(v) for v in self.calibration_thresholds):
            raise ValueError('finite calibration thresholds required')
        expected = {'tiny_screen.py', 'blocks.py', 'sequences.py'}
        if set(self.architecture_hashes) != expected or any(
                len(h) != 64 or any(c not in '0123456789abcdef' for c in h) for h in self.architecture_hashes.values()):
            raise ValueError('complete model/sequence implementation hashes required')
        return self


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def architecture_hashes():
    root = Path(__file__).parent
    return {name: digest(root/path) for name, path in {
        'tiny_screen.py': 'models/tiny_screen.py', 'blocks.py': 'models/blocks.py',
        'sequences.py': 'data/sequences.py'}.items()}


def encode_batch(sequences):
    lengths = np.asarray([len(s) for s in sequences])
    width = int(lengths.max())
    codes = np.full((len(sequences), width), 4, dtype=np.int64)
    table = np.full(256, -1, dtype=np.int64)
    table[np.frombuffer(b'ACGTN', dtype=np.uint8)] = np.arange(5)
    for i, text in enumerate(sequences):
        codes[i, :len(text)] = table[np.frombuffer(text.encode('ascii'), dtype=np.uint8)]
    x = torch.zeros(len(sequences), 5, width, dtype=torch.float32)
    x.scatter_(1, torch.from_numpy(codes).unsqueeze(1), 1.)
    mask = torch.from_numpy(np.arange(width)[None, :] < lengths[:, None])
    return x, None if bool(mask.all()) else mask


class TinyRegPredictor:
    """DNA -> raw log2FC locations and logistic exceedance probabilities."""

    def __init__(self, model, manifest, device='cpu'):
        self.manifest = TinyRegManifest.model_validate(manifest)
        if count_parameters(model) != self.manifest.param_count:
            raise ValueError('model parameter count differs from bundle')
        self.device = torch.device(device)
        self.model = model.to(self.device).float().eval()
        identity = json.dumps(self.manifest.model_dump(), sort_keys=True, separators=(',', ':'))
        self.model_id = 'minimol-reg-tiny-'+hashlib.sha256(identity.encode()).hexdigest()[:16]

    @classmethod
    def load(cls, directory, *, device='cpu'):
        from safetensors.torch import load_file

        directory = Path(directory)
        manifest = TinyRegManifest.model_validate_json((directory/'manifest.json').read_text())
        weights = directory/'model.safetensors'
        if weights.stat().st_size > 16*1024**2 or digest(weights) != manifest.weights_sha256:
            raise ValueError('bundle weights changed or exceed compact model budget')
        if manifest.architecture_hashes != architecture_hashes():
            raise ValueError('bundle requires a different model/sequence implementation')
        model = TinyScreen(manifest.recipe, n_assays=len(manifest.assays))
        state = load_file(str(weights), device='cpu')
        if any(not bool(torch.isfinite(value).all()) for value in state.values()):
            raise ValueError('nonfinite bundle weights')
        model.load_state_dict(state, strict=True)
        return cls(model, manifest, device)

    def predict(self, candidates, *, thresholds=(.25, .75, 1.25, 1.75), batch_size=128,
                allow_out_of_domain=False):
        if not isinstance(candidates, (list, tuple)) or not 1 <= len(candidates) <= 1024:
            raise ValueError('one to1024 DNA candidates required')
        if type(batch_size) is not int or not 1 <= batch_size <= 128:
            raise ValueError('batch_size must be an integer in1..128')
        if type(allow_out_of_domain) is not bool:
            raise ValueError('allow_out_of_domain must be an explicit boolean')
        if (not isinstance(thresholds, (list, tuple)) or not 1 <= len(thresholds) <= 64
                or any(type(v) not in (int, float) or not math.isfinite(v) or abs(v) > 1e6 for v in thresholds)):
            raise ValueError('one to64 finite numeric log2FC thresholds in[-1e6,1e6] required')
        if len(set(thresholds)) != len(thresholds):
            raise ValueError('thresholds must be unique')
        ids, sequences, domains = [], [], []
        for item in candidates:
            if (not isinstance(item, dict) or set(item) != {'id', 'sequence'}
                    or not isinstance(item['id'], str) or not item['id'].strip()
                    or not isinstance(item['sequence'], str)):
                raise ValueError('each candidate needs exactly nonempty id and DNA sequence strings')
            sequence = normalize_sequence(item['sequence'])
            length = len(sequence)
            if length > 4096:
                raise ValueError('DNA exceeds4096 bases; sequences are never truncated')
            domain = self.manifest.training_length_min <= length <= self.manifest.training_length_max
            if not domain and not allow_out_of_domain:
                raise ValueError('DNA length outside training range; explicitly opt in to out-of-domain research inference')
            ids.append(item['id'])
            sequences.append(sequence)
            domains.append(domain)
        if len(set(ids)) != len(ids) or sum(map(len, sequences)) > 262144:
            raise ValueError('candidate IDs must be unique and request limited to262144 total bases')
        rows = []
        with torch.inference_mode():
            for start in range(0, len(sequences), batch_size):
                x, mask = encode_batch(sequences[start:start+batch_size])
                output = self.model(x.to(self.device), mask.to(self.device) if mask is not None else None)
                if isinstance(output, tuple):
                    mu, scale = output
                else:
                    mu = output
                    scale = mu.new_tensor(self.manifest.constant_scale).reshape(1, -1).expand_as(mu)
                p = event_probability(mu, mu.new_tensor(thresholds), scale, self.manifest.temperature)
                if not bool(torch.isfinite(mu).all() and torch.isfinite(scale).all() and torch.isfinite(p).all()):
                    raise ValueError('model returned nonfinite predictions')
                mu, effective, p = mu.cpu(), (scale*self.manifest.temperature).cpu(), p.cpu()
                for i in range(len(mu)):
                    index = start+i
                    rows.append({'id': ids[index], 'sequence_length': len(sequences[index]),
                        'within_training_length_range': domains[index],
                        'assays': {assay: {'location_log2fc': float(mu[i, j]),
                            'effective_logistic_scale_log2fc': float(effective[i, j]),
                            'probability_above': p[i, j].tolist()} for j, assay in enumerate(self.manifest.assays)}})
        low, high = min(self.manifest.calibration_thresholds), max(self.manifest.calibration_thresholds)
        return {'model_id': self.model_id, 'recipe': self.manifest.recipe,
            'param_count': self.manifest.param_count, 'thresholds_log2fc': list(thresholds),
            'predictions': rows, 'license_status': self.manifest.license_status,
            'evidence_status': self.manifest.evidence_status, 'release_decision': 'NOT_READY',
            'research_use_only': True, 'inference_device_type': self.device.type,
            'calibration_device_type_matches': self.device.type == self.manifest.calibration_device_type,
            'thresholds_outside_calibration_range': any(t < low or t > high for t in thresholds)}

    def rank(self, candidates, *, assay, threshold, top_k=None, batch_size=128,
             allow_out_of_domain=False):
        """Rank DNA by probability of exceeding one explicit activity threshold.

        This is a deterministic use of the predictor, not validated experimental
        hit enrichment. Equal probabilities prefer location, then candidate ID.
        """
        if assay not in self.manifest.assays:
            raise ValueError('unsupported assay; use a name recorded in the bundle')
        if top_k is not None and (type(top_k) is not int or top_k < 1):
            raise ValueError('top_k must be a positive integer')
        result = self.predict(candidates, thresholds=[threshold], batch_size=batch_size,
            allow_out_of_domain=allow_out_of_domain)
        rows = sorted(result['predictions'], key=lambda row: (
            -row['assays'][assay]['probability_above'][0],
            -row['assays'][assay]['location_log2fc'], row['id']))
        selected = rows[:top_k] if top_k is not None else rows
        return {**{k: v for k, v in result.items() if k != 'predictions'},
            'assay': assay, 'ranking_criterion': 'probability_above_threshold',
            'ranking': [{'rank': i+1, 'id': row['id'],
                'probability_above_threshold': row['assays'][assay]['probability_above'][0],
                'location_log2fc': row['assays'][assay]['location_log2fc'],
                'within_training_length_range': row['within_training_length_range']}
                for i, row in enumerate(selected)],
            'experimental_hit_enrichment_validated': False}

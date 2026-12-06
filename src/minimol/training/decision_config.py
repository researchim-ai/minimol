"""Single validated configuration contract for the next adapter runner version."""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator


class DecisionRunConfig(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True,allow_inf_nan=False)
    model: str=Field(default='Qwen/Qwen3-0.6B',min_length=1)
    revision: str|None=Field(default=None,pattern=r'^[0-9a-f]{40}$')
    rank: int=Field(default=16,gt=0)
    alpha: int|None=Field(default=None,gt=0)
    dropout: float=Field(default=.05,ge=0,lt=1)
    max_length: int=Field(default=2048,gt=0)
    batch_size: int=Field(default=1,gt=0)
    accumulation: int=Field(default=16,gt=0)
    lr: float=Field(default=1e-4,gt=0)
    warmup_ratio: float=Field(default=.05,ge=0,lt=1)
    epochs: int=Field(default=3,gt=0)
    seed: int=Field(default=11,ge=0)
    max_steps: int=Field(default=-1,ge=-1)
    qlora: bool=False
    rslora: bool=False
    initial_adapter: str|None=None
    eval_steps: int|None=Field(default=None,gt=0)

    @model_validator(mode='after')
    def resolve(self):
        if self.max_steps==0:
            raise ValueError('max_steps is -1 for epochs or a positive step budget')
        if self.alpha is None:
            self.alpha=self.rank*2
        return self


def resolve_decision_run(payload=None):
    return DecisionRunConfig.model_validate(payload or {}).model_dump()


DECISION_RUN_DEFAULTS=DecisionRunConfig().model_dump()

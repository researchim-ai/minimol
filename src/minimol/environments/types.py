"""Public task fields are separate from private outcome storage."""

import math
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, frozen=True)


class Edit(StrictModel):
    position_zero_based: int = Field(ge=0)
    reference: Literal["A", "C", "G", "T"]
    alternative: Literal["A", "C", "G", "T"]


class Candidate(StrictModel):
    id: str = Field(min_length=1, max_length=512)
    smiles: str | None = None
    sequence: str | None = None
    edit: Edit | None = None
    prediction: float | None = None
    uncertainty: float | None = Field(default=None, ge=0)
    prediction_source: str | None = None

    @model_validator(mode="after")
    def prediction_provenance(self):
        if (
            self.prediction is not None or self.uncertainty is not None
        ) and not self.prediction_source:
            raise ValueError("prediction/uncertainty requires explicit provenance")
        return self


class TaskContext(StrictModel):
    assay_id: str
    reference_sequence: str | None = None
    family: str | None = None
    cell: str | None = None
    condition: str | None = None
    endpoint: str | None = None


class SelectionTask(StrictModel):
    schema_version: Literal["minimol_selection_v1"] = "minimol_selection_v1"
    task_id: str = Field(min_length=1)
    split: Literal["train", "validation", "test", "heldout"]
    domain: Literal["dna", "molecule"]
    context: TaskContext
    candidates: tuple[Candidate, ...] = Field(min_length=1)
    outcome_kind: Literal[
        "experimental_fit", "experimental_measurement", "surrogate_prediction", "synthetic"
    ]
    source: str
    source_sha256: str
    license_status: str
    units: str
    direction: Literal["maximize", "minimize"] = "maximize"
    public_baseline: float = 0.0
    query_budget: int = Field(ge=1)
    step_budget: int = Field(ge=1)
    query_cost: float = Field(default=0.01, ge=0)
    invalid_penalty: float = Field(default=0.1, gt=0)
    success_threshold: float | None = None

    @model_validator(mode="after")
    def invariants(self):
        ids = [c.id for c in self.candidates]
        if (
            len(set(ids)) != len(ids)
            or self.query_budget > len(ids)
            or self.step_budget < self.query_budget
        ):
            raise ValueError("unique candidates and feasible query/step budgets required")
        if not math.isfinite(self.public_baseline):
            raise ValueError("finite public baseline required")
        return self


class Query(StrictModel):
    type: Literal["query"]
    candidate_id: str


class Submit(StrictModel):
    type: Literal["submit"]
    candidate_id: str


class Abstain(StrictModel):
    type: Literal["abstain"]


ACTION = TypeAdapter(Annotated[Query | Submit | Abstain, Field(discriminator="type")])

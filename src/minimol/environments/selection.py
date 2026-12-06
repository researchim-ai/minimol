"""Budgeted retrospective experiment selection with query-only label disclosure."""

import copy
import hashlib
import json
import math
import random

from pydantic import ValidationError

from minimol.environments.types import ACTION, SelectionTask


class SelectionEnv:
    """Trusted host-side environment. Python private attributes are not a sandbox."""

    def __init__(self, task: SelectionTask, outcomes: dict[str, float], mode="training"):
        if mode not in {"training", "evaluation"}:
            raise ValueError("unknown environment mode")
        if mode == "training" and task.split != "train":
            raise ValueError("training environments require train tasks")
        values = {k: float(v) for k, v in outcomes.items()}
        if set(values) != {c.id for c in task.candidates} or not all(
            math.isfinite(v) for v in values.values()
        ):
            raise ValueError("private finite outcomes must align exactly with public candidates")
        # Deep-copy the public contract; nested mutable containers never alias the caller.
        self.task = task.model_copy(deep=True)
        self._outcomes = values
        self._active = False

    def reset(self, seed=0):
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            raise ValueError("nonnegative integer seed required")
        self._active = True
        self._done = False
        self._observed = {}
        self._steps = 0
        self._return = 0.0
        self._terminated = False
        self._truncated = False
        self._selected = None
        self._progress_best = self._score(self.task.public_baseline)
        self._order = list(self.task.candidates)
        random.Random(seed).shuffle(self._order)
        public = self.task.model_dump(mode="json")
        self._episode_id = hashlib.sha256(
            json.dumps([public, seed], sort_keys=True).encode()
        ).hexdigest()[:24]
        self._trace = []
        return self._observation(), {
            "scope": "retrospective pool replay",
            "outcome_kind": self.task.outcome_kind,
        }

    def _score(self, value):
        return value if self.task.direction == "maximize" else -value

    def _observation(self):
        available = [c.id for c in self._order if c.id not in self._observed]
        return {
            "schema_version": "minimol_selection_observation_v1",
            "task_id": self.task.task_id,
            "episode_id": self._episode_id,
            "domain": self.task.domain,
            "split": self.task.split,
            "context": self.task.context.model_dump(mode="json", exclude_none=True),
            "source": self.task.source,
            "source_sha256": self.task.source_sha256,
            "units": self.task.units,
            "license_status": self.task.license_status,
            "outcome_kind": self.task.outcome_kind,
            "scope": "retrospective pool replay; querying reveals an existing value, not a new wet-lab experiment",
            "direction": self.task.direction,
            "public_baseline": self.task.public_baseline,
            "query_cost": self.task.query_cost,
            "success_threshold": self.task.success_threshold,
            "candidates": [c.model_dump(mode="json", exclude_none=True) for c in self._order],
            "observed": dict(self._observed),
            "query_budget_remaining": self.task.query_budget - len(self._observed),
            "step_budget_remaining": self.task.step_budget - self._steps,
            "valid_actions": {
                "query": [] if self._done else available,
                "submit": [] if self._done else list(self._observed),
                "abstain": not self._done,
            },
            "selected_id": self._selected,
            "done": self._done,
        }

    def _finish(self, candidate_id, truncated=False):
        self._selected = candidate_id
        self._done = True
        self._truncated = truncated
        self._terminated = not truncated
        score = self._score(
            self.task.public_baseline if candidate_id is None else self._observed[candidate_id]
        )
        # Cancels prior progress for abstention/submitting a worse measured candidate.
        return score - self._progress_best

    def step(self, action):
        if not self._active or self._done:
            raise RuntimeError("reset required before step or after episode completion")
        before = self._observation()
        self._steps += 1
        error = None
        reward = 0.0
        try:
            if not isinstance(action, dict):
                raise ValueError("JSON object action required")
            parsed = ACTION.validate_python(action)
        except (ValidationError, ValueError):
            parsed = None
            error = "invalid_action_schema"
        if parsed is not None:
            if parsed.type == "query":
                key = parsed.candidate_id
                if key not in self._outcomes:
                    error = "unknown_candidate"
                elif key in self._observed:
                    error = "duplicate_query"
                else:
                    value = self._outcomes[key]  # The only private outcome read during interaction.
                    self._observed[key] = value
                    new_best = max(self._progress_best, self._score(value))
                    reward = new_best - self._progress_best - self.task.query_cost
                    self._progress_best = new_best
            elif parsed.type == "submit":
                if parsed.candidate_id not in self._observed:
                    error = "submit_requires_observation"
                else:
                    reward += self._finish(parsed.candidate_id)
            else:
                reward += self._finish(None)
        if error:
            reward -= self.task.invalid_penalty
        if not self._done and (
            len(self._observed) >= self.task.query_budget or self._steps >= self.task.step_budget
        ):
            selected = (
                max(self._observed, key=lambda k: self._score(self._observed[k]))
                if self._observed
                else None
            )
            reward += self._finish(selected, truncated=True)
        self._return += reward
        obs = self._observation()
        info = {
            "error": error,
            "selected_id": self._selected,
            "episode_return": self._return,
            "finish_reason": "budget_exhausted"
            if self._truncated
            else "submitted_or_abstained"
            if self._done
            else None,
            "outcome_kind": self.task.outcome_kind,
        }
        if self._done and self.task.success_threshold is not None:
            info["success"] = self._selected is not None and self._score(
                self._observed[self._selected]
            ) >= self._score(self.task.success_threshold)
        self._trace.append(
            {
                "observation": before,
                "action": copy.deepcopy(action),
                "reward": float(reward),
                "next_observation": obs,
                "terminated": self._terminated,
                "truncated": self._truncated,
                "info": info,
            }
        )
        return (
            copy.deepcopy(obs),
            float(reward),
            self._terminated,
            self._truncated,
            copy.deepcopy(info),
        )

    def trajectory(self):
        return copy.deepcopy(self._trace)

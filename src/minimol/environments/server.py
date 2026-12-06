"""Local stateful tool API. Host-only outcome storage is never serialized."""

import threading
import uuid

from minimol.environments.selection import SelectionEnv
from minimol.environments.types import ACTION, StrictModel


def create_app(tasks, outcomes, mode="training", session_limit=64):
    from fastapi import FastAPI, HTTPException

    if mode not in {"training", "evaluation"} or session_limit < 1:
        raise ValueError("valid mode and positive session limit required")
    if mode == "training" and any(t.split != "train" for t in tasks.values()):
        raise ValueError("training server rejects evaluation tasks")
    # Validate host bundles before exposing any session.
    for task_id, task in tasks.items():
        SelectionEnv(task, outcomes[task_id], mode)

    class Reset(StrictModel):
        task_id: str
        seed: int = 0

    class ActionRequest(StrictModel):
        action: dict

    app = FastAPI(title="Minimol Selection Environment", version="0.1")
    registry_lock = threading.RLock()
    sessions = {}

    def session(session_id):
        with registry_lock:
            if session_id not in sessions:
                raise HTTPException(404, "unknown session")
            return sessions[session_id]

    @app.get("/schema")
    def schema():
        return {
            "protocol": "minimol_selection_v1",
            "mode": mode,
            "actions": ACTION.json_schema(),
            "scope": "retrospective library replay, not a laboratory control system",
        }

    @app.get("/tasks")
    def catalog():
        return [
            {
                "task_id": t.task_id,
                "domain": t.domain,
                "split": t.split,
                "outcome_kind": t.outcome_kind,
                "candidates": len(t.candidates),
            }
            for t in tasks.values()
        ]

    @app.post("/reset")
    def reset(request: Reset):
        if request.task_id not in tasks:
            raise HTTPException(404, "unknown task")
        if request.seed < 0:
            raise HTTPException(422, "nonnegative seed required")
        with registry_lock:
            if len(sessions) >= session_limit:
                raise HTTPException(429, "session limit reached; close completed sessions")
            core = SelectionEnv(tasks[request.task_id], outcomes[request.task_id], mode)
            obs, info = core.reset(request.seed)
            key = uuid.uuid4().hex
            sessions[key] = (core, threading.RLock())
        return {"session_id": key, "observation": obs, "info": info}

    @app.post("/sessions/{session_id}/step")
    def step(session_id: str, request: ActionRequest):
        core, lock = session(session_id)
        with lock:
            try:
                obs, reward, terminated, truncated, info = core.step(request.action)
            except RuntimeError:
                raise HTTPException(409, "episode finished; create a new session") from None
        return {
            "observation": obs,
            "reward": reward,
            "terminated": terminated,
            "truncated": truncated,
            "info": info,
        }

    @app.delete("/sessions/{session_id}")
    def close(session_id: str):
        with registry_lock:
            if session_id not in sessions:
                raise HTTPException(404, "unknown session")
            del sessions[session_id]
        return {"closed": True}

    return app

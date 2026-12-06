"""Public-only transitions and explicitly labelled behavioral SFT examples."""

import json
import random


def run_policy(env, policy="random", seed=11):
    if policy not in {"random", "predicted_greedy"}:
        raise ValueError("unknown baseline policy")
    obs, _ = env.reset(seed)
    rng = random.Random(seed)
    while not obs["done"]:
        available = obs["valid_actions"]["query"]
        if policy == "random":
            chosen = rng.choice(available)
        else:
            scores = {c["id"]: c.get("prediction") for c in obs["candidates"]}
            if any(scores[k] is None for k in available):
                raise ValueError(
                    "greedy policy requires provenance-tagged predictions for every option"
                )
            sign = 1 if obs["direction"] == "maximize" else -1
            chosen = max(available, key=lambda k: sign * scores[k])
        obs, _, _, _, _ = env.step({"type": "query", "candidate_id": chosen})
    return env.trajectory()


def behavioral_sft(task, trajectory, policy):
    if task.split != "train":
        raise ValueError("SFT export requires train-only episodes")
    if not trajectory or any(step["info"]["error"] for step in trajectory):
        raise ValueError("nonempty schema-valid trajectory required for SFT export")
    messages = [
        {
            "role": "system",
            "content": "Choose an experiment candidate using measure, submit or abstain tools. Respect the query budget.",
        },
        {"role": "user", "content": json.dumps(trajectory[0]["observation"], sort_keys=True)},
    ]
    for i, step in enumerate(trajectory):
        action = step["action"]
        name = "measure" if action["type"] == "query" else action["type"]
        arguments = {} if name == "abstain" else {"candidate_id": action["candidate_id"]}
        call_id = f"call_{i}"
        messages.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": name, "arguments": arguments},
                    }
                ],
            }
        )
        messages.append(
            {
                "role": "tool",
                "name": name,
                "tool_call_id": call_id,
                "content": json.dumps(
                    {
                        "observation": step["next_observation"],
                        "reward": step["reward"],
                        "terminated": step["terminated"],
                        "truncated": step["truncated"],
                    },
                    sort_keys=True,
                ),
            }
        )
    return {
        "messages": messages,
        "task_id": task.task_id,
        "split": "train",
        "outcome_kind": task.outcome_kind,
        "behavior_policy": policy,
        "expert_demonstration": False,
        "source_sha256": task.source_sha256,
        "scope": "behavioral rollout format; not automatically an optimal policy or a biological ground-truth answer",
    }

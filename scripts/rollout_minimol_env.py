#!/usr/bin/env python3
"""Collect public transitions; optional explicitly non-expert behavioral SFT export."""

import argparse
import json
from pathlib import Path

from minimol.environments.bundles import load_bundle
from minimol.environments.rollouts import behavioral_sft, run_policy
from minimol.environments.selection import SelectionEnv
from minimol.training.decision_workflow import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--mode", choices=["training", "evaluation"], default="training")
    parser.add_argument("--policy", choices=["random", "predicted_greedy"], default="random")
    parser.add_argument("--export-behavior-sft", action="store_true")
    args = parser.parse_args()
    root = Path(args.out)
    if root.exists():
        raise ValueError("preserve previous rollout")
    tasks, outcomes, manifest = load_bundle(args.bundle, args.mode)
    if args.export_behavior_sft and manifest["split"] != "train":
        raise ValueError("no SFT export from evaluation splits")
    root.mkdir(parents=True)
    episodes = []
    with (root / "transitions.jsonl").open("x") as transitions:
        sft = (root / "behavioral_sft.jsonl").open("x") if args.export_behavior_sft else None
        try:
            for task_id, task in tasks.items():
                env = SelectionEnv(task, outcomes[task_id], args.mode)
                trajectory = run_policy(env, args.policy)
                for transition in trajectory:
                    transitions.write(json.dumps(transition) + "\n")
                if sft is not None:
                    sft.write(json.dumps(behavioral_sft(task, trajectory, args.policy)) + "\n")
                last = trajectory[-1]
                episodes.append(
                    {
                        "task_id": task_id,
                        "return": sum(step["reward"] for step in trajectory),
                        "queries": len(last["next_observation"]["observed"]),
                        "selected_id": last["info"]["selected_id"],
                        "success": last["info"].get("success"),
                    }
                )
        finally:
            if sft is not None:
                sft.close()
    atomic_json(
        root / "report.json",
        {
            "status": "COMPLETED_ROLLOUT_SMOKE",
            "policy": args.policy,
            "episodes": episodes,
            "split": manifest["split"],
            "task_count": len(tasks),
            "new_wet_lab_experiments": False,
            "LLM_training_performed": False,
            "expert_demonstrations": False,
            "scope": "environment execution on retrospective measured pools, not a trained-model benchmark",
        },
    )
    print(
        json.dumps(
            {"status": "completed", "episodes": len(tasks), "report": str(root / "report.json")}
        )
    )


if __name__ == "__main__":
    main()

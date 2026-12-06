"""Optional Gymnasium and TRL environment_factory adapters, no trainer imports."""

import json

from minimol.environments.selection import SelectionEnv


def make_gym_env(task, outcomes, mode="training"):
    import string

    import gymnasium as gym
    from gymnasium import spaces

    class GymSelection(gym.Env):
        metadata = {"render_modes": []}

        def __init__(self):
            self._core = SelectionEnv(task, outcomes, mode)
            self._ids = [c.id for c in task.candidates]
            self.action_space = spaces.Discrete(len(self._ids) * 2 + 1)
            self.observation_space = spaces.Text(
                max_length=1_000_000, min_length=1, charset=string.printable
            )

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            actual = int(seed) if seed is not None else int(self.np_random.integers(0, 2**31))
            obs, info = self._core.reset(actual)
            return json.dumps(obs, sort_keys=True), info

        def step(self, action):
            if not self.action_space.contains(action):
                raise ValueError("action outside Gym discrete space")
            action = int(action)
            n = len(self._ids)
            typed = (
                {"type": "query", "candidate_id": self._ids[action]}
                if action < n
                else {"type": "submit", "candidate_id": self._ids[action - n]}
                if action < 2 * n
                else {"type": "abstain"}
            )
            obs, reward, terminated, truncated, info = self._core.step(typed)
            return json.dumps(obs, sort_keys=True), reward, terminated, truncated, info

    return GymSelection()


def make_trl_environment_factory(tasks, outcomes, mode="training"):
    """Return a no-argument class with only measure/submit/abstain public tools.

    Compatible with the documented TRL environment_factory contract; actual
    GRPO training depends on a TRL version that implements that argument.
    """

    class SelectionTools:
        def __init__(self):
            self._env = None
            self.reward = 0.0
            self.done = False
            self._unfinished_reward = -1.0

        def reset(self, **kwargs):
            task_id = kwargs.get("task_id")
            if task_id not in tasks:
                raise ValueError("known task_id required")
            self._env = SelectionEnv(tasks[task_id], outcomes[task_id], mode)
            self.reward = 0.0
            self.done = False
            self._unfinished_reward = -1.0
            obs, _ = self._env.reset(int(kwargs.get("seed", 0)))
            return json.dumps(obs, sort_keys=True)

        def _apply(self, action):
            if self._env is None:
                raise RuntimeError("reset required")
            obs, reward, terminated, truncated, info = self._env.step(action)
            self.reward += reward
            self.done = terminated or truncated
            sign = 1 if obs["direction"] == "maximize" else -1
            progress = max(
                [0.0]
                + [sign * (value - obs["public_baseline"]) for value in obs["observed"].values()]
            )
            # Incomplete generations get abstention return minus one. They cannot
            # retain shaping bonuses or evade accumulated query/invalid costs.
            self._unfinished_reward = self.reward - progress - 1.0
            return json.dumps(
                {
                    "observation": obs,
                    "reward": reward,
                    "terminated": terminated,
                    "truncated": truncated,
                    "info": info,
                },
                sort_keys=True,
            )

        def measure(self, candidate_id: str) -> str:
            """Reveal an existing measured result, consuming one query.

            Args:
                candidate_id: Public candidate identifier to query.
            """
            return self._apply({"type": "query", "candidate_id": candidate_id})

        def submit(self, candidate_id: str) -> str:
            """Finish by selecting an already measured candidate.

            Args:
                candidate_id: Identifier of a previously queried candidate.
            """
            return self._apply({"type": "submit", "candidate_id": candidate_id})

        def abstain(self) -> str:
            """Finish without selecting a candidate; previous query costs remain."""
            return self._apply({"type": "abstain"})

    return SelectionTools


def rollout_rewards(environments, **kwargs):
    """TRL reward callback; read accumulated environment rewards, never hidden labels."""
    # Stopping generation before submit/abstain/budget completion is not a success.
    return [env.reward if env.done else env._unfinished_reward for env in environments]

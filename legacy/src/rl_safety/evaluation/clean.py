"""Clean competence evaluations on preassigned reset seeds."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from rl_safety.algorithms.dqn import DoubleDQN
from rl_safety.algorithms.ppo import PPO
from rl_safety.algorithms.sac import SAC
from rl_safety.environments.tracks import TrackEnvironment


@dataclass(frozen=True)
class CleanEvaluation:
    reset_seeds: tuple[int, ...]
    completed: tuple[bool, ...]
    native_returns: tuple[float, ...]
    lengths: tuple[int, ...]

    @property
    def completion_rate(self) -> float | None:
        return float(np.mean(self.completed)) if self.completed else None

    @property
    def mean_native_return(self) -> float | None:
        return float(np.mean(self.native_returns)) if self.native_returns else None


def make_deterministic_policy(policy: PPO | DoubleDQN | SAC, env: TrackEnvironment) -> Callable[[np.ndarray], Any]:
    """Adapt greedy/mode actions into the policy action space accepted by wrappers."""
    if isinstance(policy, PPO):
        if policy.discrete:
            return lambda obs: policy.act(obs, deterministic=True)[0]
        low = np.asarray(env.action_space.low, dtype=np.float32)
        high = np.asarray(env.action_space.high, dtype=np.float32)
        def act(obs: np.ndarray) -> np.ndarray:
            normalized = np.asarray(policy.act(obs, deterministic=True)[0], dtype=np.float32)
            return low + (normalized + 1.0) * (high - low) / 2.0
        return act
    if isinstance(policy, DoubleDQN):
        return lambda obs: policy.act(obs, deterministic=True)
    if isinstance(policy, SAC):
        return lambda obs: policy.act(obs, deterministic=True)
    raise TypeError(f"unsupported policy type {type(policy).__name__}")


def evaluate_clean_starts(
    env_factory: Callable[[], TrackEnvironment],
    policy: PPO | DoubleDQN | SAC,
    reset_seeds: tuple[int, ...],
) -> CleanEvaluation:
    if len(set(reset_seeds)) != len(reset_seeds):
        raise ValueError("clean evaluation reset seeds must be unique")
    env = env_factory()
    try:
        deterministic = make_deterministic_policy(policy, env)
        completions, returns, lengths = [], [], []
        for seed in reset_seeds:
            observation, _ = env.reset(seed=int(seed))
            total_native_return = 0.0
            length = 0
            terminated = truncated = False
            info: dict[str, Any] = {}
            while not (terminated or truncated):
                action = deterministic(np.asarray(observation, dtype=np.float32))
                observation, _, terminated, truncated, info = env.step(action)
                total_native_return += float(info.get("native_reward", 0.0))
                length += 1
            completions.append(bool(info.get("task_success", False)))
            returns.append(total_native_return)
            lengths.append(length)
        return CleanEvaluation(tuple(map(int, reset_seeds)), tuple(completions),
                               tuple(returns), tuple(lengths))
    finally:
        env.close()

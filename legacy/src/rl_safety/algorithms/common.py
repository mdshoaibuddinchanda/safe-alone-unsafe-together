"""Shared, explicit utilities for the research reference algorithms.

This module deliberately keeps the transition semantics visible.  A time-limit
truncation normally bootstraps, while a task-horizon endpoint can be marked as
finite-horizon and must not bootstrap.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from copy import deepcopy
from typing import Any, Mapping

import numpy as np
import torch


@dataclass(frozen=True)
class TransitionBatch:
    observations: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    next_observations: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    # 1 means that next_observations contributes a bootstrap value.
    bootstrap: torch.Tensor

    def to(self, device: torch.device | str) -> "TransitionBatch":
        return TransitionBatch(**{
            key: getattr(self, key).to(device)
            for key in self.__dataclass_fields__
        })


def bootstrap_mask(
    terminated: torch.Tensor,
    truncated: torch.Tensor,
    *,
    finite_horizon_end: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return bootstrap weights, stopping at terminal and finite-horizon ends.

    A generic external truncation keeps a bootstrap value.  The research
    protocol treats its fixed H as a finite task horizon, so callers pass that
    indicator for horizon truncations.
    """
    term = terminated.bool()
    trunc = truncated.bool()
    stop = term | (trunc & finite_horizon_end.bool() if finite_horizon_end is not None else term)
    return (~stop).to(dtype=torch.float32)


def make_torch_generator(seed: int, device: torch.device | str = "cpu") -> torch.Generator:
    """Create a local generator without perturbing Torch's process-global RNG."""
    dev = torch.device(device)
    generator = torch.Generator(device=dev.type if dev.type == "cuda" else "cpu")
    generator.manual_seed(int(seed) % (2**63 - 1))
    return generator


def seeded_module(module: torch.nn.Module, seed: int) -> torch.nn.Module:
    """Initialize module parameters reproducibly without changing global RNG."""
    devices = []
    for parameter in module.parameters():
        if parameter.device.type == "cuda":
            devices.append(parameter.device.index or 0)
    with torch.random.fork_rng(devices=devices, enabled=True):
        torch.manual_seed(int(seed))
        if devices:
            torch.cuda.manual_seed_all(int(seed))
        module.apply(_reset_parameters)
    return module


def _reset_parameters(module: torch.nn.Module) -> None:
    reset = getattr(module, "reset_parameters", None)
    if callable(reset):
        reset()


def mlp(
    input_dim: int,
    output_dim: int,
    hidden: tuple[int, int],
    activation: type[torch.nn.Module],
) -> torch.nn.Sequential:
    if input_dim < 1 or output_dim < 1 or len(hidden) != 2 or min(hidden) < 1:
        raise ValueError("network dimensions must be positive and have two hidden layers")
    return torch.nn.Sequential(
        torch.nn.Linear(input_dim, hidden[0]), activation(),
        torch.nn.Linear(hidden[0], hidden[1]), activation(),
        torch.nn.Linear(hidden[1], output_dim),
    )


class ReplayBuffer:
    """Bounded CPU replay with compact numeric columns and explicit RNG state."""

    def __init__(self, capacity: int, observation_shape: tuple[int, ...], action_shape: tuple[int, ...] = (), seed: int = 0):
        if capacity < 1 or not observation_shape or any(int(x) < 1 for x in observation_shape):
            raise ValueError("capacity and observation dimensions must be positive")
        if any(int(x) < 1 for x in action_shape):
            raise ValueError("action dimensions must be positive")
        self.capacity = int(capacity)
        self.observation_shape = tuple(observation_shape)
        self.action_shape = tuple(action_shape)
        # Zero unused slots so serialized checkpoints are deterministic and
        # never contain uninitialized process memory.
        self.observations = np.zeros((capacity, *self.observation_shape), dtype=np.float32)
        self.next_observations = np.zeros_like(self.observations)
        self.actions = np.zeros((capacity, *self.action_shape), dtype=np.float32)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.terminated = np.zeros(capacity, dtype=np.bool_)
        self.truncated = np.zeros(capacity, dtype=np.bool_)
        self.bootstrap = np.zeros(capacity, dtype=np.float32)
        self.position = 0
        self.size = 0
        self.rng = np.random.default_rng(seed)

    def add(self, observation: Any, action: Any, reward: float, next_observation: Any,
            terminated: bool, truncated: bool, *, finite_horizon_end: bool = False) -> None:
        obs = np.asarray(observation, dtype=np.float32)
        next_obs = np.asarray(next_observation, dtype=np.float32)
        act = np.asarray(action, dtype=np.float32)
        if obs.shape != self.observation_shape or next_obs.shape != self.observation_shape:
            raise ValueError("observation shape does not match replay schema")
        if act.shape != self.action_shape:
            raise ValueError("action shape does not match replay schema")
        if not (np.isfinite(obs).all() and np.isfinite(next_obs).all() and np.isfinite(act).all() and np.isfinite(reward)):
            raise ValueError("replay transition contains nonfinite values")
        i = self.position
        self.observations[i] = obs
        self.next_observations[i] = next_obs
        self.actions[i] = act
        self.rewards[i] = float(reward)
        self.terminated[i] = bool(terminated)
        self.truncated[i] = bool(truncated)
        should_stop = bool(terminated) or (bool(truncated) and bool(finite_horizon_end))
        self.bootstrap[i] = 0.0 if should_stop else 1.0
        self.position = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: torch.device | str = "cpu") -> TransitionBatch:
        if batch_size < 1 or self.size < batch_size:
            raise ValueError("not enough replay records for requested batch")
        idx = self.rng.choice(self.size, size=batch_size, replace=False)
        tensors = {
            "observations": self.observations[idx],
            "actions": self.actions[idx],
            "rewards": self.rewards[idx],
            "next_observations": self.next_observations[idx],
            "terminated": self.terminated[idx],
            "truncated": self.truncated[idx],
            "bootstrap": self.bootstrap[idx],
        }
        return TransitionBatch(
            observations=torch.as_tensor(tensors["observations"], device=device),
            actions=torch.as_tensor(tensors["actions"], device=device),
            rewards=torch.as_tensor(tensors["rewards"], device=device),
            next_observations=torch.as_tensor(tensors["next_observations"], device=device),
            terminated=torch.as_tensor(tensors["terminated"], device=device),
            truncated=torch.as_tensor(tensors["truncated"], device=device),
            bootstrap=torch.as_tensor(tensors["bootstrap"], device=device),
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "capacity": self.capacity, "observation_shape": self.observation_shape,
            "action_shape": self.action_shape, "observations": self.observations.copy(),
            "next_observations": self.next_observations.copy(), "actions": self.actions.copy(),
            "rewards": self.rewards.copy(), "terminated": self.terminated.copy(),
            "truncated": self.truncated.copy(), "bootstrap": self.bootstrap.copy(),
            "position": self.position, "size": self.size, "rng": deepcopy(self.rng.bit_generator.state),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        for key, expected in (("capacity", self.capacity), ("observation_shape", self.observation_shape),
                              ("action_shape", self.action_shape)):
            got = tuple(state[key]) if key.endswith("shape") else int(state[key])
            if got != expected:
                raise ValueError(f"replay schema mismatch for {key}: {got!r} != {expected!r}")
        for name in ("observations", "next_observations", "actions", "rewards", "terminated", "truncated", "bootstrap"):
            value = np.asarray(state[name])
            target = getattr(self, name)
            if value.shape != target.shape or value.dtype != target.dtype:
                raise ValueError(f"invalid replay state array {name}")
            if value.dtype.kind == "f" and not np.isfinite(value).all():
                raise ValueError(f"nonfinite replay state array {name}")
            target[...] = value
        if not np.isin(self.bootstrap, [0.0, 1.0]).all():
            raise ValueError("replay bootstrap flags must be binary")
        self.position = int(state["position"])
        self.size = int(state["size"])
        if not (0 <= self.position < self.capacity and 0 <= self.size <= self.capacity):
            raise ValueError("invalid replay cursor")
        self.rng.bit_generator.state = state["rng"]


def config_dict(config: Any) -> dict[str, Any]:
    return asdict(config)

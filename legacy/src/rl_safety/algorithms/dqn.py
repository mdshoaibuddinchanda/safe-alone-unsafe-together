"""Double DQN reference implementation with bounded uniform replay."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import ReplayBuffer, make_torch_generator, mlp


def double_dqn_target(
    rewards: torch.Tensor,
    bootstrap: torch.Tensor,
    online_next_q: torch.Tensor,
    target_next_q: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    """Double-DQN Bellman target: online argmax, target-network evaluation."""
    if online_next_q.ndim != 2 or target_next_q.shape != online_next_q.shape:
        raise ValueError("next-Q arrays must have matching [batch, actions] shapes")
    next_actions = online_next_q.argmax(dim=1, keepdim=True)
    next_q = target_next_q.gather(1, next_actions).squeeze(1)
    return rewards + float(gamma) * bootstrap * next_q


@dataclass(frozen=True)
class DQNConfig:
    learning_rate: float = 3e-4
    gamma: float = 0.99
    hidden: tuple[int, int] = (128, 128)
    replay_capacity: int = 50_000
    warmup_steps: int = 2_048
    update_every: int = 4
    batch_size: int = 64
    target_sync_steps: int = 1_000
    huber_delta: float = 1.0
    gradient_norm_cap: float = 10.0
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_fraction: float = 0.20
    adam_epsilon: float = 1e-5
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999

    def __post_init__(self) -> None:
        if self.learning_rate <= 0 or not 0 < self.gamma <= 1:
            raise ValueError("learning rate must be positive and gamma in (0,1]")
        if self.replay_capacity < 1 or self.warmup_steps < 0 or self.batch_size < 1:
            raise ValueError("invalid replay or batch settings")
        if self.update_every < 1 or self.target_sync_steps < 1 or self.huber_delta <= 0:
            raise ValueError("invalid DQN update settings")
        if self.gradient_norm_cap <= 0 or not 0 <= self.epsilon_end <= self.epsilon_start <= 1:
            raise ValueError("invalid gradient cap or epsilon schedule")
        if not 0 < self.epsilon_fraction <= 1:
            raise ValueError("epsilon_fraction must be in (0,1]")


class _QNetwork(nn.Module):
    def __init__(self, observation_dim: int, action_count: int, hidden: tuple[int, int]):
        super().__init__()
        self.net = mlp(observation_dim, action_count, hidden, nn.ReLU)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.net(observations)


class DoubleDQN:
    def __init__(self, observation_dim: int, action_count: int, *, config: DQNConfig | None = None,
                 seed: int = 0, device: torch.device | str = "cpu"):
        if observation_dim < 1 or action_count < 2:
            raise ValueError("DQN requires positive observations and at least two actions")
        self.config = config or DQNConfig()
        self.observation_dim = int(observation_dim)
        self.action_count = int(action_count)
        self.device = torch.device(device)
        with torch.random.fork_rng(devices=[self.device.index or 0] if self.device.type == "cuda" else []):
            torch.manual_seed(int(seed))
            self.online = _QNetwork(observation_dim, action_count, self.config.hidden).to(self.device)
            self.target = _QNetwork(observation_dim, action_count, self.config.hidden).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=self.config.learning_rate,
                                          eps=self.config.adam_epsilon,
                                          betas=(self.config.adam_beta1, self.config.adam_beta2))
        self.generator = make_torch_generator(seed + 1, self.device)
        self.replay = ReplayBuffer(self.config.replay_capacity, (observation_dim,), (), seed + 2)
        # Slot-local environment-step stamps support a truthful mean replay age.
        # -1 marks replay entries restored from checkpoints predating this field.
        self.replay_insert_steps = np.full(self.config.replay_capacity, -1, dtype=np.int64)
        self.environment_steps = 0
        self.gradient_steps = 0

    def epsilon(self, step: int, total_steps: int) -> float:
        """Linear epsilon schedule over the declared fit budget."""
        return self.epsilon_at(step, total_steps)

    def epsilon_at(self, step: int, total_steps: int) -> float:
        ramp = max(1, int(self.config.epsilon_fraction * total_steps))
        frac = min(max(float(step) / ramp, 0.0), 1.0)
        return self.config.epsilon_start + frac * (self.config.epsilon_end - self.config.epsilon_start)

    @torch.no_grad()
    def act(self, observation: Any, *, deterministic: bool = False,
            total_steps: int | None = None) -> int:
        obs = torch.as_tensor(observation, dtype=torch.float32, device=self.device).reshape(1, -1)
        if obs.shape[1] != self.observation_dim or not torch.isfinite(obs).all():
            raise ValueError("invalid DQN observation")
        if not deterministic:
            if total_steps is None or total_steps < 1:
                raise ValueError("total_steps is required for the frozen epsilon schedule")
            eps = self.epsilon_at(self.environment_steps, total_steps)
            if torch.rand((), generator=self.generator, device=self.device).item() < eps:
                return int(torch.randint(self.action_count, (), generator=self.generator, device=self.device).item())
        return int(self.online(obs).argmax(dim=-1).item())

    @torch.no_grad()
    def act_batch(self, observations: Any) -> np.ndarray:
        """Batched greedy inference; tie behavior matches scalar argmax (lowest index)."""
        obs = torch.as_tensor(observations, dtype=torch.float32, device=self.device)
        if obs.ndim != 2 or obs.shape[1] != self.observation_dim or not torch.isfinite(obs).all():
            raise ValueError("DQN batch must be finite [batch, observation_dim]")
        return self.online(obs).argmax(dim=-1).cpu().numpy()

    def observe(self, observation: Any, action: int, reward: float, next_observation: Any,
                terminated: bool, truncated: bool, *, finite_horizon_end: bool = False) -> None:
        if int(action) != action or not 0 <= int(action) < self.action_count:
            raise ValueError("DQN action must be an in-range discrete index")
        slot = self.replay.position
        insertion_step = self.environment_steps
        self.replay.add(observation, int(action), reward, next_observation, terminated, truncated,
                        finite_horizon_end=finite_horizon_end)
        self.replay_insert_steps[slot] = insertion_step
        self.environment_steps += 1

    def update(self, *, environment_steps: int | None = None,
               total_steps: int | None = None) -> dict[str, float] | None:
        current_steps = self.environment_steps if environment_steps is None else int(environment_steps)
        if current_steps < 0:
            raise ValueError("environment_steps cannot be negative")
        if total_steps is not None and int(total_steps) < 1:
            raise ValueError("total_steps must be positive when provided")
        if self.environment_steps < self.config.warmup_steps or self.replay.size < self.config.batch_size:
            return None
        if self.environment_steps % self.config.update_every != 0:
            return None
        batch = self.replay.sample(self.config.batch_size, self.device)
        actions = batch.actions.long().reshape(-1, 1)
        q = self.online(batch.observations).gather(1, actions).squeeze(1)
        with torch.no_grad():
            target = double_dqn_target(
                batch.rewards, batch.bootstrap,
                self.online(batch.next_observations), self.target(batch.next_observations),
                self.config.gamma,
            )
        loss = F.smooth_l1_loss(q, target, beta=self.config.huber_delta)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(self.online.parameters(), self.config.gradient_norm_cap)
        self.optimizer.step()
        self.gradient_steps += 1
        target_sync = current_steps > 0 and current_steps % self.config.target_sync_steps == 0
        if target_sync:
            self.target.load_state_dict(self.online.state_dict())
        metrics = {"q_loss": float(loss.item()), "q_mean": float(q.detach().mean().item()),
                   "target_mean": float(target.mean().item()), "target_q": float(target.mean().item()),
                   "td_error_abs": float((q.detach() - target).abs().mean().item()),
                   "bootstrap_mask": float(batch.bootstrap.mean().item()), "replay_size": float(self.replay.size),
                   "target_sync": float(target_sync), "grad_norm": float(grad_norm.item())}
        if total_steps is not None:
            epsilon = float(self.epsilon(current_steps, int(total_steps)))
            metrics["epsilon"] = epsilon
            # Epsilon-greedy action probabilities form a categorical one-hot
            # vector. Report sqrt(trace(covariance)), invariant to action IDs.
            p_greedy = 1.0 - epsilon + epsilon / self.action_count
            p_other = epsilon / self.action_count
            total_variance = 1.0 - (p_greedy**2 + (self.action_count - 1) * p_other**2)
            metrics["action_sd"] = float(np.sqrt(max(total_variance, 0.0)))
        if self.replay.size:
            active_stamps = self.replay_insert_steps[:self.replay.size]
            if np.all(active_stamps >= 0):
                replay_ages = np.maximum(current_steps - active_stamps, 0)
                metrics["replay_age"] = float(replay_ages.mean())
        if not all(np.isfinite(value) for value in metrics.values()):
            raise FloatingPointError("Double DQN update produced a nonfinite training diagnostic")
        return metrics

    def state_dict(self) -> dict[str, Any]:
        return {"algorithm": "DoubleDQN", "config": asdict(self.config),
                "observation_dim": self.observation_dim, "action_count": self.action_count,
                "online": self.online.state_dict(), "target": self.target.state_dict(),
                "optimizer": self.optimizer.state_dict(), "generator": self.generator.get_state(),
                "replay": self.replay.state_dict(), "environment_steps": self.environment_steps,
                "gradient_steps": self.gradient_steps,
                "replay_insert_steps": self.replay_insert_steps.copy()}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if state.get("algorithm") != "DoubleDQN" or int(state["observation_dim"]) != self.observation_dim or int(state["action_count"]) != self.action_count:
            raise ValueError("checkpoint does not match Double DQN")
        if state["config"] != asdict(self.config):
            raise ValueError("Double DQN checkpoint configuration mismatch")
        self.online.load_state_dict(state["online"])
        self.target.load_state_dict(state["target"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.generator.set_state(state["generator"])
        self.replay.load_state_dict(state["replay"])
        self.environment_steps = int(state["environment_steps"])
        self.gradient_steps = int(state["gradient_steps"])
        if "replay_insert_steps" in state:
            insertion_steps = np.asarray(state["replay_insert_steps"], dtype=np.int64)
            if (insertion_steps.shape != self.replay_insert_steps.shape
                    or np.any(insertion_steps < -1)
                    or np.any(insertion_steps >= self.environment_steps)):
                raise ValueError("invalid Double DQN replay insertion-step state")
            self.replay_insert_steps[...] = insertion_steps
        else:
            self.replay_insert_steps.fill(-1)

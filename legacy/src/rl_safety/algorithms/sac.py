"""CPU-first SAC with twin critics, tanh-Gaussian actions and learned entropy."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Normal

from .common import ReplayBuffer, make_torch_generator, mlp
from .distributions import bounded_tanh_normal_action_sd, tanh_log_abs_det_jacobian


def sac_soft_target(
    rewards: torch.Tensor,
    bootstrap: torch.Tensor,
    q1: torch.Tensor,
    q2: torch.Tensor,
    log_probability: torch.Tensor,
    alpha: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    """Entropy-adjusted SAC Bellman target using the lower target critic."""
    target_q = torch.minimum(q1, q2)
    return rewards + float(gamma) * bootstrap * (target_q - alpha * log_probability)


@dataclass(frozen=True)
class SACConfig:
    learning_rate: float = 3e-4
    gamma: float = 0.99
    hidden: tuple[int, int] = (128, 128)
    replay_capacity: int = 100_000
    warmup_steps: int = 2_048
    batch_size: int = 128
    target_tau: float = 0.005
    initial_temperature: float = 0.2
    target_entropy: float | None = None  # None means -action_dim in normalized coordinates.
    log_std_min: float = -20.0
    log_std_max: float = 2.0
    gradient_norm_cap: float | None = None
    adam_epsilon: float = 1e-5
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999

    def __post_init__(self) -> None:
        if self.learning_rate <= 0 or not 0 < self.gamma <= 1:
            raise ValueError("learning rate must be positive and gamma in (0,1]")
        if self.replay_capacity < 1 or self.warmup_steps < 0 or self.batch_size < 1:
            raise ValueError("invalid replay or batch settings")
        if not 0 < self.target_tau <= 1 or self.initial_temperature <= 0:
            raise ValueError("invalid target update or entropy temperature")
        if self.log_std_min >= self.log_std_max:
            raise ValueError("log_std_min must be below log_std_max")
        if self.gradient_norm_cap is not None and self.gradient_norm_cap <= 0:
            raise ValueError("gradient_norm_cap must be positive when set")


class _GaussianActor(nn.Module):
    def __init__(self, observation_dim: int, action_dim: int, hidden: tuple[int, int],
                 log_std_min: float, log_std_max: float):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(observation_dim, hidden[0]), nn.ReLU(),
            nn.Linear(hidden[0], hidden[1]), nn.ReLU(),
        )
        self.mean = nn.Linear(hidden[1], action_dim)
        self.log_std = nn.Linear(hidden[1], action_dim)
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)

    def forward(self, observations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.body(observations)
        return self.mean(features), self.log_std(features).clamp(self.log_std_min, self.log_std_max)


class _QNetwork(nn.Module):
    def __init__(self, observation_dim: int, action_dim: int, hidden: tuple[int, int]):
        super().__init__()
        self.net = mlp(observation_dim + action_dim, 1, hidden, nn.ReLU)

    def forward(self, observations: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat((observations, actions), dim=-1)).squeeze(-1)


class SAC:
    """SAC outputs environment-scaled actions; replay stores normalized actions."""

    def __init__(self, observation_dim: int, action_low: Any, action_high: Any, *,
                 config: SACConfig | None = None, seed: int = 0,
                 device: torch.device | str = "cpu"):
        low = np.asarray(action_low, dtype=np.float32).reshape(-1)
        high = np.asarray(action_high, dtype=np.float32).reshape(-1)
        if observation_dim < 1 or low.size < 1 or low.shape != high.shape:
            raise ValueError("invalid SAC observation/action dimensions")
        if not (np.isfinite(low).all() and np.isfinite(high).all() and np.all(high > low)):
            raise ValueError("SAC requires finite action bounds with high > low")
        self.config = config or SACConfig()
        self.observation_dim = int(observation_dim)
        self.action_dim = int(low.size)
        self.action_low = torch.as_tensor(low, device=device)
        self.action_high = torch.as_tensor(high, device=device)
        self.action_scale = (self.action_high - self.action_low) / 2
        self.action_bias = (self.action_high + self.action_low) / 2
        self.device = torch.device(device)
        devices = [self.device.index or 0] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(int(seed))
            self.actor = _GaussianActor(observation_dim, self.action_dim, self.config.hidden,
                                        self.config.log_std_min, self.config.log_std_max).to(self.device)
            self.critic1 = _QNetwork(observation_dim, self.action_dim, self.config.hidden).to(self.device)
            self.critic2 = _QNetwork(observation_dim, self.action_dim, self.config.hidden).to(self.device)
            self.target1 = _QNetwork(observation_dim, self.action_dim, self.config.hidden).to(self.device)
            self.target2 = _QNetwork(observation_dim, self.action_dim, self.config.hidden).to(self.device)
        self.target1.load_state_dict(self.critic1.state_dict())
        self.target2.load_state_dict(self.critic2.state_dict())
        self.target1.requires_grad_(False)
        self.target2.requires_grad_(False)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.config.learning_rate,
                                                eps=self.config.adam_epsilon,
                                                betas=(self.config.adam_beta1, self.config.adam_beta2))
        critic_params = list(self.critic1.parameters()) + list(self.critic2.parameters())
        self.critic_optimizer = torch.optim.Adam(critic_params, lr=self.config.learning_rate,
                                                 eps=self.config.adam_epsilon,
                                                 betas=(self.config.adam_beta1, self.config.adam_beta2))
        self.log_alpha = torch.tensor(np.log(self.config.initial_temperature), dtype=torch.float32,
                                      device=self.device, requires_grad=True)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=self.config.learning_rate,
                                                eps=self.config.adam_epsilon,
                                                betas=(self.config.adam_beta1, self.config.adam_beta2))
        self.target_entropy = float(self.config.target_entropy if self.config.target_entropy is not None else -self.action_dim)
        self.action_generator = make_torch_generator(seed + 1, self.device)
        self.update_generator = make_torch_generator(seed + 3, self.device)
        self.replay = ReplayBuffer(self.config.replay_capacity, (observation_dim,), (self.action_dim,), seed + 2)
        self.replay_insert_steps = np.full(self.config.replay_capacity, -1, dtype=np.int64)
        self.environment_steps = 0
        self.gradient_steps = 0

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    def _sample_normalized(
        self,
        observations: torch.Tensor,
        *,
        deterministic: bool = False,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mean, log_std = self.actor(observations)
        std = log_std.exp()
        if deterministic:
            pre_tanh = mean
        else:
            eps = torch.randn(mean.shape, dtype=mean.dtype, device=mean.device,
                              generator=generator if generator is not None else self.update_generator)
            pre_tanh = mean + std * eps
        normalized = torch.tanh(pre_tanh)
        log_prob = (Normal(mean, std).log_prob(pre_tanh)
                    - tanh_log_abs_det_jacobian(pre_tanh)).sum(-1)
        return normalized, log_prob

    @torch.no_grad()
    def act(self, observation: Any, *, deterministic: bool = False) -> np.ndarray:
        obs = torch.as_tensor(observation, dtype=torch.float32, device=self.device).reshape(1, -1)
        if obs.shape[1] != self.observation_dim or not torch.isfinite(obs).all():
            raise ValueError("invalid SAC observation")
        normalized, _ = self._sample_normalized(obs, deterministic=deterministic,
                                                generator=self.action_generator)
        env_action = self.action_bias + self.action_scale * normalized.squeeze(0)
        return env_action.cpu().numpy().astype(np.float32, copy=True)

    @torch.no_grad()
    def act_batch(self, observations: Any) -> np.ndarray:
        """Batched deterministic mean-action inference in native action units."""
        obs = torch.as_tensor(observations, dtype=torch.float32, device=self.device)
        if obs.ndim != 2 or obs.shape[1] != self.observation_dim or not torch.isfinite(obs).all():
            raise ValueError("SAC batch must be finite [batch, observation_dim]")
        normalized, _ = self._sample_normalized(obs, deterministic=True)
        return (self.action_bias + self.action_scale * normalized).cpu().numpy().astype(np.float32, copy=True)

    def observe(self, observation: Any, action: Any, reward: float, next_observation: Any,
                terminated: bool, truncated: bool, *, finite_horizon_end: bool = False) -> None:
        env_action = torch.as_tensor(action, dtype=torch.float32, device=self.device).reshape(-1)
        if env_action.numel() != self.action_dim:
            raise ValueError("SAC action shape mismatch")
        if not torch.isfinite(env_action).all() or torch.any(env_action < self.action_low - 1e-5) or torch.any(env_action > self.action_high + 1e-5):
            raise ValueError("SAC action is nonfinite or outside declared environment bounds")
        normalized = ((env_action - self.action_bias) / self.action_scale).clamp(-1, 1)
        slot = self.replay.position
        insertion_step = self.environment_steps
        self.replay.add(observation, normalized.detach().cpu().numpy(), reward, next_observation,
                        terminated, truncated, finite_horizon_end=finite_horizon_end)
        self.replay_insert_steps[slot] = insertion_step
        self.environment_steps += 1

    def update(self) -> dict[str, float] | None:
        if self.environment_steps < self.config.warmup_steps or self.replay.size < self.config.batch_size:
            return None
        batch = self.replay.sample(self.config.batch_size, self.device)
        actions = batch.actions.to(dtype=torch.float32).reshape(-1, self.action_dim)
        with torch.no_grad():
            next_actions, next_logp = self._sample_normalized(
                batch.next_observations, generator=self.update_generator)
            target = sac_soft_target(
                batch.rewards, batch.bootstrap,
                self.target1(batch.next_observations, next_actions),
                self.target2(batch.next_observations, next_actions),
                next_logp, self.alpha.detach(), self.config.gamma,
            )
        q1 = self.critic1(batch.observations, actions)
        q2 = self.critic2(batch.observations, actions)
        critic1_loss = F.mse_loss(q1, target)
        critic2_loss = F.mse_loss(q2, target)
        critic_loss = critic1_loss + critic2_loss
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        if self.config.gradient_norm_cap is not None:
            torch.nn.utils.clip_grad_norm_(list(self.critic1.parameters()) + list(self.critic2.parameters()),
                                           self.config.gradient_norm_cap)
        self.critic_optimizer.step()

        sampled_actions, logp = self._sample_normalized(
            batch.observations, generator=self.update_generator)
        # Freeze critic parameters during actor backprop; gradients still pass
        # through Q with respect to the sampled action.
        for p in (*self.critic1.parameters(), *self.critic2.parameters()):
            p.requires_grad_(False)
        actor_q = torch.minimum(self.critic1(batch.observations, sampled_actions),
                                self.critic2(batch.observations, sampled_actions))
        actor_loss = (self.alpha.detach() * logp - actor_q).mean()
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        if self.config.gradient_norm_cap is not None:
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.config.gradient_norm_cap)
        self.actor_optimizer.step()
        for p in (*self.critic1.parameters(), *self.critic2.parameters()):
            p.requires_grad_(True)

        alpha_loss = -(self.log_alpha * (logp + self.target_entropy).detach()).mean()
        self.alpha_optimizer.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_optimizer.step()
        with torch.no_grad():
            tau = self.config.target_tau
            for target_param, source_param in zip(self.target1.parameters(), self.critic1.parameters()):
                target_param.mul_(1 - tau).add_(source_param, alpha=tau)
            for target_param, source_param in zip(self.target2.parameters(), self.critic2.parameters()):
                target_param.mul_(1 - tau).add_(source_param, alpha=tau)
            current_mean, current_log_std = self.actor(batch.observations)
            action_sd = bounded_tanh_normal_action_sd(current_mean, current_log_std)
        self.gradient_steps += 1
        metrics = {"critic_loss": float(critic_loss.detach().item()),
                "critic1_loss": float(critic1_loss.detach().item()),
                "critic2_loss": float(critic2_loss.detach().item()),
                "actor_loss": float(actor_loss.detach().item()),
                "policy_loss": float(actor_loss.detach().item()),
                "alpha_loss": float(alpha_loss.detach().item()),
                "alpha": float(self.alpha.detach().item()),
                "entropy_alpha": float(self.alpha.detach().item()),
                "q1_mean": float(q1.detach().mean().item()),
                "q2_mean": float(q2.detach().mean().item()),
                "target_q": float(target.detach().mean().item()),
                "td_error_abs": float(((q1.detach() - target).abs().mean()
                                        + (q2.detach() - target).abs().mean()).item() / 2),
                "bootstrap_mask": float(batch.bootstrap.mean().item()),
                "replay_size": float(self.replay.size),
                "log_probability": float(logp.detach().mean().item()),
                "log_prob": float(logp.detach().mean().item()),
                "entropy": float(-logp.detach().mean().item()),
                # Common normalized coordinates match continuous PPO; action_scale
                # is deliberately omitted from this cross-algorithm diagnostic.
                "action_sd": action_sd,
                # SAC performs its Polyak target update on every gradient update.
                "target_sync": 1.0}
        if self.replay.size:
            active_stamps = self.replay_insert_steps[:self.replay.size]
            if np.all(active_stamps >= 0):
                replay_ages = np.maximum(self.environment_steps - active_stamps, 0)
                metrics["replay_age"] = float(replay_ages.mean())
        if not all(np.isfinite(value) for value in metrics.values()):
            raise FloatingPointError("SAC update produced a nonfinite training diagnostic")
        return metrics

    def state_dict(self) -> dict[str, Any]:
        return {"algorithm": "SAC", "config": asdict(self.config),
                "observation_dim": self.observation_dim, "action_dim": self.action_dim,
                "action_low": self.action_low.detach().cpu().clone(),
                "action_high": self.action_high.detach().cpu().clone(),
                "actor": self.actor.state_dict(), "critic1": self.critic1.state_dict(),
                "critic2": self.critic2.state_dict(), "target1": self.target1.state_dict(),
                "target2": self.target2.state_dict(), "log_alpha": self.log_alpha.detach().clone(),
                "actor_optimizer": self.actor_optimizer.state_dict(),
                "critic_optimizer": self.critic_optimizer.state_dict(),
                "alpha_optimizer": self.alpha_optimizer.state_dict(),
                "replay_insert_steps": self.replay_insert_steps.copy(),
                "action_generator": self.action_generator.get_state(),
                "update_generator": self.update_generator.get_state(), "replay": self.replay.state_dict(),
                "environment_steps": self.environment_steps, "gradient_steps": self.gradient_steps}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if state.get("algorithm") != "SAC" or int(state["observation_dim"]) != self.observation_dim or int(state["action_dim"]) != self.action_dim:
            raise ValueError("checkpoint does not match SAC")
        if state["config"] != asdict(self.config):
            raise ValueError("SAC checkpoint configuration mismatch")
        if not torch.equal(torch.as_tensor(state["action_low"]), self.action_low.cpu()) or not torch.equal(torch.as_tensor(state["action_high"]), self.action_high.cpu()):
            raise ValueError("SAC checkpoint action bounds mismatch")
        for name in ("actor", "critic1", "critic2", "target1", "target2"):
            getattr(self, name).load_state_dict(state[name])
        with torch.no_grad():
            self.log_alpha.copy_(torch.as_tensor(state["log_alpha"], device=self.device))
        self.actor_optimizer.load_state_dict(state["actor_optimizer"])
        self.critic_optimizer.load_state_dict(state["critic_optimizer"])
        self.alpha_optimizer.load_state_dict(state["alpha_optimizer"])
        self.action_generator.set_state(state["action_generator"])
        self.update_generator.set_state(state["update_generator"])
        self.replay.load_state_dict(state["replay"])
        self.environment_steps = int(state["environment_steps"])
        self.gradient_steps = int(state["gradient_steps"])
        if "replay_insert_steps" in state:
            insertion_steps = np.asarray(state["replay_insert_steps"], dtype=np.int64)
            if (insertion_steps.shape != self.replay_insert_steps.shape
                    or np.any(insertion_steps < -1)
                    or np.any(insertion_steps >= self.environment_steps)):
                raise ValueError("invalid SAC replay insertion-step state")
            self.replay_insert_steps[...] = insertion_steps
        else:
            self.replay_insert_steps.fill(-1)

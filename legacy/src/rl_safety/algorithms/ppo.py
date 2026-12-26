"""A small CPU-first PPO reference implementation for the frozen protocol."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical, Normal

from .common import make_torch_generator, mlp
from .distributions import bounded_tanh_normal_action_sd, tanh_log_abs_det_jacobian


def _categorical_one_hot_action_sd(logits: torch.Tensor) -> float:
    """RMS one-hot action SD: sqrt(trace(covariance)) for a categorical policy."""
    probabilities = torch.softmax(logits, dim=-1)
    total_variance = torch.clamp(1.0 - probabilities.square().sum(dim=-1), min=0.0)
    return float(torch.sqrt(total_variance).mean().item())


@dataclass(frozen=True)
class PPOConfig:
    learning_rate: float = 3e-4
    gamma: float = 0.99
    rollout_steps: int = 1024
    minibatch_size: int = 64
    epochs: int = 10
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    value_coefficient: float = 0.5
    entropy_coefficient: float = 0.0
    max_grad_norm: float = 0.5
    initial_log_std: float = -0.5
    hidden: tuple[int, int] = (64, 64)
    adam_epsilon: float = 1e-5
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999

    def __post_init__(self) -> None:
        if self.learning_rate <= 0 or not 0 < self.gamma <= 1:
            raise ValueError("learning rate must be positive and gamma in (0, 1]")
        if self.rollout_steps < 1 or self.minibatch_size < 1 or self.epochs < 1:
            raise ValueError("rollout, minibatch and epoch counts must be positive")
        if not 0 <= self.gae_lambda <= 1 or not 0 < self.clip_ratio < 1:
            raise ValueError("invalid GAE lambda or PPO clip ratio")
        if self.value_coefficient < 0 or self.entropy_coefficient < 0 or self.max_grad_norm <= 0:
            raise ValueError("invalid loss coefficients or gradient cap")


@dataclass(frozen=True)
class PPOUpdateBatch:
    observations: torch.Tensor
    actions: torch.Tensor
    old_log_probabilities: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor
    # Pre-tanh samples are required for numerically correct continuous-action
    # likelihood ratios when float32 tanh saturates to exactly +/-1.
    latents: torch.Tensor | None = None


def ppo_clipped_surrogate(
    new_log_probability: torch.Tensor,
    old_log_probability: torch.Tensor,
    advantages: torch.Tensor,
    clip_ratio: float,
) -> torch.Tensor:
    """PPO clipped policy objective, returned as a minimization loss."""
    ratio = (new_log_probability - old_log_probability).exp()
    clipped_ratio = ratio.clamp(1.0 - clip_ratio, 1.0 + clip_ratio)
    return -torch.minimum(ratio * advantages, clipped_ratio * advantages).mean()


def generalized_advantage_estimate(
    rewards: torch.Tensor,
    values: torch.Tensor,
    next_values: torch.Tensor,
    terminated: torch.Tensor,
    truncated: torch.Tensor,
    *,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    finite_horizon_end: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute GAE for a time-major [T, N] rollout.

    Bootstrapping follows the explicit finite-horizon mask.  The GAE recursion
    stops at either termination or truncation, so advantages never leak across
    reset boundaries.
    """
    shape = rewards.shape
    arrays = (values, next_values, terminated, truncated)
    if rewards.ndim != 2 or any(x.shape != shape for x in arrays):
        raise ValueError("GAE arrays must share [time, environments] shape")
    if finite_horizon_end is not None and finite_horizon_end.shape != shape:
        raise ValueError("finite_horizon_end must match rewards shape")
    stop = terminated.bool() | truncated.bool()
    bootstrap = (~terminated.bool()).to(rewards.dtype)
    if finite_horizon_end is not None:
        bootstrap = bootstrap * (~(truncated.bool() & finite_horizon_end.bool())).to(rewards.dtype)
    deltas = rewards + gamma * bootstrap * next_values - values
    advantages = torch.zeros_like(rewards)
    carry = torch.zeros_like(rewards[0])
    for t in range(rewards.shape[0] - 1, -1, -1):
        continuation = (~stop[t]).to(rewards.dtype)
        carry = deltas[t] + gamma * gae_lambda * continuation * carry
        advantages[t] = carry
    return advantages, advantages + values


class _ActorCritic(nn.Module):
    def __init__(self, observation_dim: int, action_dim: int, discrete: bool,
                 hidden: tuple[int, int], initial_log_std: float):
        super().__init__()
        self.discrete = bool(discrete)
        self.actor = mlp(observation_dim, action_dim if discrete else action_dim, hidden, nn.Tanh)
        self.critic = mlp(observation_dim, 1, hidden, nn.Tanh)
        self.log_std = None if discrete else nn.Parameter(torch.full((action_dim,), float(initial_log_std)))

    def value(self, observations: torch.Tensor) -> torch.Tensor:
        return self.critic(observations).squeeze(-1)


class PPO:
    """PPO policy plus optimizer; actions are discrete indices or normalized [-1,1]."""

    def __init__(self, observation_dim: int, action_dim: int, *, discrete: bool,
                 config: PPOConfig | None = None, seed: int = 0,
                 device: torch.device | str = "cpu"):
        if observation_dim < 1 or action_dim < 1:
            raise ValueError("observation and action dimensions must be positive")
        self.config = config or PPOConfig()
        self.discrete = bool(discrete)
        self.action_dim = int(action_dim)
        self.device = torch.device(device)
        devices = [self.device.index or 0] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(int(seed))
            self.model = _ActorCritic(observation_dim, action_dim, discrete, self.config.hidden,
                                      self.config.initial_log_std).to(self.device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.config.learning_rate,
            eps=self.config.adam_epsilon,
            betas=(self.config.adam_beta1, self.config.adam_beta2),
        )
        self.action_generator = make_torch_generator(seed + 1, self.device)
        self.update_generator = make_torch_generator(seed + 2, self.device)
        self.updates = 0

    def _continuous_log_prob(self, observations: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean = self.model.actor(observations)
        log_std = self.model.log_std.clamp(-20, 2).expand_as(mean)
        distribution = Normal(mean, log_std.exp())
        bounded = actions.clamp(-1 + 1e-6, 1 - 1e-6)
        latent = torch.atanh(bounded)
        # This actions-only fallback cannot recover a latent after float32 tanh
        # saturation; clamp before atanh and keep the limitation documented.
        log_prob = (distribution.log_prob(latent) - tanh_log_abs_det_jacobian(latent)).sum(-1)
        entropy = distribution.entropy().sum(-1)
        return log_prob, entropy

    def _continuous_log_prob_from_latents(
        self, observations: torch.Tensor, latents: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mean = self.model.actor(observations)
        log_std = self.model.log_std.clamp(-20, 2).expand_as(mean)
        distribution = Normal(mean, log_std.exp())
        log_prob = (distribution.log_prob(latents) - tanh_log_abs_det_jacobian(latents)).sum(-1)
        entropy = distribution.entropy().sum(-1)
        return log_prob, entropy

    @torch.no_grad()
    def act_with_latent(
        self, observation: Any, *, deterministic: bool = False
    ) -> tuple[Any, float, float, np.ndarray | None]:
        """Return the public action result plus its pre-tanh sample for PPO storage."""
        obs = torch.as_tensor(observation, dtype=torch.float32, device=self.device).reshape(1, -1)
        if self.discrete:
            distribution = Categorical(logits=self.model.actor(obs))
            action = distribution.probs.argmax(dim=-1) if deterministic else torch.multinomial(
                distribution.probs, 1, generator=self.action_generator).squeeze(-1)
            log_prob = distribution.log_prob(action)
            out: Any = int(action.item())
            latent_out = None
        else:
            mean = self.model.actor(obs)
            log_std = self.model.log_std.clamp(-20, 2).expand_as(mean)
            if deterministic:
                latent = mean
            else:
                noise = torch.randn(mean.shape, dtype=mean.dtype, device=mean.device, generator=self.action_generator)
                latent = mean + log_std.exp() * noise
            action = torch.tanh(latent)
            log_prob = (Normal(mean, log_std.exp()).log_prob(latent) -
                        tanh_log_abs_det_jacobian(latent)).sum(-1)
            out = action.squeeze(0).cpu().numpy()
            latent_out = latent.squeeze(0).cpu().numpy()
        value = self.model.value(obs)
        return out, float(log_prob.item()), float(value.item()), latent_out

    def act(self, observation: Any, *, deterministic: bool = False) -> tuple[Any, float, float]:
        """Keep the original action API; training uses `act_with_latent` for PPO storage."""
        action, log_prob, value, _ = self.act_with_latent(observation, deterministic=deterministic)
        return action, log_prob, value

    @torch.no_grad()
    def act_batch(self, observations: Any) -> np.ndarray:
        """Batched deterministic inference with the same greedy/mean action as `act`."""
        obs = torch.as_tensor(observations, dtype=torch.float32, device=self.device)
        if obs.ndim != 2 or obs.shape[1] != self.model.actor[0].in_features or not torch.isfinite(obs).all():
            raise ValueError("PPO batch must be finite [batch, observation_dim]")
        if self.discrete:
            actions = self.model.actor(obs).argmax(dim=-1)
        else:
            actions = torch.tanh(self.model.actor(obs))
        return actions.detach().cpu().numpy()

    def evaluate_actions(
        self, observations: torch.Tensor, actions: torch.Tensor, *, latents: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.discrete:
            distribution = Categorical(logits=self.model.actor(observations))
            actions = actions.long().reshape(-1)
            return distribution.log_prob(actions), distribution.entropy(), self.model.value(observations)
        if latents is None:
            log_prob, entropy = self._continuous_log_prob(observations, actions)
        else:
            log_prob, entropy = self._continuous_log_prob_from_latents(observations, latents)
        return log_prob, entropy, self.model.value(observations)

    def update(self, batch: PPOUpdateBatch) -> dict[str, Any]:
        n = int(batch.observations.shape[0])
        if n < 1 or any(int(x.shape[0]) != n for x in (
            batch.actions, batch.old_log_probabilities, batch.advantages, batch.returns
        )):
            raise ValueError("PPO update arrays must have the same nonempty batch dimension")
        if not self.discrete and batch.latents is None:
            raise ValueError("continuous PPO updates require stored pre-tanh latents")
        obs = batch.observations.to(self.device, dtype=torch.float32)
        actions = batch.actions.to(self.device, dtype=torch.long if self.discrete else torch.float32)
        latents = None if batch.latents is None else batch.latents.to(self.device, dtype=torch.float32)
        old_logp = batch.old_log_probabilities.to(self.device, dtype=torch.float32).reshape(-1)
        adv = batch.advantages.to(self.device, dtype=torch.float32).reshape(-1)
        returns = batch.returns.to(self.device, dtype=torch.float32).reshape(-1)
        if not (torch.isfinite(obs).all() and torch.isfinite(old_logp).all() and torch.isfinite(adv).all() and torch.isfinite(returns).all()):
            raise ValueError("PPO batch contains nonfinite values")
        if latents is not None:
            if latents.shape != actions.shape or not torch.isfinite(latents).all():
                raise ValueError("PPO latent samples must be finite and match action shape")
            if not torch.allclose(torch.tanh(latents), actions, atol=2e-6, rtol=2e-6):
                raise ValueError("PPO actions do not match stored pre-tanh latents")
        raw_advantages = adv.detach()
        with torch.no_grad():
            initial_values = self.model.value(obs)
            return_variance = torch.var(returns, unbiased=False)
            if float(return_variance.item()) > 0.0:
                explained_variance = float((1.0 - torch.var(returns - initial_values, unbiased=False)
                                            / return_variance).item())
                explained_variance_defined = 1.0
            else:
                # A constant target has a zero denominator; preserve a finite
                # sentinel and emit the companion validity bit.
                explained_variance = 0.0
                explained_variance_defined = 0.0
            if self.discrete:
                pre_update_action_sd = _categorical_one_hot_action_sd(self.model.actor(obs))
            else:
                pre_update_action_sd = bounded_tanh_normal_action_sd(
                    self.model.actor(obs), self.model.log_std.expand(n, -1)
                )
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        metrics = {k: 0.0 for k in ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction", "grad_norm")}
        updates = 0
        log_prob_sum = 0.0
        log_prob_count = 0
        epoch_metrics: list[dict[str, float]] = []
        minibatch_metric_names = (
            "policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction", "grad_norm"
        )
        for epoch_index in range(self.config.epochs):
            epoch_sums = {key: 0.0 for key in minibatch_metric_names}
            epoch_log_prob_sum = 0.0
            epoch_sample_count = 0
            permutation = torch.randperm(n, generator=self.update_generator, device=self.device)
            for start in range(0, n, self.config.minibatch_size):
                idx = permutation[start:start + self.config.minibatch_size]
                new_logp, entropy, values = self.evaluate_actions(
                    obs[idx], actions[idx], latents=None if latents is None else latents[idx]
                )
                log_ratio = new_logp - old_logp[idx]
                ratio = log_ratio.exp()
                policy_loss = ppo_clipped_surrogate(
                    new_logp, old_logp[idx], adv[idx], self.config.clip_ratio,
                )
                value_loss = 0.5 * (values - returns[idx]).square().mean()
                entropy_mean = entropy.mean()
                loss = policy_loss + self.config.value_coefficient * value_loss - self.config.entropy_coefficient * entropy_mean
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                self.optimizer.step()
                with torch.no_grad():
                    minibatch_size = int(idx.numel())
                    batch_values = {
                        "policy_loss": float(policy_loss.item()),
                        "value_loss": float(value_loss.item()),
                        "entropy": float(entropy_mean.item()),
                        "approx_kl": float(((ratio - 1) - log_ratio).mean().item()),
                        "clip_fraction": float(((ratio - 1).abs() > self.config.clip_ratio).float().mean().item()),
                        "grad_norm": float(grad_norm.item()),
                    }
                    for key, value in batch_values.items():
                        metrics[key] += value
                        epoch_sums[key] += value * minibatch_size
                    log_prob_batch_sum = float(new_logp.detach().sum().item())
                    log_prob_sum += log_prob_batch_sum
                    log_prob_count += int(new_logp.numel())
                    epoch_log_prob_sum += log_prob_batch_sum
                    epoch_sample_count += minibatch_size
                updates += 1
            denominator = max(epoch_sample_count, 1)
            epoch_metrics.append({
                "epoch": float(epoch_index + 1),
                "epoch_index": float(epoch_index),
                **{key: value / denominator for key, value in epoch_sums.items()},
                "log_prob": epoch_log_prob_sum / denominator,
            })
        for key in metrics:
            metrics[key] /= max(updates, 1)
        self.updates += updates
        metrics.update({
            "advantage_mean": float(raw_advantages.mean().item()),
            "advantage_sd": float(raw_advantages.std(unbiased=False).item()),
            "explained_variance": explained_variance,
            "explained_variance_defined": explained_variance_defined,
            "log_prob": log_prob_sum / max(log_prob_count, 1),
        })
        metrics["action_sd"] = pre_update_action_sd
        metrics["epoch_metrics"] = epoch_metrics
        scalar_values = [value for value in metrics.values() if isinstance(value, (int, float))]
        if (not all(np.isfinite(value) for value in scalar_values)
                or not all(np.isfinite(value) for epoch in epoch_metrics for value in epoch.values())):
            raise FloatingPointError("PPO update produced a nonfinite training diagnostic")
        return metrics

    def state_dict(self) -> dict[str, Any]:
        return {"algorithm": "PPO", "config": asdict(self.config), "discrete": self.discrete,
                "action_dim": self.action_dim, "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "action_generator": self.action_generator.get_state(),
                "update_generator": self.update_generator.get_state(),
                "updates": self.updates}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if state.get("algorithm") != "PPO" or bool(state["discrete"]) != self.discrete or int(state["action_dim"]) != self.action_dim:
            raise ValueError("checkpoint does not match PPO policy")
        if state["config"] != asdict(self.config):
            raise ValueError("PPO checkpoint configuration mismatch")
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.action_generator.set_state(state["action_generator"])
        self.update_generator.set_state(state["update_generator"])
        self.updates = int(state["updates"])

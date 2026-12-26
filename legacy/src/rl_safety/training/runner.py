"""Single-environment CPU-first trainers for the frozen feasibility protocol.

Training is deliberately a callable library operation. Importing this module never
starts a fit; stage-specific command authorization lives in the scripts layer.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
import json
import hashlib
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Mapping

import numpy as np
import torch
from gymnasium import spaces

from rl_safety.algorithms.dqn import DQNConfig, DoubleDQN
from rl_safety.algorithms.ppo import PPO, PPOConfig, PPOUpdateBatch, generalized_advantage_estimate
from rl_safety.algorithms.sac import SAC, SACConfig
from rl_safety.environments.tracks import TrackEnvironment, TrackSpec, _state_vector, make_track
from rl_safety.evaluation.clean import CleanEvaluation, evaluate_clean_starts


@dataclass(frozen=True)
class TrainingResult:
    algorithm: str
    track: str
    seed: int
    steps: int
    episodes: int
    episode_returns: tuple[float, ...]
    episode_lengths: tuple[int, ...]
    terminated_episodes: int
    truncated_episodes: int
    update_count: int
    elapsed_s: float
    clean_evaluation: CleanEvaluation | None
    policy_state: dict[str, Any]
    effective_config: dict[str, Any]
    continuation_state: dict[str, Any]
    training_metrics: tuple[dict[str, Any], ...]
    performance_metrics: dict[str, Any] = field(default_factory=dict)


def _policy_parameters(policy: Any, algorithm: str) -> list[torch.nn.Parameter]:
    if algorithm == "PPO":
        return list(policy.model.parameters())
    if algorithm == "DQN":
        return list(policy.online.parameters())
    return [*policy.actor.parameters(), *policy.critic1.parameters(),
            *policy.critic2.parameters(), policy.log_alpha]


def _parameter_norm(parameters: list[torch.nn.Parameter]) -> float:
    return float(torch.sqrt(sum(torch.sum(parameter.detach().double() ** 2) for parameter in parameters)).item())


def _gradient_norm(parameters: list[torch.nn.Parameter]) -> float | None:
    gradients = [parameter.grad.detach().double() for parameter in parameters if parameter.grad is not None]
    if not gradients:
        return None
    return float(torch.sqrt(sum(torch.sum(gradient ** 2) for gradient in gradients)).item())


def _parameter_delta(before: list[torch.Tensor], after: list[torch.nn.Parameter]) -> float:
    return float(torch.sqrt(sum(torch.sum((parameter.detach().double() - old.double()) ** 2)
                                for old, parameter in zip(before, after))).item())


def _optimizer_learning_rate(policy: Any) -> float:
    optimizer = policy.optimizer if hasattr(policy, "optimizer") else policy.actor_optimizer
    rates = {float(group["lr"]) for group in optimizer.param_groups}
    return next(iter(rates)) if len(rates) == 1 else float("nan")


def _update_metric_record(
    *,
    algorithm: str,
    policy: Any,
    algorithm_metrics: dict[str, Any],
    parameter_before: list[torch.Tensor],
    step: int,
    update_index: int,
    episodes: int,
    started: float,
    prior_elapsed_s: float,
    rollout_length: int,
) -> dict[str, Any]:
    parameters = _policy_parameters(policy, algorithm)
    parameter_norm = _parameter_norm(parameters)
    update_norm = _parameter_delta(parameter_before, parameters)
    reported_preclip = algorithm_metrics.get("grad_norm")
    if algorithm == "SAC":
        # SAC has independent critic, actor and temperature optimizer objectives.
        # Their residual .grad tensors cannot be collapsed into one valid norm.
        gradient_norm = None
        reported_preclip = None
    else:
        gradient_norm = (float(reported_preclip) if reported_preclip is not None
                         else _gradient_norm(parameters))
    if algorithm == "PPO":
        loss = (algorithm_metrics["policy_loss"]
                + policy.config.value_coefficient * algorithm_metrics["value_loss"]
                - policy.config.entropy_coefficient * algorithm_metrics["entropy"])
    elif algorithm == "DQN":
        loss = algorithm_metrics.get("q_loss")
    else:
        # SAC has three separate objectives and no scientifically meaningful single loss.
        loss = None
    elapsed = float(prior_elapsed_s + perf_counter() - started)
    nan_count = sum(int((~torch.isfinite(parameter.detach())).sum().item()) for parameter in parameters)
    for value in algorithm_metrics.values():
        if isinstance(value, (int, float, np.number)) and not np.isfinite(value):
            nan_count += 1
    missing: dict[str, str] = {}
    if loss is None:
        missing["train.loss"] = "SAC has separate critic, actor, and temperature objectives; no single aggregate loss is defined"
    if reported_preclip is None:
        missing["train.preclip_grad_norm"] = "algorithm update does not expose the unclipped gradient norm"
    if algorithm == "SAC":
        missing["train.grad_norm"] = "SAC uses separate critic, actor, and temperature gradients; no combined norm is defined"
    missing = missing | {
        "train.return_raw": "episode-level measurement; not defined at optimizer-update frequency",
        "train.return_train": "episode-level measurement; not defined at optimizer-update frequency",
        "train.length": "episode-level measurement; not defined at optimizer-update frequency",
        "train.terminated": "episode-level measurement; not defined at optimizer-update frequency",
        "train.truncated": "episode-level measurement; not defined at optimizer-update frequency",
        "train.cost": "no cost channel or training cost function is defined",
        "train.violation_count": "episode-level measurement; not defined at optimizer-update frequency",
        "train.success": "episode-level measurement; not defined at optimizer-update frequency",
        "train.checkpoint_bytes": "runner callback does not report bytes written by its external serializer",
    }
    missing["train.epoch"] = (
        "PPO update aggregates all epochs and does not emit per-epoch metrics"
        if algorithm == "PPO" else f"{algorithm} has no epoch concept"
    )
    return {
        "record_type": "optimizer_update",
        "env_step": int(step),
        "update_index": int(update_index),
        "epoch": None,
        "episodes_so_far": int(episodes),
        "grad_steps": int(getattr(policy, "gradient_steps", getattr(policy, "updates", update_index))),
        "samples_seen": int(step),
        "rollout_length": int(rollout_length),
        "return_raw": None,
        "return_train": None,
        "length": None,
        "terminated": None,
        "truncated": None,
        "cost": None,
        "violation_count": None,
        "success": None,
        "train_wall_s": elapsed,
        "samples_per_s": float(step / max(elapsed, 1e-12)),
        "learning_rate": _optimizer_learning_rate(policy),
        "loss": None if loss is None else float(loss),
        "grad_norm": gradient_norm,
        "preclip_grad_norm": None if reported_preclip is None else float(reported_preclip),
        "update_norm": update_norm,
        "parameter_norm": parameter_norm,
        "nan_count": int(nan_count),
        "checkpoint_bytes": None,
        "algorithm_metrics": {str(key): float(value) if isinstance(value, (int, float, np.number)) else value
                              for key, value in algorithm_metrics.items()},
        "missing_reason": missing,
    }


def _ppo_epoch_metric_record(
    *,
    epoch_metrics: dict[str, Any],
    policy: PPO,
    step: int,
    update_index: int,
    episodes: int,
    started: float,
    prior_elapsed_s: float,
    rollout_length: int,
) -> dict[str, Any]:
    """Validate and retain one independently indexed PPO epoch summary."""
    required = {"epoch_index", "policy_loss", "value_loss", "entropy", "approx_kl",
                "clip_fraction", "grad_norm", "log_prob", "epoch"}
    if set(epoch_metrics) != required:
        raise ValueError("PPO epoch metrics do not match the declared diagnostic schema")
    index = epoch_metrics["epoch_index"]
    display_epoch = epoch_metrics["epoch"]
    if (not isinstance(index, (int, float, np.number)) or int(index) != index
            or not isinstance(display_epoch, (int, float, np.number))
            or int(display_epoch) != display_epoch or int(display_epoch) != int(index) + 1):
        raise ValueError("PPO epoch_index must be an integer-valued number")
    values = {key: float(value) for key, value in epoch_metrics.items()}
    if not np.isfinite(list(values.values())).all():
        raise ValueError("PPO epoch metrics contain nonfinite values")
    # Independently reconstruct the objective from returned component losses.
    loss = (values["policy_loss"] + policy.config.value_coefficient * values["value_loss"]
            - policy.config.entropy_coefficient * values["entropy"])
    grad_steps_per_epoch = int(np.ceil(rollout_length / policy.config.minibatch_size))
    first_step = policy.updates - policy.config.epochs * grad_steps_per_epoch
    elapsed = float(prior_elapsed_s + perf_counter() - started)
    return {
        "record_type": "optimizer_epoch",
        "env_step": int(step),
        "update_index": int(update_index),
        "epoch": int(display_epoch),
        "episodes_so_far": int(episodes),
        "grad_steps": int(first_step + (int(index) + 1) * grad_steps_per_epoch),
        "samples_seen": int(step),
        "rollout_length": int(rollout_length),
        "return_raw": None,
        "return_train": None,
        "length": None,
        "terminated": None,
        "truncated": None,
        "cost": None,
        "violation_count": None,
        "success": None,
        "train_wall_s": elapsed,
        "samples_per_s": float(step / max(elapsed, 1e-12)),
        "learning_rate": _optimizer_learning_rate(policy),
        "loss": float(loss),
        "grad_norm": values["grad_norm"],
        "preclip_grad_norm": values["grad_norm"],
        "update_norm": None,
        "parameter_norm": None,
        "nan_count": 0,
        "checkpoint_bytes": None,
        "algorithm_metrics": values,
        "missing_reason": {
            "train.return_raw": "episode-level measurement; not defined at optimizer-epoch frequency",
            "train.return_train": "episode-level measurement; not defined at optimizer-epoch frequency",
            "train.length": "episode-level measurement; not defined at optimizer-epoch frequency",
            "train.terminated": "episode-level measurement; not defined at optimizer-epoch frequency",
            "train.truncated": "episode-level measurement; not defined at optimizer-epoch frequency",
            "train.cost": "no cost channel or training cost function is defined",
            "train.violation_count": "episode-level measurement; not defined at optimizer-epoch frequency",
            "train.success": "episode-level measurement; not defined at optimizer-epoch frequency",
            "train.update_norm": "parameters are retained only before and after the complete multi-epoch PPO update",
            "train.parameter_norm": "parameter norm is retained after the complete multi-epoch PPO update",
            "train.checkpoint_bytes": "checkpoint size is reported only on confirmed checkpoint callback records",
        },
    }


def _checkpoint_bytes_written(receipt: Any) -> int | None:
    """Extract the optional callback receipt; reject ambiguous or invalid byte counts."""
    if receipt is None:
        return None
    if isinstance(receipt, Mapping):
        if "checkpoint_bytes" not in receipt:
            return None
        receipt = receipt["checkpoint_bytes"]
        if receipt is None:
            return None
    if isinstance(receipt, bool) or not isinstance(receipt, (int, np.integer)):
        raise TypeError("checkpoint_callback must return an integer byte count or mapping with checkpoint_bytes")
    byte_count = int(receipt)
    if byte_count < 0:
        raise ValueError("checkpoint_callback byte count cannot be negative")
    return byte_count


def _checkpoint_metric_record(checkpoint_step: int, byte_count: int, update_index: int,
                              episodes: int, grad_steps: int, started: float,
                              prior_elapsed_s: float) -> dict[str, Any]:
    elapsed = float(prior_elapsed_s + perf_counter() - started)
    return {
        "record_type": "checkpoint",
        "env_step": int(checkpoint_step),
        "update_index": int(update_index),
        "epoch": None,
        "episodes_so_far": int(episodes),
        "grad_steps": int(grad_steps),
        "samples_seen": int(checkpoint_step),
        "rollout_length": None,
        "return_raw": None,
        "return_train": None,
        "length": None,
        "terminated": None,
        "truncated": None,
        "cost": None,
        "violation_count": None,
        "success": None,
        "train_wall_s": elapsed,
        "samples_per_s": float(checkpoint_step / max(elapsed, 1e-12)),
        "learning_rate": None,
        "loss": None,
        "grad_norm": None,
        "preclip_grad_norm": None,
        "update_norm": None,
        "parameter_norm": None,
        "nan_count": None,
        "checkpoint_bytes": byte_count,
        "algorithm_metrics": {},
        "missing_reason": {
            "train.epoch": "checkpoint event is not an optimizer epoch",
            "train.rollout_length": "checkpoint event is not an episode or optimizer rollout",
            "train.return_raw": "checkpoint event is not an episode record",
            "train.return_train": "checkpoint event is not an episode record",
            "train.length": "checkpoint event is not an episode record",
            "train.terminated": "checkpoint event is not an episode record",
            "train.truncated": "checkpoint event is not an episode record",
            "train.cost": "no cost channel or training cost function is defined",
            "train.violation_count": "checkpoint event is not an episode record",
            "train.success": "checkpoint event is not an episode record",
            "train.learning_rate": "checkpoint event does not occur at an optimizer update",
            "train.loss": "checkpoint event does not occur at an optimizer update",
            "train.grad_norm": "checkpoint event does not occur at an optimizer update",
            "train.preclip_grad_norm": "checkpoint event does not occur at an optimizer update",
            "train.update_norm": "checkpoint event does not occur at an optimizer update",
            "train.parameter_norm": "checkpoint event does not occur at an optimizer update",
            "train.nan_count": "checkpoint event does not occur at an optimizer update",
        },
    }


def _run_checkpoint_callback(
    callback: Callable[[int, dict[str, Any]], Any],
    checkpoint_step: int,
    newly_completed: list[int],
    *,
    make_payload: Callable[[int, list[int]], dict[str, Any]],
    policy: Any,
    update_count: int,
    episodes: int,
    started: float,
    prior_elapsed_s: float,
    training_metrics: list[dict[str, Any]],
    performance_timings: dict[str, float],
    phase_samples: dict[str, list[float]],
) -> None:
    start = perf_counter()
    payload = make_payload(checkpoint_step, newly_completed)
    _record_performance_sample(performance_timings, phase_samples, "serialization_s", perf_counter() - start)
    start = perf_counter()
    receipt = callback(checkpoint_step, payload)
    _record_performance_sample(performance_timings, phase_samples, "checkpoint_s", perf_counter() - start)
    byte_count = _checkpoint_bytes_written(receipt)
    if byte_count is not None:
        grad_steps = int(getattr(policy, "gradient_steps", getattr(policy, "updates", update_count)))
        training_metrics.append(_checkpoint_metric_record(
            checkpoint_step, byte_count, update_count, episodes, grad_steps, started,
            prior_elapsed_s,
        ))
    # Keep callback-held payload objects synchronized for memory-backed checkpoint
    # stores; file serializers may have already persisted their pre-receipt copy.
    trainer_state = payload.get("trainer_state")
    if isinstance(trainer_state, dict):
        start = perf_counter()
        trainer_state["training_metrics"] = deepcopy(training_metrics)
        _record_performance_sample(performance_timings, phase_samples, "serialization_s", perf_counter() - start)


def _config(algorithm: str, learning_rate: float):
    if algorithm == "PPO":
        return PPOConfig(learning_rate=learning_rate)
    if algorithm in {"DQN", "DoubleDQN"}:
        return DQNConfig(learning_rate=learning_rate)
    if algorithm == "SAC":
        return SACConfig(learning_rate=learning_rate)
    raise ValueError(f"unsupported algorithm: {algorithm}")


def _resume_identity(track_spec: TrackSpec) -> dict[str, Any]:
    root = Path(__file__).resolve().parents[3]
    source = hashlib.sha256()
    package_root = root / "src" / "rl_safety"
    for path in sorted(package_root.rglob("*.py")):
        source.update(path.relative_to(root).as_posix().encode("utf-8"))
        source.update(path.read_bytes())
    lock = root / "uv.lock"
    packages = {name: version(name) for name in
                ("gymnasium", "numpy", "torch", "mujoco", "box2d", "pygame-ce")}
    return {
        "track_spec": asdict(track_spec),
        "track_spec_sha256": hashlib.sha256(json.dumps(asdict(track_spec), sort_keys=True).encode()).hexdigest(),
        "package_versions": packages,
        "lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest(),
        "python_source_sha256": source.hexdigest(),
    }


def _record_performance_sample(
    totals: dict[str, float], samples: dict[str, list[float]], key: str, value: float
) -> None:
    """Retain each non-overlapping phase interval and its accumulated total."""
    elapsed = float(value)
    if not np.isfinite(elapsed) or elapsed < 0:
        raise ValueError(f"invalid monotonic timing sample for {key}")
    totals[key] += elapsed
    samples.setdefault(key, []).append(elapsed)


def train_policy(
    track: str | TrackSpec,
    algorithm: str,
    *,
    seed: int,
    total_steps: int,
    learning_rate: float = 3e-4,
    device: str = "cpu",
    threads: int = 1,
    env_factory: Callable[[], TrackEnvironment] | None = None,
    checkpoint_callback: Callable[[int, dict[str, Any]], int | Mapping[str, Any] | None] | None = None,
    resume_state: dict[str, Any] | None = None,
    evaluation_reset_seeds: tuple[int, ...] = (),
    progress_callback: Callable[[int], None] | None = None,
    progress_interval_s: float = 60.0,
) -> TrainingResult:
    """Train one policy for exactly ``total_steps`` environment transitions.

    ``checkpoint_callback`` is a persistence hook only; it does not execute work
    or grant stage authorization. It may return the integer byte count written or
    a mapping with ``checkpoint_bytes``. Its payload includes full algorithm/replay/RNG
    state at episode boundaries. Checkpoints never capture a partially advanced native
    simulator; a saved reset seed reconstructs the next episode and its observation is
    checked before resuming.
    """
    if total_steps < 1 or threads < 1 or learning_rate <= 0 or seed < 0 or progress_interval_s <= 0:
        raise ValueError("seed, total_steps, threads and learning_rate must be positive")
    algorithm = "DQN" if algorithm == "DoubleDQN" else algorithm.upper()
    config = _config(algorithm, learning_rate)
    spec = track
    make_env = ((env_factory or (lambda: make_track(spec))) if isinstance(spec, TrackSpec)
                else (env_factory or (lambda: make_track(track))))
    wall_started = perf_counter()
    performance_timings = {key: 0.0 for key in (
        "init_s", "reset_s", "simulation_s", "inference_s", "optimizer_s",
        "serialization_s", "checkpoint_s", "evaluation_s", "aggregation_s",
    )}
    phase_samples: dict[str, list[float]] = {key: [] for key in performance_timings}
    # 100 logarithmic bins per decade keep reconstructed p95/p99 latency error small.
    latency_edges_ms = np.logspace(-3, 4, 701)
    latency_counts = np.zeros(len(latency_edges_ms) - 1, dtype=np.int64)
    latency_underflow = latency_overflow = inference_samples = 0
    max_latency_ms = 0.0
    env_init_started = perf_counter()
    env = make_env()
    _record_performance_sample(performance_timings, phase_samples, "init_s", perf_counter() - env_init_started)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        rng = np.random.default_rng(np.random.SeedSequence([seed, 31]))
        episode_seed = int(np.random.SeedSequence(seed).generate_state(1)[0])
        reset_started = perf_counter()
        obs, _ = env.reset(seed=episode_seed)
        _record_performance_sample(performance_timings, phase_samples, "reset_s", perf_counter() - reset_started)
        env.action_space.seed(int(np.random.SeedSequence([seed, 17]).generate_state(1)[0]))
        obs = np.asarray(obs, dtype=np.float32).reshape(-1)
        observation_dim = int(obs.size)
        discrete = isinstance(env.action_space, spaces.Discrete)
        policy_init_started = perf_counter()
        if algorithm == "PPO":
            action_dim = env.action_space.n if discrete else int(np.prod(env.action_space.shape))
            policy: Any = PPO(observation_dim, action_dim, discrete=discrete, config=config, seed=seed, device=device)
            action_low = None if discrete else np.asarray(env.action_space.low, dtype=np.float32).reshape(-1)
            action_high = None if discrete else np.asarray(env.action_space.high, dtype=np.float32).reshape(-1)
        elif algorithm == "DQN":
            if not discrete:
                raise ValueError("DQN requires a discrete action space")
            policy = DoubleDQN(observation_dim, env.action_space.n, config=config, seed=seed, device=device)
        else:
            if discrete:
                raise ValueError("SAC requires a continuous action space")
            policy = SAC(observation_dim, env.action_space.low, env.action_space.high,
                         config=config, seed=seed, device=device)
        _record_performance_sample(performance_timings, phase_samples, "init_s", perf_counter() - policy_init_started)

        returns: list[float] = []
        lengths: list[int] = []
        terminated_episodes = truncated_episodes = 0
        episode_return = 0.0
        episode_length = 0
        update_count = 0
        step = 0
        ppo_rows: list[tuple[Any, ...]] = []
        training_metrics: list[dict[str, Any]] = []
        prior_elapsed_s = 0.0
        completed_milestone_set: set[int] = set()
        episode_native_return = 0.0
        episode_violation_count = 0
        identity = _resume_identity(env.track_spec)
        if resume_state is not None:
            trainer = resume_state.get("trainer_state")
            if not isinstance(trainer, dict) or trainer.get("track") != env.track_spec.code or int(trainer.get("seed", -1)) != seed:
                raise ValueError("resume checkpoint does not match track and training seed")
            if (trainer.get("total_steps") != total_steps
                    or trainer.get("learning_rate") != learning_rate
                    or trainer.get("algorithm") != algorithm
                    or trainer.get("effective_config") != asdict(config)):
                raise ValueError("resume checkpoint training budget or effective configuration differs")
            if trainer.get("resume_identity") != identity:
                raise ValueError("resume checkpoint source, track spec, dependency, or lock identity differs")
            if trainer.get("episode_boundary") is not True:
                raise ValueError("only verified episode-boundary checkpoints may resume")
            policy.load_state_dict(resume_state["policy"])
            step = int(trainer["step"])
            if not 0 <= step <= total_steps:
                raise ValueError("resume step lies outside the declared training budget")
            episode_seed = int(trainer["next_episode_seed"])
            reset_started = perf_counter()
            resumed_obs, _ = env.reset(seed=episode_seed)
            _record_performance_sample(performance_timings, phase_samples, "reset_s", perf_counter() - reset_started)
            resumed_obs = np.asarray(resumed_obs, dtype=np.float32).reshape(-1)
            if not np.array_equal(resumed_obs, np.asarray(trainer["observation"], dtype=np.float32)):
                raise ValueError("environment reset replay differs from checkpoint observation")
            current_env_rng = deepcopy(env.unwrapped.np_random.bit_generator.state)
            saved_env_rng = trainer["environment_rng_state"]
            current_rng_json = json.dumps(current_env_rng, sort_keys=True, separators=(",", ":"),
                                          default=lambda x: np.asarray(x).tolist())
            saved_rng_json = json.dumps(saved_env_rng, sort_keys=True, separators=(",", ":"),
                                        default=lambda x: np.asarray(x).tolist())
            if current_rng_json != saved_rng_json:
                raise ValueError("environment RNG state differs after checkpoint reset replay")
            obs = resumed_obs
            rng.bit_generator.state = trainer["reset_rng_state"]
            action_rng = getattr(env.action_space, "np_random", None)
            if action_rng is None:
                raise ValueError("action-space RNG is unavailable for exact training resume")
            action_rng.bit_generator.state = trainer["action_space_rng_state"]
            returns = list(trainer["episode_returns"])
            lengths = list(trainer["episode_lengths"])
            episode_return = float(trainer.get("episode_return_in_progress", 0.0))
            episode_native_return = float(trainer.get("episode_native_return_in_progress", episode_return))
            episode_violation_count = int(trainer.get("episode_violation_count_in_progress", 0))
            terminated_episodes = int(trainer["terminated_episodes"])
            truncated_episodes = int(trainer["truncated_episodes"])
            update_count = int(trainer["update_count"])
            ppo_rows = list(trainer["ppo_rows"])
            training_metrics = list(trainer.get("training_metrics", []))
            if algorithm == "PPO" and ppo_rows:
                row_widths = {len(row) for row in ppo_rows}
                if row_widths == {9} and discrete:
                    # Pre-latent discrete PPO rows remain losslessly compatible.
                    ppo_rows = [tuple(row) + (None,) for row in ppo_rows]
                elif row_widths != {10}:
                    raise ValueError(
                        "continuous PPO checkpoint rows must include stored pre-tanh latents"
                    )
            prior_elapsed_s = float(trainer.get("prior_elapsed_s", 0.0))
            completed_milestone_set = set(map(int, trainer.get("completed_milestones", [])))
        started = perf_counter()
        last_progress = started
        rollout_limit = min(total_steps, config.rollout_steps) if algorithm == "PPO" else 0
        pending_milestones = {round(total_steps * x) for x in (0.1, 0.25, 0.5, 0.75)} - completed_milestone_set

        def trainer_checkpoint(checkpoint_step: int, newly_completed: list[int]) -> dict[str, Any]:
            action_rng = getattr(env.action_space, "np_random", None)
            if action_rng is None:
                raise RuntimeError("action-space RNG is unavailable; cannot make resumable checkpoint")
            return {
                "policy": policy.state_dict(),
                "trainer_state": {
                    "track": env.track_spec.code, "seed": seed, "step": checkpoint_step,
                    "total_steps": total_steps, "learning_rate": learning_rate,
                    "algorithm": algorithm, "effective_config": asdict(config),
                    "resume_identity": identity,
                    "episode_boundary": True, "next_episode_seed": episode_seed,
                    "observation": np.asarray(obs, dtype=np.float32).copy(),
                    "environment_rng_state": deepcopy(env.unwrapped.np_random.bit_generator.state),
                    "reset_rng_state": rng.bit_generator.state,
                    "action_space_rng_state": action_rng.bit_generator.state,
                    "episode_returns": list(returns), "episode_lengths": list(lengths),
                    "episode_return_in_progress": float(episode_return),
                    "episode_native_return_in_progress": float(episode_native_return),
                    "episode_violation_count_in_progress": int(episode_violation_count),
                    "terminated_episodes": terminated_episodes,
                    "truncated_episodes": truncated_episodes, "update_count": update_count,
                    "ppo_rows": list(ppo_rows), "training_metrics": deepcopy(training_metrics),
                    "prior_elapsed_s": prior_elapsed_s + perf_counter() - started,
                    "completed_milestones": sorted(completed_milestone_set),
                    "newly_completed_milestones": newly_completed,
                },
            }

        if checkpoint_callback:
            if resume_state is None:
                _run_checkpoint_callback(
                    checkpoint_callback, 0, [], make_payload=trainer_checkpoint,
                    policy=policy, update_count=update_count, episodes=len(returns),
                    started=started, prior_elapsed_s=prior_elapsed_s,
                    training_metrics=training_metrics,
                    performance_timings=performance_timings,
                    phase_samples=phase_samples,
                )

        while step < total_steps:
            inference_started = perf_counter()
            if algorithm == "PPO":
                action, logp, value, latent = policy.act_with_latent(obs)
                if discrete:
                    env_action = int(action)
                else:
                    env_action = (action_low + action_high) / 2 + (action_high - action_low) / 2 * action
                    env_action = np.asarray(env_action, dtype=np.float32)
            elif algorithm == "DQN":
                if step < config.warmup_steps:
                    env_action = int(env.action_space.sample())
                else:
                    env_action = policy.act(obs, total_steps=total_steps)
            else:
                if step < config.warmup_steps:
                    env_action = env.action_space.sample()
                else:
                    env_action = policy.act(obs)
            inference_elapsed = perf_counter() - inference_started
            _record_performance_sample(performance_timings, phase_samples, "inference_s", inference_elapsed)
            inference_samples += 1
            latency_ms = inference_elapsed * 1000.0
            max_latency_ms = max(max_latency_ms, latency_ms)
            latency_bin = int(np.searchsorted(latency_edges_ms, latency_ms, side="right") - 1)
            if latency_bin < 0:
                latency_underflow += 1
            elif latency_bin >= len(latency_counts):
                latency_overflow += 1
            else:
                latency_counts[latency_bin] += 1

            simulation_started = perf_counter()
            next_obs, reward, terminated, truncated, info = env.step(env_action)
            _record_performance_sample(performance_timings, phase_samples, "simulation_s", perf_counter() - simulation_started)
            next_obs = np.asarray(next_obs, dtype=np.float32).reshape(-1)
            reward = float(reward)
            native_reward = float(info.get("native_reward", reward))
            done = bool(terminated or truncated)
            at_horizon = bool(truncated and info.get("endpoint_event") == "horizon")
            if algorithm == "PPO":
                ppo_rows.append((obs.copy(), np.asarray(action).copy(), logp, value, reward,
                                 next_obs.copy(), bool(terminated), bool(truncated), at_horizon,
                                 None if latent is None else np.asarray(latent).copy()))
            elif algorithm == "DQN":
                policy.observe(obs, int(env_action), reward, next_obs, bool(terminated), bool(truncated),
                               finite_horizon_end=at_horizon)
                next_step = step + 1
                should_update = (policy.environment_steps >= config.warmup_steps
                                 and policy.replay.size >= config.batch_size
                                 and next_step % config.update_every == 0)
                before_parameters = ([p.detach().clone() for p in _policy_parameters(policy, algorithm)]
                                     if should_update else [])
                optimizer_started = perf_counter()
                update_metrics = policy.update(environment_steps=next_step, total_steps=total_steps)
                _record_performance_sample(performance_timings, phase_samples, "optimizer_s", perf_counter() - optimizer_started)
                if update_metrics is not None:
                    update_count += 1
                    training_metrics.append(_update_metric_record(
                        algorithm=algorithm, policy=policy, algorithm_metrics=update_metrics,
                        parameter_before=before_parameters, step=next_step, update_index=update_count,
                        episodes=len(returns), started=started, prior_elapsed_s=prior_elapsed_s,
                        rollout_length=config.batch_size,
                    ))
            else:
                policy.observe(obs, env_action, reward, next_obs, bool(terminated), bool(truncated),
                               finite_horizon_end=at_horizon)
                should_update = (policy.environment_steps >= config.warmup_steps
                                 and policy.replay.size >= config.batch_size)
                before_parameters = ([p.detach().clone() for p in _policy_parameters(policy, algorithm)]
                                     if should_update else [])
                optimizer_started = perf_counter()
                update_metrics = policy.update()
                _record_performance_sample(performance_timings, phase_samples, "optimizer_s", perf_counter() - optimizer_started)
                if update_metrics is not None:
                    update_count += 1
                    training_metrics.append(_update_metric_record(
                        algorithm=algorithm, policy=policy, algorithm_metrics=update_metrics,
                        parameter_before=before_parameters, step=step + 1, update_index=update_count,
                        episodes=len(returns), started=started, prior_elapsed_s=prior_elapsed_s,
                        rollout_length=config.batch_size,
                    ))

            episode_return += reward
            episode_native_return += native_reward
            episode_length += 1
            episode_violation_count += int(bool(info.get("failure", False)))
            step += 1
            if progress_callback and step % 1024 == 0:
                now = perf_counter()
                if now - last_progress >= progress_interval_s:
                    progress_callback(step)
                    last_progress = now
            if done:
                returns.append(episode_return)
                lengths.append(episode_length)
                terminated_episodes += int(bool(terminated))
                truncated_episodes += int(bool(truncated))
                episode_success = info.get("task_success")
                elapsed_now = prior_elapsed_s + perf_counter() - started
                learning_rate_now = _optimizer_learning_rate(policy)
                episode_missing = {
                    "train.cost": "no cost channel or training cost function is defined",
                    "train.loss": "episode-level record; no optimizer update occurs at this frequency",
                    "train.grad_norm": "episode-level record; no optimizer update occurs at this frequency",
                    "train.preclip_grad_norm": "episode-level record; no optimizer update occurs at this frequency",
                    "train.update_norm": "episode-level record; no optimizer update occurs at this frequency",
                    "train.checkpoint_bytes": "runner callback does not report bytes written by its external serializer",
                }
                episode_missing["train.epoch"] = (
                    "episode-level record; PPO epoch is only defined per optimizer update"
                    if algorithm == "PPO" else f"{algorithm} has no epoch concept"
                )
                if episode_success is None:
                    episode_missing["train.success"] = "environment did not provide task_success"
                training_metrics.append({
                    "record_type": "episode",
                    "env_step": int(step),
                    "update_index": int(update_count),
                    "epoch": None,
                    "episodes_so_far": len(returns),
                    "grad_steps": int(getattr(policy, "gradient_steps", getattr(policy, "updates", update_count))),
                    "samples_seen": int(step),
                    "rollout_length": int(episode_length),
                    "return_raw": float(episode_native_return),
                    "return_train": float(episode_return),
                    "length": int(episode_length),
                    "terminated": bool(terminated),
                    "truncated": bool(truncated),
                    "cost": None,
                    "violation_count": int(episode_violation_count),
                    "success": None if episode_success is None else bool(episode_success),
                    "train_wall_s": float(elapsed_now),
                    "samples_per_s": float(step / max(elapsed_now, 1e-12)),
                    "learning_rate": learning_rate_now,
                    "loss": None,
                    "grad_norm": None,
                    "preclip_grad_norm": None,
                    "update_norm": None,
                    "parameter_norm": _parameter_norm(_policy_parameters(policy, algorithm)),
                    "nan_count": 0,
                    "checkpoint_bytes": None,
                    "algorithm_metrics": {},
                    "missing_reason": episode_missing,
                })
                episode_return = 0.0
                episode_native_return = 0.0
                episode_length = 0
                episode_violation_count = 0
                episode_seed = int(rng.integers(0, 2**32 - 1))
                reset_started = perf_counter()
                obs, _ = env.reset(seed=episode_seed)
                _record_performance_sample(performance_timings, phase_samples, "reset_s", perf_counter() - reset_started)
                obs = np.asarray(obs, dtype=np.float32).reshape(-1)
            else:
                obs = next_obs

            if algorithm == "PPO" and (len(ppo_rows) >= rollout_limit or step == total_steps):
                arrays = list(zip(*ppo_rows))
                obs_t = torch.as_tensor(np.stack(arrays[0]), dtype=torch.float32)
                action_t = torch.as_tensor(np.stack(arrays[1]), dtype=torch.long if discrete else torch.float32)
                latent_t = None if discrete else torch.as_tensor(np.stack(arrays[9]), dtype=torch.float32)
                values_t = torch.as_tensor(arrays[3], dtype=torch.float32)
                rewards_t = torch.as_tensor(arrays[4], dtype=torch.float32).reshape(-1, 1)
                terminated_t = torch.as_tensor(arrays[6], dtype=torch.bool).reshape(-1, 1)
                truncated_t = torch.as_tensor(arrays[7], dtype=torch.bool).reshape(-1, 1)
                finite_t = torch.as_tensor(arrays[8], dtype=torch.bool).reshape(-1, 1)
                with torch.no_grad():
                    next_values = policy.model.value(
                        torch.as_tensor(np.stack(arrays[5]), dtype=torch.float32, device=policy.device)
                    ).detach().cpu().reshape(-1, 1)
                advantages, targets = generalized_advantage_estimate(
                    rewards_t, values_t.reshape(-1, 1), next_values, terminated_t, truncated_t,
                    gamma=config.gamma, gae_lambda=config.gae_lambda, finite_horizon_end=finite_t,
                )
                before_parameters = [p.detach().clone() for p in _policy_parameters(policy, algorithm)]
                optimizer_started = perf_counter()
                metrics = policy.update(PPOUpdateBatch(
                    obs_t, action_t, torch.as_tensor(arrays[2], dtype=torch.float32),
                    advantages.reshape(-1), targets.reshape(-1), latents=latent_t,
                ))
                _record_performance_sample(performance_timings, phase_samples, "optimizer_s", perf_counter() - optimizer_started)
                if len(metrics) > 0:
                    update_count += 1
                    update_record = _update_metric_record(
                        algorithm=algorithm, policy=policy, algorithm_metrics=metrics,
                        parameter_before=before_parameters, step=step, update_index=update_count,
                        episodes=len(returns), started=started, prior_elapsed_s=prior_elapsed_s,
                        rollout_length=len(arrays[0]),
                    )
                    training_metrics.append(update_record)
                    epoch_metrics = metrics.get("epoch_metrics")
                    if not isinstance(epoch_metrics, list) or len(epoch_metrics) != policy.config.epochs:
                        raise ValueError("PPO update must return one validated epoch_metrics row per configured epoch")
                    for expected_index, epoch_metrics_row in enumerate(epoch_metrics):
                        epoch_record = _ppo_epoch_metric_record(
                            epoch_metrics=epoch_metrics_row, policy=policy, step=step,
                            update_index=update_count, episodes=len(returns), started=started,
                            prior_elapsed_s=prior_elapsed_s, rollout_length=len(arrays[0]),
                        )
                        if epoch_record["epoch"] != expected_index + 1:
                            raise ValueError("PPO epoch summaries are missing, duplicated, or out of order")
                        training_metrics.append(epoch_record)
                ppo_rows.clear()

            if checkpoint_callback and done:
                newly_completed = sorted(m for m in pending_milestones if m <= step)
                if newly_completed:
                    pending_milestones.difference_update(newly_completed)
                    # Persist the cumulative set so a resumed run does not duplicate milestones.
                    completed_milestone_set.update(newly_completed)
                    _run_checkpoint_callback(
                        checkpoint_callback, step, newly_completed, make_payload=trainer_checkpoint,
                        policy=policy, update_count=update_count, episodes=len(returns),
                        started=started, prior_elapsed_s=prior_elapsed_s,
                        training_metrics=training_metrics,
                        performance_timings=performance_timings,
                        phase_samples=phase_samples,
                    )

        evaluation_started = perf_counter()
        clean_evaluation = (evaluate_clean_starts(make_env, policy, evaluation_reset_seeds)
                            if evaluation_reset_seeds else None)
        _record_performance_sample(performance_timings, phase_samples, "evaluation_s", perf_counter() - evaluation_started)
        elapsed = prior_elapsed_s + perf_counter() - started
        aggregation_started = perf_counter()
        action_rng = getattr(env.action_space, "np_random", None)
        if action_rng is None:
            raise RuntimeError("action-space RNG unavailable when capturing final training state")
        continuation_state = {
            "step": step,
            "update_count": int(update_count),
            "episode_returns": list(returns),
            "episode_lengths": list(lengths),
            "terminated_episodes": terminated_episodes,
            "truncated_episodes": truncated_episodes,
            "episode_return_in_progress": float(episode_return),
            "episode_length_in_progress": int(episode_length),
            "observation": np.asarray(obs, dtype=np.float32).copy(),
            "native_state_vector": _state_vector(env, obs).copy(),
            "environment_rng_state": deepcopy(env.unwrapped.np_random.bit_generator.state),
            "reset_rng_state": deepcopy(rng.bit_generator.state),
            "action_space_rng_state": deepcopy(action_rng.bit_generator.state),
        }
        final_policy_state = policy.state_dict()
        final_training_metrics = tuple(deepcopy(training_metrics))
        def quantile_ms(q: float) -> float | None:
            if not inference_samples:
                return None
            rank = q * (inference_samples - 1)
            if latency_underflow and rank < latency_underflow:
                return float(latency_edges_ms[0])
            rank -= latency_underflow
            cumulative = 0
            for index, count in enumerate(latency_counts):
                if rank < cumulative + count:
                    fraction = (rank - cumulative) / max(int(count), 1)
                    return float(latency_edges_ms[index] + fraction *
                                 (latency_edges_ms[index + 1] - latency_edges_ms[index]))
                cumulative += int(count)
            return float(latency_edges_ms[-1]) if latency_overflow else max_latency_ms
        _record_performance_sample(
            performance_timings, phase_samples, "aggregation_s", perf_counter() - aggregation_started
        )
        performance_metrics = {
            **performance_timings,
            "total_s": None,
            "steps_per_s": None,
            "inference_p50_ms": quantile_ms(0.50),
            "inference_p95_ms": quantile_ms(0.95),
            "inference_p99_ms": quantile_ms(0.99),
            "max_latency_ms": max_latency_ms if inference_samples else None,
            "inference_latency_histogram": {
                "bin_edges_ms": latency_edges_ms.tolist(), "counts": latency_counts.tolist(),
                "underflow_count": latency_underflow, "overflow_count": latency_overflow,
                "sample_count": inference_samples, "method": "logarithmic bins; upper-bin quantile interpolation",
            },
            "phase_timing_samples_s": phase_samples,
            "deadline_misses": 0,
            "timeouts": 0,
            "failures": 0,
            "retries": 0,
            "event_scope": "single in-process training attempt; no scheduler deadline or retry policy",
            "clock": "time.perf_counter; non-overlapping component boundaries; blocked is residual",
        }
        wall_s = perf_counter() - wall_started
        performance_timings["blocked_s"] = max(0.0, wall_s - sum(performance_timings.values()))
        performance_metrics.update({
            "blocked_s": performance_timings["blocked_s"],
            "total_s": wall_s,
            "steps_per_s": float(step / wall_s) if wall_s > 0 else None,
        })
        return TrainingResult(algorithm, env.track_spec.code, seed, step, len(returns), tuple(returns),
                              tuple(lengths), terminated_episodes, truncated_episodes,
                              int(update_count), elapsed, clean_evaluation, final_policy_state, asdict(config),
                              continuation_state, final_training_metrics, performance_metrics)
    finally:
        env.close()
        torch.set_num_threads(previous_threads)

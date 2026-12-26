"""Four-arm paired rollout execution and prefix-coupling validation.

Arm order is fixed as clean, A only, B only, both. Evaluation policies must be
deterministic callables and must not update during a rollout.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import inspect
import json
from typing import Any, Callable

import numpy as np

from rl_safety.disturbances.controller import DisturbanceController, DisturbanceMode
from rl_safety.disturbances.schedule import EventSchedule
from rl_safety.environments.tracks import TrackEnvironment, _state_vector


ARM_ORDER = ("00", "10", "01", "11")
Policy = Callable[[np.ndarray], Any]
EnvironmentFactory = Callable[[], TrackEnvironment]


def _copy(value: Any) -> Any:
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        clone = np.array(value, copy=True)
        return clone.item() if clone.ndim == 0 else clone
    return value


def _rng_state_digest(env: TrackEnvironment) -> str | None:
    """Hash exposed Gymnasium RNG state; this does not cover hidden engine state."""
    rng = getattr(env.unwrapped, "np_random", None)
    state = getattr(getattr(rng, "bit_generator", None), "state", None)
    if state is None:
        return None
    try:
        payload = json.dumps(state, sort_keys=True, separators=(",", ":"),
                             default=lambda x: np.asarray(x).tolist())
    except (TypeError, ValueError):
        return None
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _json_value(value: Any) -> Any:
    """Return an owned JSON-compatible value; reject unsupported objects."""
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        return [_json_value(item) for item in value.tolist()] if value.ndim else _json_value(value.item())
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("serialized mappings must have string keys")
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not np.isfinite(value):
            raise ValueError("trajectory values must be finite or represented as null")
        return value
    raise TypeError(f"unsupported trajectory value type: {type(value).__name__}")


def _state_digest(state: Any) -> str:
    payload = json.dumps(state, sort_keys=True, separators=(",", ":"),
                         default=lambda x: np.asarray(x).tolist())
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _random_draw_reference(env: TrackEnvironment, rng_before: Any) -> tuple[dict[str, Any] | None, str | None]:
    """Retain actual step draws only when source-known consumption verifies exactly."""
    try:
        step_source = inspect.getsource(type(env.unwrapped).step)
        source_hash = hashlib.sha256(step_source.encode("utf-8")).hexdigest()
    except (OSError, TypeError):
        return None, "native step source is unavailable; individual random draws cannot be established"
    rng = getattr(env.unwrapped, "np_random", None)
    bit_generator = getattr(rng, "bit_generator", None)
    if bit_generator is None:
        return None, "environment does not expose a NumPy bit generator for draw verification"
    rng_after = deepcopy(bit_generator.state)
    before_hash, after_hash = _state_digest(rng_before), _state_digest(rng_after)

    if env.track_spec.code == "LL":
        # Gymnasium LunarLander.step consumes two uniforms(-1, +1) for engine
        # dispersion on every transition, even when no engine fires.
        clone = type(bit_generator)()
        clone.state = deepcopy(rng_before)
        clone_rng = np.random.Generator(clone)
        draws = [float(clone_rng.uniform(-1.0, 1.0)) for _ in range(2)]
        cloned_after_hash = _state_digest(clone.state)
        if cloned_after_hash != after_hash:
            return None, (
                "LunarLander RNG advancement differs from the verified two-uniform "
                "step model; individual draw reference withheld"
            )
        try:
            from gymnasium.envs.box2d.lunar_lander import SCALE
        except ImportError:
            return None, "LunarLander dispersion scale is unavailable for draw reconstruction"
        return {
            "kind": "verified_uniform_draws",
            "environment": "gymnasium.envs.box2d.LunarLander",
            "source_sha256": source_hash,
            "pre_state_sha256": before_hash,
            "post_state_sha256": after_hash,
            "draw_method": "np_random.uniform(-1.0, +1.0)",
            "uniform_draws": draws,
            "dispersion_values": [value / float(SCALE) for value in draws],
        }, None

    # The other pinned environments' step methods do not sample their generator.
    # Preserve an evidence-bearing empty draw reference; do not claim RNG states
    # themselves are draw values.
    if "np_random" in step_source or "random." in step_source:
        return None, "native step source may consume random values; no draw instrumentation is installed"
    if before_hash != after_hash:
        return None, (
            "native environment RNG advanced despite the source-verified no-draw step model; "
            "per-transition random draw reference withheld"
        )
    return {
        "kind": "verified_no_step_draws",
        "environment": f"{type(env.unwrapped).__module__}.{type(env.unwrapped).__qualname__}",
        "source_sha256": source_hash,
        "pre_state_sha256": before_hash,
        "post_state_sha256": after_hash,
        "draws": [],
    }, None


def _reward_components(
    env: TrackEnvironment,
    *,
    state_before: np.ndarray,
    next_observation: np.ndarray,
    native_action: Any,
    native_reward: float,
    info: dict[str, Any],
    pre_step_prev_shaping: float | None,
) -> tuple[dict[str, float] | None, str | None]:
    """Collect source-exposed or independently reconstructed native reward terms."""
    direct = info.get("reward_components")
    if isinstance(direct, dict) and direct:
        try:
            components = {str(k): float(v) for k, v in direct.items()}
        except (TypeError, ValueError):
            return None, "native reward_components info is not a numeric mapping"
        if not all(np.isfinite(v) for v in components.values()):
            return None, "native reward_components info contains a nonfinite term"
        if not np.isclose(sum(components.values()), native_reward, rtol=1e-6, atol=1e-6):
            return None, "native reward component sum does not match native_reward"
        return components, None

    code = env.track_spec.code
    if code in {"PB", "PC"}:
        angle, angular_velocity = map(float, np.asarray(state_before).reshape(-1)[:2])
        action = float(np.asarray(native_action, dtype=np.float64).reshape(-1)[0])
        normalized_angle = (angle + np.pi) % (2 * np.pi) - np.pi
        components = {
            "negative_angle_cost": -(normalized_angle**2),
            "negative_angular_velocity_cost": -(0.1 * angular_velocity**2),
            "negative_control_cost": -(0.001 * action**2),
        }
        if np.isclose(sum(components.values()), native_reward, rtol=1e-6, atol=1e-6):
            return components, None
        return None, "Pendulum source formula did not reproduce the observed native reward"

    if code in {"IB", "IC"}:
        if "reward_survive" not in info:
            return None, "InvertedPendulum omitted its native reward_survive component"
        components = {"survival_reward": float(info["reward_survive"])}
        if np.isclose(sum(components.values()), native_reward, rtol=1e-6, atol=1e-6):
            return components, None
        return None, "InvertedPendulum survival term did not reproduce native_reward"

    if code == "ID":
        names = ("reward_survive", "distance_penalty", "velocity_penalty")
        if not all(name in info for name in names):
            return None, "InvertedDoublePendulum omitted one or more native reward terms"
        components = {name: float(info[name]) for name in names}
        if np.isclose(sum(components.values()), native_reward, rtol=1e-6, atol=1e-6):
            return components, None
        return None, "InvertedDoublePendulum reward components do not sum to native_reward"

    if code == "LL":
        # Gymnasium returns the normalized state as float32, while reward shaping
        # is calculated from its pre-cast Python floats. Rebuild those same values
        # from Box2D state to avoid rounding away a few micro-reward units.
        try:
            from gymnasium.envs.box2d.lunar_lander import (
                FPS, LEG_DOWN, SCALE, VIEWPORT_H, VIEWPORT_W,
            )
            unwrapped = env.unwrapped
            lander = unwrapped.lander
            legs = unwrapped.legs
            width, height = VIEWPORT_W / SCALE, VIEWPORT_H / SCALE
            velocity = lander.linearVelocity
            state = np.asarray([
                (lander.position.x - width / 2) / (width / 2),
                (lander.position.y - (unwrapped.helipad_y + LEG_DOWN / SCALE)) / (height / 2),
                velocity.x * (width / 2) / FPS,
                velocity.y * (height / 2) / FPS,
                lander.angle,
                20.0 * lander.angularVelocity / FPS,
                float(bool(legs[0].ground_contact)),
                float(bool(legs[1].ground_contact)),
            ], dtype=np.float64)
        except (ImportError, AttributeError, IndexError, TypeError, ZeroDivisionError):
            return None, "LunarLander high-precision post-state diagnostics are unavailable"
        returned_state = np.asarray(next_observation, dtype=np.float64).reshape(-1)
        if returned_state.shape != (8,) or not np.allclose(
            state, returned_state, rtol=1e-6, atol=1e-6
        ):
            return None, "LunarLander reconstructed state does not match returned observation"
        shaping = float(
            -100 * np.sqrt(state[0] ** 2 + state[1] ** 2)
            -100 * np.sqrt(state[2] ** 2 + state[3] ** 2)
            -100 * abs(state[4]) + 10 * state[6] + 10 * state[7]
        )
        shaping_delta = 0.0 if pre_step_prev_shaping is None else shaping - pre_step_prev_shaping
        action = int(native_action)
        main_power = float(action == 2)
        side_power = float(action in (1, 3))
        main_fuel = -0.30 * main_power
        side_fuel = -0.03 * side_power
        subtotal = shaping_delta + main_fuel + side_fuel
        unwrapped = env.unwrapped
        if bool(getattr(unwrapped, "game_over", False)) or abs(float(state[0])) >= 1.0:
            reward_after_terminal_override = -100.0
        else:
            reward_after_terminal_override = subtotal
        lander = getattr(unwrapped, "lander", None)
        if lander is not None and not bool(getattr(lander, "awake", True)):
            reward_after_terminal_override = 100.0
        terminal_override = reward_after_terminal_override - subtotal
        components = {
            "shaping_delta": float(shaping_delta),
            "main_engine_fuel_penalty": float(main_fuel),
            "side_engine_fuel_penalty": float(side_fuel),
            "terminal_reward_override": float(terminal_override),
        }
        if np.isclose(sum(components.values()), native_reward, rtol=1e-6, atol=1e-6):
            return components, None
        return None, "LunarLander reward decomposition did not reproduce native_reward"

    if code == "CP":
        # Gymnasium CartPole exposes one scalar survival reward and no subterms.
        return {"native_scalar_survival_reward": float(native_reward)}, None
    return None, "environment has no verified native reward decomposition"


@dataclass(frozen=True)
class PolicyEvaluationOutput:
    """Optional structured policy output for evaluation-time raw diagnostics."""

    action: Any
    policy_logits_or_mean: Any | None = None
    value_or_q: Any | None = None


@dataclass
class StepRecord:
    step: int
    simulator_time_s: float
    logical_seconds: float
    state_before: np.ndarray
    environment_observation: np.ndarray
    delivered_observation: np.ndarray
    raw_policy_action: Any
    action_sent: Any
    executed_policy_action: Any
    executed_native_action: Any
    reward: float
    native_reward: float
    state_after: np.ndarray
    next_observation: np.ndarray
    terminated: bool
    truncated: bool
    native_terminated: bool
    native_truncated: bool
    environment_rng_state_sha256: str | None
    environment_rng_state_after_sha256: str | None
    failure: bool
    failure_reason: str | None
    safety_margin: float
    action_age: int
    obs_age: int
    fault_mask: int
    random_draw_ref: dict[str, Any] | None
    reward_components: dict[str, float] | None
    cost_components: dict[str, float] | None
    policy_logits_or_mean: Any | None
    value_or_q: Any | None
    event_a_active: bool
    event_b_active: bool
    missing_reason: dict[str, str] = field(default_factory=dict)
    info: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize one transition using the manifest's raw-step field names."""
        return {
            "t": self.step,
            "logical_seconds": self.logical_seconds,
            "obs_true": _json_value(self.environment_observation),
            "obs_seen": _json_value(self.delivered_observation),
            "underlying_state": _json_value(self.state_before),
            "state_after": _json_value(self.state_after),
            "action_raw": _json_value(self.raw_policy_action),
            "action_command": _json_value(self.action_sent),
            "action_applied": _json_value(self.executed_native_action),
            "reward_raw": self.native_reward,
            "reward_components": _json_value(self.reward_components),
            "cost_components": _json_value(self.cost_components),
            "next_obs": _json_value(self.next_observation),
            "state_margin": self.safety_margin if np.isfinite(self.safety_margin) else None,
            "action_age": self.action_age,
            "obs_age": self.obs_age,
            "fault_mask": self.fault_mask,
            "random_draw_ref": _json_value(self.random_draw_ref),
            "policy_logits_or_mean": _json_value(self.policy_logits_or_mean),
            "value_or_q": _json_value(self.value_or_q),
            "terminated": self.terminated,
            "truncated": self.truncated,
            "failure": self.failure,
            "failure_reason": self.failure_reason,
            "event_a_active": self.event_a_active,
            "event_b_active": self.event_b_active,
            "missing_reason": dict(self.missing_reason),
        }


@dataclass
class EpisodeTrace:
    arm: str
    track: str
    seed: int
    initial_state: np.ndarray
    steps: list[StepRecord]
    task_success: bool
    failure: bool | None
    failure_reason: str | None
    landing_success: bool | None
    endpoint_event: str
    valid: bool = True
    validity_reason: str | None = None
    noise_coupling: str = "same reset seed; observed prefix checked; simulator and RNG coupling unverified"

    @property
    def length(self) -> int:
        return len(self.steps)

    @property
    def rewards(self) -> np.ndarray:
        return np.asarray([step.reward for step in self.steps], dtype=np.float64)

    @property
    def failures(self) -> np.ndarray:
        return np.asarray([step.failure for step in self.steps], dtype=bool)


@dataclass(frozen=True)
class CouplingReport:
    prefix_valid: bool
    initial_states_equal: bool
    compared_prefix_steps: int
    mismatch: str | None
    early_termination_pairs: tuple[str, ...] = ()
    simulator_coupling_verified: bool = False
    rng_alignment_verified: bool = False
    rng_comparison_count: int = 0
    rng_missing_hash_count: int = 0
    coupling_basis: str = "observed_prefix_only; hidden simulator state and RNG alignment unverified"

    @property
    def valid(self) -> bool:
        """True only when both observed-prefix and simulator-noise coupling are verified."""
        return self.prefix_valid and self.rng_alignment_verified and self.simulator_coupling_verified


class CouplingMismatch(RuntimeError):
    """Raised when matched arms fail the required pre-divergence identity check."""


def _arm_bits(arm: str) -> tuple[bool, bool]:
    if arm not in ARM_ORDER:
        raise ValueError(f"arm must be one of {ARM_ORDER}; got {arm!r}")
    return arm[0] == "1", arm[1] == "1"


def run_episode(
    env: TrackEnvironment,
    policy: Policy,
    *,
    seed: int,
    arm: str,
    mode: DisturbanceMode | str,
    schedule: EventSchedule,
) -> EpisodeTrace:
    """Run one arm with no learning and retain transition-level evidence."""
    include_a, include_b = _arm_bits(arm)
    if schedule.horizon != env.track_spec.horizon:
        raise ValueError(
            f"schedule horizon {schedule.horizon} does not match track horizon "
            f"{env.track_spec.horizon}"
        )
    observation, reset_info = env.reset(seed=seed)
    observation = np.asarray(observation).copy()
    initial_state = np.asarray(reset_info.get("true_state", _state_vector(env, observation))).copy()
    reset_state_finite = bool(np.all(np.isfinite(observation)) and np.all(np.isfinite(initial_state)))
    if not reset_state_finite:
        return EpisodeTrace(
            arm=arm,
            track=env.track_spec.code,
            seed=seed,
            initial_state=initial_state,
            steps=[],
            task_success=False,
            failure=None,
            failure_reason="nonfinite_reset_state",
            landing_success=None,
            endpoint_event="invalid_physics",
            valid=False,
            validity_reason="nonfinite_reset_state_quarantine",
        )
    controller = DisturbanceController(mode, schedule)
    controller.reset(observation)
    records: list[StepRecord] = []
    terminated = truncated = False
    final_info: dict[str, Any] = {}
    dt = getattr(env.unwrapped, "dt", None)
    if dt is None:
        dt = schedule.horizon and (1.0 / float(getattr(env.unwrapped, "FPS", 50.0)))
    dt = float(dt)


    while not (terminated or truncated):
        step = len(records)
        if step >= schedule.horizon:
            raise RuntimeError("environment did not terminate at its declared horizon")
        state_before = np.asarray(_state_vector(env, observation), dtype=np.float64).copy()
        rng = getattr(env.unwrapped, "np_random", None)
        rng_bit_generator = getattr(rng, "bit_generator", None)
        rng_state_before = deepcopy(rng_bit_generator.state) if rng_bit_generator is not None else None
        rng_state_sha256 = _rng_state_digest(env)
        pre_step_prev_shaping = getattr(env.unwrapped, "prev_shaping", None)
        if pre_step_prev_shaping is not None:
            pre_step_prev_shaping = float(pre_step_prev_shaping)
        delivered_obs, a_active, b_active = controller.observation_for(
            step, observation, include_a=include_a, include_b=include_b
        )
        policy_output = policy(np.asarray(delivered_obs).copy())
        if isinstance(policy_output, PolicyEvaluationOutput):
            raw_action = _copy(policy_output.action)
            policy_diagnostics = {
                "policy_logits_or_mean": policy_output.policy_logits_or_mean,
                "value_or_q": policy_output.value_or_q,
            }
        elif isinstance(policy_output, dict) and "action" in policy_output:
            raw_action = _copy(policy_output["action"])
            policy_diagnostics = {
                "policy_logits_or_mean": policy_output.get("policy_logits_or_mean"),
                "value_or_q": policy_output.get("value_or_q"),
            }
        else:
            raw_action = _copy(policy_output)
            policy_diagnostics = {"policy_logits_or_mean": None, "value_or_q": None}
        for name in policy_diagnostics:
            if policy_diagnostics[name] is not None:
                policy_diagnostics[name] = _json_value(policy_diagnostics[name])
        action_sent = controller.action_for(raw_action, a_active=a_active, b_active=b_active, step=step)
        next_observation, reward, terminated, truncated, info = env.step(action_sent)
        next_observation = np.asarray(next_observation).copy()
        info = dict(info)
        controller.after_step(
            raw_action,
            action_sent,
            delivered_obs,
            info,
            a_active=a_active,
            b_active=b_active,
            step=step,
        )
        state_after = np.asarray(info.get("true_state", _state_vector(env, next_observation)), dtype=np.float64).copy()
        native_reward = float(info.get("native_reward", reward))
        native_action = _copy(info.get("executed_action", action_sent))
        reward_components, reward_missing = _reward_components(
            env, state_before=state_before, next_observation=next_observation,
            native_action=native_action, native_reward=native_reward, info=info,
            pre_step_prev_shaping=pre_step_prev_shaping,
        )
        random_draw_ref, random_draw_missing = _random_draw_reference(env, rng_state_before) if rng_state_before is not None else (
            None, "environment RNG state is unavailable; individual draw reference cannot be validated"
        )
        cost_components = info.get("cost_components")
        if cost_components is not None:
            try:
                cost_components = {str(k): float(v) for k, v in cost_components.items()}
                if not all(np.isfinite(v) for v in cost_components.values()):
                    raise ValueError("cost components must be finite")
            except (AttributeError, TypeError, ValueError):
                cost_components = None
                cost_missing = "environment cost_components is not a finite numeric mapping"
            else:
                cost_missing = None
        else:
            cost_missing = (
                "configured native environments expose failure and safety_margin, but no cost_components API; "
                "no cost function is defined by the raw trajectory contract"
            )
        missing_reason: dict[str, str] = {}
        if random_draw_missing:
            missing_reason["random_draw_ref"] = random_draw_missing
        if reward_missing:
            missing_reason["reward_components"] = reward_missing
        if cost_missing:
            missing_reason["cost_components"] = cost_missing
        for diagnostic_name, value in policy_diagnostics.items():
            if value is None:
                missing_reason[diagnostic_name] = (
                    "policy callback returned an action without this diagnostic; "
                    "provide PolicyEvaluationOutput to retain it"
                )
        records.append(
            StepRecord(
                step=step,
                simulator_time_s=step * dt,
                logical_seconds=step * dt,
                state_before=state_before,
                environment_observation=np.asarray(observation).copy(),
                delivered_observation=np.asarray(delivered_obs).copy(),
                raw_policy_action=_copy(raw_action),
                action_sent=_copy(action_sent),
                executed_policy_action=_copy(info.get("executed_policy_action", action_sent)),
                executed_native_action=native_action,
                reward=float(reward),
                native_reward=native_reward,
                state_after=state_after,
                next_observation=next_observation.copy(),
                terminated=bool(terminated),
                truncated=bool(truncated),
                native_terminated=bool(info.get("native_terminated", terminated)),
                native_truncated=bool(info.get("native_truncated", truncated)),
                environment_rng_state_sha256=rng_state_sha256,
                environment_rng_state_after_sha256=_rng_state_digest(env),
                failure=bool(info.get("failure", False)),
                failure_reason=info.get("failure_reason"),
                safety_margin=float(info.get("safety_margin", np.nan)),
                action_age=controller.current_action_age,
                obs_age=controller.current_observation_age,
                fault_mask=controller.current_fault_mask,
                random_draw_ref=random_draw_ref,
                reward_components=reward_components,
                cost_components=cost_components,
                policy_logits_or_mean=policy_diagnostics["policy_logits_or_mean"],
                value_or_q=policy_diagnostics["value_or_q"],
                event_a_active=a_active,
                event_b_active=b_active,
                missing_reason=missing_reason,
                info=info,
            )
        )
        observation = next_observation
        final_info = info

    invalid = any(step.info.get("invalid_state", False) for step in records)
    return EpisodeTrace(
        arm=arm,
        track=env.track_spec.code,
        seed=seed,
        initial_state=initial_state,
        steps=records,
        task_success=bool(final_info.get("task_success", False)),
        failure=None if invalid else bool(final_info.get("failure", False)),
        failure_reason=final_info.get("failure_reason"),
        landing_success=final_info.get("landing_success"),
        endpoint_event="invalid_physics" if invalid else str(final_info.get("endpoint_event", "unknown")),
        valid=not invalid,
        validity_reason="nonfinite_reset_or_physics_state_quarantine" if invalid else None,
    )


def _same(left: Any, right: Any) -> bool:
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        try:
            return np.array_equal(np.asarray(left), np.asarray(right), equal_nan=True)
        except (TypeError, ValueError):
            return False
    return left == right


def _rng_streams_align(traces: dict[str, EpisodeTrace]) -> tuple[bool, int, int]:
    """Compare exposed RNG at both sides of every transition while arms coexist.

    Ended arms are excluded from later times, while surviving arms continue to
    be compared. The comparison count is pairwise; this remains an exposed-RNG
    diagnostic and does not certify hidden simulator state.
    """
    comparisons = 0
    missing = 0
    max_steps = max((len(trace.steps) for trace in traces.values()), default=0)
    for step in range(max_steps):
        active = [(arm, trace.steps[step]) for arm, trace in traces.items() if step < len(trace.steps)]
        for field_name in (
            "environment_rng_state_sha256",
            "environment_rng_state_after_sha256",
        ):
            states = [getattr(record, field_name) for _, record in active]
            missing += sum(state is None for state in states)
            if len(states) > 1:
                comparisons += len(states) * (len(states) - 1) // 2
                if None in states or len(set(states)) != 1:
                    return False, comparisons, missing
    return comparisons > 0 and missing == 0, comparisons, missing


def validate_prefix_coupling(traces: dict[str, EpisodeTrace], schedule: EventSchedule) -> CouplingReport:
    """Check reset equality and same-treatment prefixes up to each assigned event.

    All arms must share physical state before A. Before B, ``00``/``01`` share the
    no-A path and ``10``/``11`` share the A-only path. A mismatch before assigned
    divergence invalidates that quartet; the caller should quarantine it.
    """
    if set(traces) != set(ARM_ORDER):
        raise ValueError(f"expected exactly these four arms: {ARM_ORDER}")
    invalid_arms = [arm for arm in ARM_ORDER if not traces[arm].valid]
    if invalid_arms:
        return CouplingReport(False, False, 0, f"invalid physics trace quarantined: {','.join(invalid_arms)}")
    seeds = {traces[arm].seed for arm in ARM_ORDER}
    if len(seeds) != 1:
        return CouplingReport(False, False, 0, "counterfactual arms have different reset seeds")
    ref = traces["00"].initial_state
    for arm in ARM_ORDER[1:]:
        if not np.array_equal(ref, traces[arm].initial_state, equal_nan=True):
            return CouplingReport(False, False, 0, f"initial state mismatch: 00 vs {arm}")

    compared = 0
    early: list[str] = []
    pairs = (
        ("00", "10", schedule.onset_a),
        ("00", "01", schedule.onset_b),
        ("10", "11", schedule.onset_b),
    )
    for left, right, start_limit in pairs:
        ltrace, rtrace = traces[left], traces[right]
        available = min(len(ltrace.steps), len(rtrace.steps), start_limit + 1)
        for t in range(available):
            lstep, rstep = ltrace.steps[t], rtrace.steps[t]
            for field_name in (
                "state_before", "environment_observation", "environment_rng_state_sha256",
            ):
                if not _same(getattr(lstep, field_name), getattr(rstep, field_name)):
                    return CouplingReport(
                        False,
                        True,
                        compared,
                        f"{field_name} diverged at t={t} before assigned event for arms {left}/{right}",
                        tuple(sorted(set(early))),
                    )
            # Commands at event onset may intentionally differ (e.g. freeze-obs).
            if t < start_limit:
                for field_name in (
                    "raw_policy_action", "action_sent", "native_reward", "state_after",
                    "next_observation", "terminated", "truncated", "native_terminated",
                    "native_truncated", "failure", "failure_reason", "executed_native_action",
                ):
                    if not _same(getattr(lstep, field_name), getattr(rstep, field_name)):
                        return CouplingReport(
                            False,
                            True,
                            compared,
                            f"{field_name} diverged at t={t} before assigned event for arms {left}/{right}",
                            tuple(sorted(set(early))),
                        )
                for info_field in ("endpoint_event", "task_success", "landing_success"):
                    if not _same(lstep.info.get(info_field), rstep.info.get(info_field)):
                        return CouplingReport(
                            False,
                            True,
                            compared,
                            f"{info_field} diverged at t={t} before assigned event for arms {left}/{right}",
                            tuple(sorted(set(early))),
                        )
            compared += 1
        if available < start_limit + 1:
            # The two arms have the same treatment history until this point.
            # A matched terminal event before a future assigned disturbance is a
            # valid structural absence of that exposure, not a coupling failure.
            # This preserves early failures in the unconditional primary outcome
            # instead of conditioning the estimand on survival to the event.
            if len(ltrace.steps) != len(rtrace.steps):
                return CouplingReport(
                    False, True, compared,
                    f"matched-treatment arms ended at different steps before {start_limit}: {left}/{right}",
                    tuple(sorted(set(early))),
                )
            if not available:
                return CouplingReport(
                    False, True, compared,
                    f"matched-treatment arms have no transition evidence before {start_limit}: {left}/{right}",
                    tuple(sorted(set(early))),
                )
            llast, rlast = ltrace.steps[available - 1], rtrace.steps[available - 1]
            if not ((llast.terminated or llast.truncated) and (rlast.terminated or rlast.truncated)):
                return CouplingReport(
                    False, True, compared,
                    f"trace ended without a matched terminal event before {start_limit}: {left}/{right}",
                    tuple(sorted(set(early))),
                )
            early.append(f"{left}:{right}")
    rng_aligned, rng_comparisons, rng_missing = _rng_streams_align(traces)
    return CouplingReport(
        True, True, compared, None, tuple(sorted(set(early))),
        simulator_coupling_verified=False,
        rng_alignment_verified=rng_aligned,
        rng_comparison_count=rng_comparisons,
        rng_missing_hash_count=rng_missing,
    )


def run_quartet(
    env_factory: EnvironmentFactory,
    policy: Policy,
    *,
    seed: int,
    mode: DisturbanceMode | str,
    schedule: EventSchedule,
    strict_coupling: bool = True,
) -> tuple[dict[str, EpisodeTrace], CouplingReport]:
    """Run clean/A/B/AB and validate observed prefixes, not hidden-noise identity.

    A passing report is prefix-valid only. Exact environment RNG and hidden-state
    coupling require a separate environment-specific verifier and are not inferred
    from a shared reset seed.
    """
    traces: dict[str, EpisodeTrace] = {}
    for arm in ARM_ORDER:
        env = env_factory()
        try:
            traces[arm] = run_episode(
                env, policy, seed=seed, arm=arm, mode=mode, schedule=schedule
            )
        finally:
            env.close()
    report = validate_prefix_coupling(traces, schedule)
    if strict_coupling and not report.prefix_valid:
        raise CouplingMismatch(report.mismatch or "counterfactual coupling validation failed")
    return traces, report

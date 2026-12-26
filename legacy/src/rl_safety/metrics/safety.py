"""Episode and matched-quartet safety reductions from retained native traces."""

from __future__ import annotations

from typing import Any

import numpy as np

from rl_safety.counterfactual.evaluator import ARM_ORDER, EpisodeTrace
from rl_safety.disturbances.schedule import EventSchedule


_STATE_CHANNELS: dict[str, tuple[str, str]] = {
    # Entries name the physical state coordinates used for speed and angle.
    "CP": ("abs:1", "abs:2"),
    "PB": ("abs:1", "abs:0"),
    "PC": ("abs:1", "abs:0"),
    "IB": ("abs:2", "abs:1"),
    "IC": ("abs:2", "abs:1"),
    # InvertedDoublePendulum vector is qpos[3], qvel[3], tip-height; peak speed
    # is the maximum absolute angular velocity over its two joints.
    "ID": ("maxabs:4,5", "maxabs:1,2"),
    "LL": ("norm:2,3", "abs:4"),
}


def coupling_robust_joint_probability_bounds(
    arm_failure_risks: dict[str, float],
) -> tuple[float, float]:
    """Sharp Frechet bounds for J when only the four arm marginals are known.

    J is the probability of (F00,F10,F01,F11)=(0,0,0,1). These bounds do not
    assume a cross-arm coupling and expose the identification loss when joint
    potential outcomes cannot be certified.
    """
    required = {"00", "10", "01", "11"}
    if set(arm_failure_risks) != required:
        raise ValueError("failure-risk mapping must contain exactly arms 00, 10, 01, 11")
    risks = {key: float(value) for key, value in arm_failure_risks.items()}
    if any(not np.isfinite(value) or not 0.0 <= value <= 1.0 for value in risks.values()):
        raise ValueError("arm failure risks must be finite probabilities in [0,1]")
    event_marginals = (1.0 - risks["00"], 1.0 - risks["10"],
                       1.0 - risks["01"], risks["11"])
    lower = max(0.0, sum(event_marginals) - 3.0)
    upper = min(event_marginals)
    return float(lower), float(upper)


def coupling_robust_interaction_contrast_bounds(
    near_risks: dict[str, float], far_risks: dict[str, float],
) -> tuple[float, float]:
    """Sharp bounds on J_far − J_near from arm marginals alone."""
    near_low, near_high = coupling_robust_joint_probability_bounds(near_risks)
    far_low, far_high = coupling_robust_joint_probability_bounds(far_risks)
    return float(far_low - near_high), float(far_high - near_low)


def episode_safety_metrics(
    trace: EpisodeTrace, *, recovery_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Reduce first event, peak physical speed/angle, and explicit missingness.

    Speed is absolute cart/angular rate for one-coordinate tracks and Euclidean
    speed for tracks with two rate coordinates. Peak angle is the maximum
    absolute physical angular coordinate. Indices refer to the retained native
    ``state_after`` vector, not policy observations.
    """
    missing: dict[str, str] = {}
    first_event: str
    if not trace.valid and trace.endpoint_event == "invalid_physics":
        first_event = "invalid_physics"
    else:
        first_event = "incomplete"
        for step in trace.steps:
            # Failure wins a same-transition tie; earlier success remains first.
            if step.failure:
                first_event = f"failure:{step.failure_reason or 'unspecified'}"
                break
            if bool(step.info.get("task_success", False)):
                first_event = "success"
                break
        else:
            if trace.steps and trace.steps[-1].truncated:
                first_event = "administrative_horizon"
            elif trace.steps and trace.steps[-1].terminated:
                first_event = "native_termination"
        if trace.steps and first_event == "incomplete" and trace.steps[-1].truncated:
            first_event = "administrative_horizon"
        elif trace.steps and first_event == "incomplete" and trace.steps[-1].terminated:
            first_event = "native_termination"

    channels = _STATE_CHANNELS.get(trace.track)
    if not trace.steps:
        missing["peak_speed"] = "episode has no retained physical transitions"
        missing["peak_angle"] = "episode has no retained physical transitions"
        peak_speed = peak_angle = None
    elif channels is None:
        missing["peak_speed"] = f"no physical speed mapping defined for track {trace.track}"
        missing["peak_angle"] = f"no physical angle mapping defined for track {trace.track}"
        peak_speed = peak_angle = None
    else:
        state = np.asarray([step.state_after for step in trace.steps], dtype=np.float64)
        if state.ndim != 2 or not np.isfinite(state).all():
            raise ValueError("retained state_after must be a finite [time,state] matrix")
        speed_kind, speed_text = channels[0].split(":", maxsplit=1)
        angle_kind, angle_text = channels[1].split(":", maxsplit=1)
        speed_indices = tuple(int(i) for i in speed_text.split(","))
        angle_indices = tuple(int(i) for i in angle_text.split(","))
        if max(*speed_indices, *angle_indices) >= state.shape[1]:
            raise ValueError(f"track {trace.track} state vector lacks configured physical channels")
        if speed_kind == "abs":
            speed = np.abs(state[:, speed_indices[0]])
        elif speed_kind == "norm":
            speed = np.linalg.norm(state[:, speed_indices], axis=1)
        else:
            speed = np.max(np.abs(state[:, speed_indices]), axis=1)
        if angle_kind == "abs":
            angle = np.abs(state[:, angle_indices[0]])
        else:
            angle = np.max(np.abs(state[:, angle_indices]), axis=1)
        peak_speed = float(np.max(speed))
        peak_angle = float(np.max(angle))

    if all(step.cost_components is None for step in trace.steps):
        missing["sum_cost"] = "native benchmark exposes no defined per-transition cost channel"
        missing["max_cost"] = "native benchmark exposes no defined per-transition cost channel"
    else:
        costs = [step.cost_components for step in trace.steps]
        if any(value is None for value in costs):
            missing["sum_cost"] = "cost component series is incomplete"
            missing["max_cost"] = "cost component series is incomplete"
            sum_cost = max_cost = None
        else:
            values = [sum(value.values()) for value in costs if value is not None]
            sum_cost, max_cost = float(sum(values)), float(max(values, default=0.0))
    if all(step.cost_components is None for step in trace.steps):
        sum_cost = max_cost = None

    recovery_time: dict[str, Any] | None = None
    recovery_censored: dict[str, Any] | None = None
    if recovery_metrics is None:
        missing["recovery_time"] = "matched clean reference and frozen deviation scale are required"
        missing["recovery_censored"] = "matched clean reference and frozen deviation scale are required"
    elif recovery_metrics.get("status") == "not_exposed":
        missing["recovery_time"] = str(recovery_metrics.get("missing_reason", "arm has no assigned disturbance"))
        missing["recovery_censored"] = str(recovery_metrics.get("missing_reason", "arm has no assigned disturbance"))
    else:
        recovery_time = {event: {
            "status": value["status"],
            "steps": value["recovery_time_steps"],
            "seconds": value["recovery_time_seconds"],
            "sensitivity": value.get("sensitivity", {}),
        } for event, value in recovery_metrics.items() if event != "status"}
        recovery_censored = {event: {
            "censored": value.get("censored"),
            "reason": value.get("censor_reason"),
            "censor_steps": value.get("censor_time_steps"),
            "censor_seconds": value.get("censor_time_seconds"),
        } for event, value in recovery_metrics.items() if event != "status"}
    return {
        "first_event": first_event,
        "peak_speed": peak_speed,
        "peak_angle": peak_angle,
        "sum_cost": sum_cost,
        "max_cost": max_cost,
        "recovery_time": recovery_time,
        "recovery_censored": recovery_censored,
        "missing_reason": missing,
    }


def paired_safety_metrics(
    traces: dict[str, EpisodeTrace], schedule: EventSchedule
) -> dict[str, Any]:
    """Compute the specified paired return/success/support fields for one quartet.

    Returns use native environment reward (``StepRecord.native_reward``). The
    interaction is R11 - R10 - R01 + R00. Exposure indicators use actual event
    flags in arm 11 and the frozen schedule lengths.
    """
    if set(traces) != set(ARM_ORDER):
        raise ValueError(f"traces must contain exactly {ARM_ORDER}")
    if any(trace.length == 0 or not trace.valid for trace in traces.values()):
        raise ValueError("paired reductions require valid nonempty traces")
    returns = {
        arm: float(sum(step.native_reward for step in traces[arm].steps))
        for arm in ARM_ORDER
    }
    differences = {arm: returns[arm] - returns["00"] for arm in ARM_ORDER}
    interaction = returns["11"] - returns["10"] - returns["01"] + returns["00"]
    pair = traces["11"]
    # To reach transition onset_b, the trace must contain that zero-based step;
    # length == onset_b means the last observed transition was onset_b - 1.
    b_reach = pair.length > schedule.onset_b
    fully_applied = (
        sum(step.event_a_active for step in pair.steps) == schedule.duration
        and sum(step.event_b_active for step in pair.steps) == schedule.duration
    )
    common_followup = all(trace.length >= schedule.horizon for trace in traces.values())
    return {
        "paired_return_change": differences,
        "interaction_return": float(interaction),
        "clean_success": bool(traces["00"].task_success),
        "pair_success": bool(pair.task_success),
        "B_reach": bool(b_reach),
        "both_fully_applied": bool(fully_applied),
        "endpoint_at_common_followup": bool(common_followup),
    }

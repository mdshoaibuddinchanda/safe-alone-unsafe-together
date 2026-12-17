from __future__ import annotations

import numpy as np
import pytest
from dataclasses import replace

from rl_safety.counterfactual.evaluator import EpisodeTrace, StepRecord
from rl_safety.disturbances.schedule import EventSchedule
from rl_safety.metrics.safety import (
    coupling_robust_interaction_contrast_bounds,
    coupling_robust_joint_probability_bounds,
    episode_safety_metrics,
    paired_safety_metrics,
)
from rl_safety.recovery import recovery_summary


def _trace(arm: str, reward: float, *, length: int = 5, task_success: bool = True) -> EpisodeTrace:
    steps = []
    for t in range(length):
        state = np.asarray([0.0, float(t), 0.1 * t, 0.0])
        a_active = arm[0] == "1" and 1 <= t < 2
        b_active = arm[1] == "1" and 3 <= t < 4
        steps.append(StepRecord(
            step=t, simulator_time_s=float(t), logical_seconds=float(t),
            state_before=state.copy(), environment_observation=state.copy(),
            delivered_observation=state.copy(), raw_policy_action=0, action_sent=0,
            executed_policy_action=0, executed_native_action=0, reward=reward / length,
            native_reward=reward / length, state_after=state.copy(),
            next_observation=state.copy(), terminated=False, truncated=t == length - 1,
            native_terminated=False, native_truncated=False,
            environment_rng_state_sha256="x", environment_rng_state_after_sha256="x",
            failure=False, failure_reason=None, safety_margin=1.0, action_age=0,
            obs_age=0, fault_mask=int(a_active) | (int(b_active) << 1),
            random_draw_ref=None, reward_components=None,
            cost_components={"constraint": float(t)}, policy_logits_or_mean=None,
            value_or_q=None, event_a_active=a_active, event_b_active=b_active,
            info={"task_success": bool(task_success and t == length - 1)},
        ))
    return EpisodeTrace(arm, "CP", 123, np.zeros(4), steps, task_success, False,
                       None, None, "horizon")


def test_episode_safety_metrics_reconstruct_physical_peaks_and_costs():
    trace = _trace("00", 5.0)
    trace.steps[2].state_after[1] = 3.5
    trace.steps[3].state_after[2] = -0.8
    metrics = episode_safety_metrics(trace)
    assert metrics["first_event"] == "success"
    assert metrics["peak_speed"] == 4.0
    assert metrics["peak_angle"] == pytest.approx(0.8)
    assert metrics["sum_cost"] == pytest.approx(10.0)
    assert metrics["max_cost"] == pytest.approx(4.0)
    assert metrics["recovery_time"] is None
    assert "recovery_time" in metrics["missing_reason"]


@pytest.mark.parametrize(
    ("track", "state", "expected_speed", "expected_angle"),
    [
        ("CP", [1.0, 2.0, -0.3, 0.4], 2.0, 0.3),
        ("PB", [-0.3, 2.0], 2.0, 0.3),
        ("PC", [0.3, -2.0], 2.0, 0.3),
        ("IB", [0.0, -0.3, 2.0, 4.0], 2.0, 0.3),
        ("IC", [0.0, 0.3, -2.0, 4.0], 2.0, 0.3),
        ("ID", [8.0, -0.3, 0.4, 9.0, -2.0, 3.0, 1.2], 3.0, 0.4),
        ("LL", [1.0, 2.0, 3.0, 4.0, -0.5, 6.0, 0.0, 0.0], 5.0, 0.5),
    ],
)
def test_peak_speed_and_angle_use_each_track_physical_coordinates(
    track, state, expected_speed, expected_angle
):
    trace = _trace("00", 1.0)
    trace = replace(trace, track=track)
    trace.steps = [replace(trace.steps[0], state_after=np.asarray(state, dtype=np.float64))]
    metrics = episode_safety_metrics(trace)
    assert metrics["peak_speed"] == pytest.approx(expected_speed)
    assert metrics["peak_angle"] == pytest.approx(expected_angle)


def test_paired_metrics_reconstruct_arm_contrasts_and_support_boundaries():
    traces = {arm: _trace(arm, value) for arm, value in
              zip(("00", "10", "01", "11"), (5.0, 6.0, 7.0, 12.0), strict=True)}
    schedule = EventSchedule(1, 3, 1, 5, 1, "A", "near")
    metrics = paired_safety_metrics(traces, schedule)
    assert metrics["paired_return_change"] == {"00": 0.0, "10": 1.0, "01": 2.0, "11": 7.0}
    assert metrics["interaction_return"] == 4.0
    assert metrics["clean_success"] and metrics["pair_success"]
    assert metrics["B_reach"] and metrics["both_fully_applied"]
    assert metrics["endpoint_at_common_followup"]

    short = dict(traces)
    short["11"] = _trace("11", 12.0, length=3)
    short_metrics = paired_safety_metrics(short, schedule)
    assert not short_metrics["B_reach"]
    assert not short_metrics["both_fully_applied"]
    assert not short_metrics["endpoint_at_common_followup"]


def test_joint_failure_attribution_bounds_retain_coupling_uncertainty():
    risks = {arm: 0.5 for arm in ("00", "10", "01", "11")}
    assert coupling_robust_joint_probability_bounds(risks) == (0.0, 0.5)
    lower, upper = coupling_robust_interaction_contrast_bounds(risks, risks)
    assert (lower, upper) == (-0.5, 0.5)

    # All arms share U: every marginal is 0.5, while J is zero.
    shared_u = np.asarray([[0, 0, 0, 0], [1, 1, 1, 1]], dtype=int)
    shared_j = np.mean((shared_u[:, 0] == 0) & (shared_u[:, 1] == 0)
                       & (shared_u[:, 2] == 0) & (shared_u[:, 3] == 1))
    # Flip only the 11 arm: the same marginals now attain J=0.5.
    flipped = np.asarray([[0, 0, 0, 1], [1, 1, 1, 0]], dtype=int)
    flipped_j = np.mean((flipped[:, 0] == 0) & (flipped[:, 1] == 0)
                        & (flipped[:, 2] == 0) & (flipped[:, 3] == 1))
    assert shared_j == 0.0 and flipped_j == 0.5


def test_recovery_rejects_unobserved_failure_and_never_reports_negative_censoring():
    d = np.asarray([1.0, 1.0, 1.0])
    safe = np.zeros(3, dtype=bool)
    with pytest.raises(ValueError, match="observed transition"):
        recovery_summary(d, safe, outage_end_step=0, horizon_steps=8, failure_step=6)
    before_outage_end = recovery_summary(
        d, safe, outage_end_step=4, horizon_steps=8, failure_step=2
    )
    assert before_outage_end.status == "failure_before_recovery"
    assert before_outage_end.censor_time_steps == 0

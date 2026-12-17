from __future__ import annotations

import numpy as np

from rl_safety.recovery import recovery_summary, scaled_state_deviation


def test_scaled_angle_deviation_wraps_at_pi():
    clean = np.asarray([[np.pi - 0.01, 0.0]])
    perturbed = np.asarray([[-np.pi + 0.01, 0.0]])
    delta = scaled_state_deviation(perturbed, clean, np.asarray([0.01, 1.0]), angular_indices=(0,))
    assert np.isclose(delta[0], 2**0.5)


def test_recovery_requires_five_sustained_safe_states():
    deviations = np.asarray([0.9, 0.2, 0.2, 0.2, 0.2, 0.2, 0.8])
    safe = np.asarray([True, True, True, True, True, True, True])
    result = recovery_summary(deviations, safe, outage_end_step=0, horizon_steps=7)
    assert result.status == "recovered"
    assert result.recovery_time_steps == 1
    assert result.eligible_post_outage_steps == 6


def test_recovery_keeps_failure_and_short_followup_as_distinct_competing_events():
    values = np.asarray([1.0, 0.2, 0.2, 0.2, 0.2])
    safe = np.ones(5, dtype=bool)
    failed = recovery_summary(values, safe, outage_end_step=0, horizon_steps=5, failure_step=3)
    assert failed.status == "failure_before_recovery"
    short = recovery_summary(values[:3], safe[:3], outage_end_step=0, horizon_steps=3)
    assert short.status == "administratively_censored_short_followup"

from __future__ import annotations

import numpy as np
import pytest

from rl_safety.metrics.trace import episode_trace_metrics


def test_trace_metrics_use_native_action_bounds_for_saturation():
    states = np.asarray([[0.0], [1.0], [0.0]])
    result = episode_trace_metrics(
        states, np.zeros_like(states), np.ones(1), np.ones(3), np.ones(3),
        np.asarray([0.0, 2.0, 0.0]),
        np.asarray([0.0, 2.0, 0.0]), dt_s=0.1, terminated=False, truncated=True,
        action_low=np.asarray([-2.0]), action_high=np.asarray([2.0]),
    )
    assert result["length"] == 3
    assert result["action_saturation_count"] == 1
    assert result["squared_action_integral"] == pytest.approx(0.4)
    assert result["deviation_auc"] == pytest.approx(0.1)


def test_trace_metrics_require_bounds_for_saturation_not_guessing():
    state = np.zeros((1, 1))
    result = episode_trace_metrics(state, state, np.ones(1), np.ones(1), np.ones(1), np.zeros(1), np.zeros(1),
                                  dt_s=0.1, terminated=False, truncated=True)
    assert result["action_saturation_count"] is None


def test_first_violation_step_is_one_based_transition_number():
    state = np.zeros((3, 1))
    margins = np.asarray([-0.1, 0.2, -0.3])
    result = episode_trace_metrics(
        state, state, np.ones(1), margins, np.ones(3), np.zeros((3, 1)),
        np.zeros((3, 1)), dt_s=0.1, terminated=True, truncated=False,
        action_low=np.asarray([-1.0]), action_high=np.asarray([1.0]),
    )
    assert result["first_violation_step"] == 1

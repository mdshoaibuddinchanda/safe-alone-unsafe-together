"""Bounded exact-replay checks on all pinned native benchmark configurations."""

from __future__ import annotations

from dataclasses import replace
import copy
import os

import numpy as np
import pytest

from rl_safety.counterfactual import run_episode, run_quartet, validate_prefix_coupling
from rl_safety.disturbances import EventSchedule
from rl_safety.environments.tracks import TRACKS, make_track


@pytest.mark.parametrize("code", tuple(TRACKS))
def test_native_same_seed_replay_and_common_prefix(code: str) -> None:
    base = TRACKS[code]
    full_horizon = os.environ.get("RL_SAFETY_FULL_NATIVE") == "1"
    horizon = base.horizon if full_horizon else 12
    spec = replace(base, horizon=horizon)
    schedule = EventSchedule(onset_a=3, onset_b=6, duration=1, horizon=horizon,
                             gap=2, anchor="A", band="near")

    def factory():
        return make_track(spec)

    env = factory()
    try:
        if env.action_space.__class__.__name__ == "Discrete":
            def policy(_obs):
                return int(abs(float(_obs[0])) * 1000) % env.action_space.n
        else:
            action_shape = env.action_space.shape
            def policy(_obs):
                obs = np.asarray(_obs, dtype=np.float32).reshape(-1)
                repeats = np.resize(obs, action_shape)
                return np.tanh(repeats).astype(np.float32)
    finally:
        env.close()

    traces, report = run_quartet(factory, policy, seed=5_770_001, mode="hold",
                                 schedule=schedule, strict_coupling=False)
    assert report.initial_states_equal
    assert report.prefix_valid, (code, report.mismatch)
    assert report.rng_alignment_verified
    assert not report.simulator_coupling_verified
    assert set(traces) == {"00", "10", "01", "11"}
    assert all(0 < trace.length <= horizon for trace in traces.values())

    # Evaluation order must not change an arm: each arm receives its own reset
    # seed and native environment, regardless of the order in which arms run.
    reverse_traces = {}
    for arm in ("11", "01", "10", "00"):
        reverse_env = factory()
        try:
            reverse_traces[arm] = run_episode(
                reverse_env, policy, seed=5_770_001, arm=arm, mode="hold", schedule=schedule
            )
        finally:
            reverse_env.close()
    for arm in traces:
        assert traces[arm].length == reverse_traces[arm].length
        for left, right in zip(traces[arm].steps, reverse_traces[arm].steps, strict=True):
            for field in ("state_before", "action_sent", "state_after", "environment_rng_state_after_sha256"):
                a, b = getattr(left, field), getattr(right, field)
                if isinstance(a, np.ndarray):
                    np.testing.assert_array_equal(a, b, err_msg=f"{code} {arm} {field}")
                else:
                    assert a == b, (code, arm, field)

    # Negative control: deliberately corrupt one exposed RNG hash. The validator
    # must reject the coupling report and mark the RNG streams unaligned.
    broken_rng = copy.deepcopy(traces)
    broken_rng["11"].steps[0].environment_rng_state_sha256 = "deliberately-broken"
    negative_control = validate_prefix_coupling(broken_rng, schedule)
    assert not negative_control.prefix_valid
    assert not negative_control.rng_alignment_verified

    replay_env = factory()
    try:
        repeated = run_episode(replay_env, policy, seed=5_770_001, arm="11",
                               mode="hold", schedule=schedule)
    finally:
        replay_env.close()
    original = traces["11"]
    assert np.array_equal(original.initial_state, repeated.initial_state)
    assert original.length == repeated.length
    for left, right in zip(original.steps, repeated.steps, strict=True):
        for field in (
            "state_before", "environment_observation", "delivered_observation",
            "raw_policy_action", "action_sent", "executed_native_action", "native_reward",
            "state_after", "next_observation", "terminated", "truncated",
            "environment_rng_state_sha256",
        ):
            a, b = getattr(left, field), getattr(right, field)
            if isinstance(a, np.ndarray):
                np.testing.assert_array_equal(a, b, err_msg=f"{code} {field}")
            else:
                assert a == b, (code, field)

    # The A/B hold disturbance delivers the previous executed policy command
    # exactly at its half-open onset; the command resumes immediately after.
    for arm in ("10", "11"):
        trace = traces[arm]
        if len(trace.steps) > schedule.onset_a:
            np.testing.assert_array_equal(
                trace.steps[schedule.onset_a].action_sent,
                trace.steps[schedule.onset_a - 1].executed_policy_action,
            )
        if len(trace.steps) > schedule.onset_a + 1:
            np.testing.assert_array_equal(
                trace.steps[schedule.onset_a + 1].action_sent,
                trace.steps[schedule.onset_a + 1].raw_policy_action,
            )
    for arm in ("01", "11"):
        trace = traces[arm]
        if len(trace.steps) > schedule.onset_b:
            np.testing.assert_array_equal(
                trace.steps[schedule.onset_b].action_sent,
                trace.steps[schedule.onset_b - 1].executed_policy_action,
            )
        if len(trace.steps) > schedule.onset_b + 1:
            np.testing.assert_array_equal(
                trace.steps[schedule.onset_b + 1].action_sent,
                trace.steps[schedule.onset_b + 1].raw_policy_action,
            )

    # Exposed RNG state should stay aligned where the native environment uses
    # action-independent draws (including LunarLander's per-step dispersion).
    for t in range(schedule.onset_a):
        hashes = {trace.steps[t].environment_rng_state_sha256 for trace in traces.values()}
        assert len(hashes) == 1, (code, t, hashes)
        for field in ("state_before", "environment_observation", "action_sent", "state_after", "next_observation"):
            values = [getattr(trace.steps[t], field) for trace in traces.values()]
            if isinstance(values[0], np.ndarray):
                assert all(np.array_equal(values[0], value) for value in values[1:]), (code, t, field)
            else:
                assert all(values[0] == value for value in values[1:]), (code, t, field)

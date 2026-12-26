"""Small deterministic conformance checks for track wrappers and paired rollouts."""

from __future__ import annotations

import numpy as np
import pytest
import gymnasium as gym
from gymnasium import spaces
from types import SimpleNamespace

from rl_safety.counterfactual import run_episode, run_quartet, validate_prefix_coupling
from rl_safety.disturbances import DisturbanceController, DisturbanceMode, EventSchedule, event_active
from rl_safety.environments import TRACKS, TrackEnvironment, TrackSpec


class FakeCartPole(gym.Env):
    observation_space = spaces.Box(-np.inf, np.inf, shape=(4,), dtype=np.float64)
    action_space = spaces.Discrete(2)

    def __init__(self, *, fail_angle: float = 0.0):
        self.fail_angle = fail_angle
        self.state = np.zeros(4, dtype=np.float64)
        self.steps = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.state = np.zeros(4, dtype=np.float64)
        self.steps = 0
        return self.state.copy(), {}

    def step(self, action):
        assert self.action_space.contains(action)
        self.steps += 1
        self.state = np.asarray([0.01 * self.steps, 0.0, self.fail_angle, 0.0])
        return self.state.copy(), 1.0, False, False, {}


class ActionDependentRngCartPole(FakeCartPole):
    def step(self, action):
        if int(action) == 1:
            self.np_random.random()
        return super().step(action)


class NonfiniteResetCartPole(FakeCartPole):
    def reset(self, *, seed=None, options=None):
        observation, info = super().reset(seed=seed, options=options)
        observation[:] = np.nan
        self.state = observation.copy()
        return observation, info


class FakePendulum(gym.Env):
    observation_space = spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)
    action_space = spaces.Box(-2.0, 2.0, shape=(1,), dtype=np.float32)

    def __init__(self):
        self.state = np.zeros(2, dtype=np.float64)
        self.last_action = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.state = np.asarray([0.0, 0.0])
        return np.asarray([1.0, 0.0, 0.0], dtype=np.float32), {}

    def step(self, action):
        self.last_action = np.asarray(action).copy()
        return np.asarray([1.0, 0.0, 0.0], dtype=np.float32), -1.0, False, False, {}


class FakeLander(gym.Env):
    observation_space = spaces.Box(-np.inf, np.inf, shape=(8,), dtype=np.float64)
    action_space = spaces.Discrete(4)

    def __init__(self):
        self.lander = SimpleNamespace(
            position=SimpleNamespace(x=10.0, y=5.0),
            linearVelocity=SimpleNamespace(x=0.0, y=0.0),
            angle=0.0,
            angularVelocity=0.0,
            awake=True,
        )
        self.legs = []
        self.game_over = False
        self.obs = np.zeros(8, dtype=np.float64)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.game_over = False
        self.lander.awake = True
        self.obs = np.zeros(8, dtype=np.float64)
        return self.obs.copy(), {}

    def step(self, action):
        assert self.action_space.contains(action)
        return self.obs.copy(), 0.0, bool(self.game_over or not self.lander.awake), False, {}


def test_manifest_track_specs_match_frozen_matrix():
    assert len(TRACKS) == 7
    assert TRACKS["CP"].env_id == "CartPole-v1"
    assert TRACKS["PB"].env_id == TRACKS["PC"].env_id == "Pendulum-v1"
    assert TRACKS["IB"].action_bound == 0.5
    assert TRACKS["IC"].action_bound == 3.0
    assert TRACKS["ID"].action_bound == 1.0
    assert TRACKS["LL"].disable_wind and TRACKS["LL"].horizon == 400


def test_half_open_boundaries_and_schedule_gap():
    schedule = EventSchedule.from_anchor(
        anchor="A", fixed_onset=4, gap=2, duration=3, horizon=20, band="near"
    )
    assert (schedule.onset_a, schedule.onset_b) == (4, 9)
    assert not event_active(3, 4, 3)
    assert event_active(4, 4, 3)
    assert event_active(6, 4, 3)
    assert not event_active(7, 4, 3)
    assert not event_active(9, None, 3)
    with pytest.raises(ValueError, match="gap"):
        EventSchedule(4, 10, 3, 20, 1, "A", "near")


def test_disturbance_controller_holds_executed_and_delays_raw_command():
    schedule = EventSchedule(1, 6, 2, 12, 3, "A", "near")
    hold = DisturbanceController("hold", schedule)
    hold.reset(np.asarray([0.0]))
    hold.after_step(5, 5, np.asarray([0.0]), {"executed_policy_action": 5}, a_active=False, b_active=False)
    assert hold.action_for(9, a_active=True, b_active=False) == 5

    lag = DisturbanceController("lag1", schedule)
    lag.reset(np.asarray([0.0]))
    lag.after_step(7, 7, np.asarray([0.0]), {}, a_active=False, b_active=False)
    assert lag.action_for(99, a_active=True, b_active=False) == 7


def test_frozen_observation_uses_last_delivered_value():
    schedule = EventSchedule(1, 6, 2, 12, 3, "A", "near")
    controller = DisturbanceController(DisturbanceMode.FREEZE_OBS, schedule)
    controller.reset(np.asarray([0.0]))
    controller.last_delivered_observation = np.asarray([2.0])
    seen, a, b = controller.observation_for(1, np.asarray([99.0]), include_a=True, include_b=False)
    assert a and not b
    np.testing.assert_array_equal(seen, [2.0])


@pytest.mark.parametrize(
    ("mode", "expected_actions", "expected_observations"),
    [
        ("hold", [0, 1, 1, 1, 4, 5, 5, 5, 8], list(range(9))),
        ("lag1", [0, 1, 1, 2, 4, 5, 5, 6, 8], list(range(9))),
        ("freeze_obs", [0, 1, 2, 3, 4, 5, 6, 7, 8], [0, 1, 1, 1, 4, 5, 5, 5, 8]),
    ],
)
def test_disturbance_transcripts_have_exact_halfopen_duration_and_recovery(
    mode, expected_actions, expected_observations
):
    schedule = EventSchedule(2, 6, 2, 10, 2, "A", "near")
    controller = DisturbanceController(mode, schedule)
    controller.reset(np.asarray([0]))
    seen_rows, action_rows, active_rows = [], [], []
    for step in range(9):
        observed = np.asarray([step])
        seen, a, b = controller.observation_for(step, observed, include_a=True, include_b=True)
        raw = step
        sent = controller.action_for(raw, a_active=a, b_active=b)
        seen_rows.append(int(seen[0]))
        action_rows.append(int(sent))
        active_rows.append(a or b)
        controller.after_step(raw, sent, seen, {"executed_policy_action": sent}, a_active=a, b_active=b)
    assert action_rows == expected_actions
    assert seen_rows == expected_observations
    assert sum(active_rows) == 4


def test_track_wrapper_horizon_and_native_flags_are_separate():
    spec = TrackSpec("CP", "CartPole-v1", "discrete", 2, 4, (1, 1), None, "cartpole")
    env = TrackEnvironment(FakeCartPole(), spec, reward_mode="survival")
    env.reset(seed=42)
    _, reward, terminated, truncated, info = env.step(0)
    assert reward == 1.0 and not terminated and not truncated
    assert info["native_terminated"] is False
    _, reward, terminated, truncated, info = env.step(1)
    assert reward == 1.0 and not terminated and truncated
    assert info["endpoint_event"] == "success"
    assert info["native_truncated"] is False


def test_default_rewards_follow_protocol_by_track_family():
    cp = TrackEnvironment(FakeCartPole(), TRACKS["CP"])
    ll = TrackEnvironment(FakeLander(), TRACKS["LL"])
    assert cp.reward_mode == "survival"
    assert ll.reward_mode == "native"


def test_track_wrapper_threshold_failure_precedes_horizon():
    spec = TrackSpec("CP", "CartPole-v1", "discrete", 2, 4, (1, 1), None, "cartpole")
    env = TrackEnvironment(FakeCartPole(fail_angle=0.22), spec, reward_mode="survival")
    env.reset(seed=5)
    _, reward, terminated, truncated, info = env.step(0)
    assert reward == 0.0 and terminated and not truncated
    assert info["failure"] is True
    assert info["failure_reason"] == "cartpole_termination_or_threshold"
    assert info["endpoint_event"] == "failure"


def test_binary_torque_mapping_and_reset_are_seed_reproducible():
    spec = TrackSpec("PB", "Pendulum-v1", "binary_torque", 3, 4, (1, 2), 2.0, "pendulum_angle")
    env_a = TrackEnvironment(FakePendulum(), spec)
    obs_a, info_a = env_a.reset(seed=117)
    env_b = TrackEnvironment(FakePendulum(), spec)
    obs_b, info_b = env_b.reset(seed=117)
    np.testing.assert_array_equal(obs_a, obs_b)
    np.testing.assert_array_equal(info_a["initial_state"], info_b["initial_state"])
    assert abs(info_a["initial_state"][0]) <= 0.18
    assert abs(info_a["initial_state"][1]) <= 0.45
    _, _, _, _, info = env_a.step(1)
    np.testing.assert_array_equal(info["executed_action"], [2.0])
    assert info["executed_policy_action"] == 1


def test_lander_horizon_without_landing_is_unresolved_not_a_crash():
    spec = TrackSpec("LL", "LunarLander-v3", "discrete", 2, 4, (1, 2), None, "lander_crash_or_exit")
    env = TrackEnvironment(FakeLander(), spec)
    env.reset(seed=30)
    env.step(0)
    _, _, terminated, truncated, info = env.step(0)
    assert not terminated and truncated
    assert not info["failure"]
    assert info["landing_success"] is None
    assert info["endpoint_event"] == "horizon"


def test_lander_sleeping_without_crash_is_success():
    spec = TrackSpec("LL", "LunarLander-v3", "discrete", 4, 4, (1, 2), None, "lander_crash_or_exit")
    env = TrackEnvironment(FakeLander(), spec)
    env.reset(seed=31)
    env.unwrapped.lander.awake = False
    _, _, terminated, truncated, info = env.step(0)
    assert terminated and not truncated
    assert info["landing_success"] is True
    assert info["task_success"] is True
    assert info["failure"] is False


def test_lander_crash_precedes_terminal_success_flags():
    spec = TrackSpec("LL", "LunarLander-v3", "discrete", 4, 4, (1, 2), None, "lander_crash_or_exit")
    env = TrackEnvironment(FakeLander(), spec)
    env.reset(seed=32)
    env.unwrapped.game_over = True
    env.unwrapped.lander.awake = False
    _, _, terminated, truncated, info = env.step(0)
    assert terminated and not truncated
    assert info["failure"] is True
    assert info["landing_success"] is False


def test_clean_negative_control_produces_identical_four_arm_outcomes():
    spec = TrackSpec("CP", "CartPole-v1", "discrete", 8, 4, (1, 2), None, "cartpole")
    schedule = EventSchedule(2, 5, 1, 8, 2, "A", "near")

    def factory():
        return TrackEnvironment(FakeCartPole(), spec, reward_mode="survival")

    traces, report = run_quartet(
        factory,
        lambda observation: 0,
        seed=444,
        mode="hold",
        schedule=schedule,
    )
    assert report.prefix_valid and report.initial_states_equal
    assert not report.valid
    assert not report.simulator_coupling_verified
    assert set(traces) == {"00", "10", "01", "11"}
    assert all(trace.length == 8 and trace.failure is False for trace in traces.values())
    assert len({tuple(trace.rewards) for trace in traces.values()}) == 1


def test_prefix_check_compares_pretransition_rng_at_assigned_onset():
    spec = TrackSpec("CP", "CartPole-v1", "discrete", 8, 4, (1, 2), None, "cartpole")
    schedule = EventSchedule(2, 5, 1, 8, 2, "A", "near")
    traces, _ = run_quartet(
        lambda: TrackEnvironment(FakeCartPole(), spec, reward_mode="survival"),
        lambda observation: 0,
        seed=445,
        mode="hold",
        schedule=schedule,
        strict_coupling=False,
    )
    traces["10"].steps[schedule.onset_a].environment_rng_state_sha256 = "deliberately-mismatched"
    report = validate_prefix_coupling(traces, schedule)
    assert not report.prefix_valid
    assert "environment_rng_state_sha256" in (report.mismatch or "")


def test_action_dependent_rng_consumption_fails_full_stream_alignment():
    spec = TrackSpec("CP", "CartPole-v1", "discrete", 8, 4, (1, 2), None, "cartpole")
    schedule = EventSchedule(2, 5, 1, 8, 2, "A", "near")
    traces, report = run_quartet(
        lambda: TrackEnvironment(ActionDependentRngCartPole(), spec, reward_mode="survival"),
        lambda observation: int(round(float(observation[0]) * 100)) % 2,
        seed=446,
        mode="hold",
        schedule=schedule,
        strict_coupling=False,
    )
    assert report.prefix_valid
    assert not report.rng_alignment_verified
    assert not report.simulator_coupling_verified
    assert not report.valid
    assert any(
        len({trace.steps[t].environment_rng_state_sha256 for trace in traces.values() if t < trace.length}) > 1
        for t in range(min(trace.length for trace in traces.values()))
    )


def test_rng_check_continues_after_early_arms_end():
    spec = TrackSpec("CP", "CartPole-v1", "discrete", 8, 4, (1, 2), None, "cartpole")
    schedule = EventSchedule(2, 5, 1, 8, 2, "A", "near")
    traces, _ = run_quartet(
        lambda: TrackEnvironment(FakeCartPole(), spec, reward_mode="survival"),
        lambda observation: int(round(float(observation[0]) * 100)) % 2,
        seed=447, mode="hold", schedule=schedule, strict_coupling=False,
    )
    # A/AB stop being observed after B; the clean/B arms continue and diverge.
    traces["10"].steps = traces["10"].steps[:6]
    traces["11"].steps = traces["11"].steps[:6]
    traces["01"].steps[7].environment_rng_state_sha256 = "tail-divergence"
    report = validate_prefix_coupling(traces, schedule)
    assert report.prefix_valid
    assert not report.rng_alignment_verified
    assert report.rng_comparison_count > 0


def test_rng_check_compares_post_state_after_final_transition():
    spec = TrackSpec("CP", "CartPole-v1", "discrete", 8, 4, (1, 2), None, "cartpole")
    schedule = EventSchedule(2, 5, 1, 8, 2, "A", "near")
    traces, _ = run_quartet(
        lambda: TrackEnvironment(FakeCartPole(), spec, reward_mode="survival"),
        lambda _observation: 0,
        seed=448, mode="hold", schedule=schedule, strict_coupling=False,
    )
    traces["00"].steps[-1].environment_rng_state_after_sha256 = "final-transition-divergence"
    report = validate_prefix_coupling(traces, schedule)
    assert report.prefix_valid
    assert not report.rng_alignment_verified


def test_prefix_check_keeps_identical_early_failure_before_assigned_event():
    spec = TrackSpec("CP", "CartPole-v1", "discrete", 8, 4, (1, 2), None, "cartpole")
    schedule = EventSchedule(4, 6, 1, 8, 1, "A", "near")
    traces, report = run_quartet(
        lambda: TrackEnvironment(FakeCartPole(fail_angle=0.22), spec, reward_mode="survival"),
        lambda observation: 0,
        seed=45,
        mode="hold",
        schedule=schedule,
        strict_coupling=False,
    )
    assert all(trace.length < schedule.onset_a for trace in traces.values())
    assert report.prefix_valid
    assert report.early_termination_pairs == ("00:01", "00:10", "10:11")
    assert all(trace.failure for trace in traces.values())


def test_nonfinite_physics_is_quarantined_from_binary_failure_metrics():
    spec = TrackSpec("CP", "CartPole-v1", "discrete", 8, 4, (1, 2), None, "cartpole")
    env = TrackEnvironment(FakeCartPole(fail_angle=float("nan")), spec, reward_mode="survival")
    env.reset(seed=46)
    _, _, terminated, _, info = env.step(0)
    assert terminated
    assert info["invalid_state"] is True
    assert info["failure_reason"] == "nonfinite_physics"


def test_invalid_physics_quartet_is_not_primary_valid():
    spec = TrackSpec("CP", "CartPole-v1", "discrete", 8, 4, (1, 2), None, "cartpole")
    schedule = EventSchedule(2, 5, 1, 8, 2, "A", "near")
    traces, report = run_quartet(
        lambda: TrackEnvironment(FakeCartPole(fail_angle=float("nan")), spec, reward_mode="survival"),
        lambda observation: 0,
        seed=47,
        mode="hold",
        schedule=schedule,
        strict_coupling=False,
    )
    assert all(not trace.valid and trace.failure is None for trace in traces.values())
    assert not report.prefix_valid and "invalid physics" in report.mismatch


def test_nonfinite_reset_is_quarantined_before_policy_invocation():
    spec = TrackSpec("CP", "CartPole-v1", "discrete", 8, 4, (1, 2), None, "cartpole")
    schedule = EventSchedule(2, 5, 1, 8, 2, "A", "near")
    called = False

    def policy(_observation):
        nonlocal called
        called = True
        raise AssertionError("policy must not receive an invalid reset observation")

    trace = run_episode(
        TrackEnvironment(NonfiniteResetCartPole(), spec, reward_mode="survival"),
        policy, seed=49, arm="00", mode="hold", schedule=schedule,
    )
    assert not called
    assert not trace.valid
    assert trace.length == 0
    assert trace.endpoint_event == "invalid_physics"
    assert trace.failure is None


def test_schedule_and_native_environment_horizons_must_match():
    spec = TrackSpec("CP", "CartPole-v1", "discrete", 8, 4, (1, 2), None, "cartpole")
    schedule = EventSchedule(2, 6, 1, 10, 3, "A", "near")
    env = TrackEnvironment(FakeCartPole(), spec, reward_mode="survival")
    with pytest.raises(ValueError, match="schedule horizon.*track horizon"):
        run_episode(env, lambda _observation: 0, seed=50, arm="00", mode="hold", schedule=schedule)

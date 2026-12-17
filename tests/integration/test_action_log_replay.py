from dataclasses import replace

import numpy as np
import pytest
from gymnasium import spaces

from rl_safety.counterfactual import run_episode
from rl_safety.counterfactual.evaluator import _rng_state_digest
from rl_safety.disturbances import EventSchedule
from rl_safety.environments.tracks import TRACKS, make_track


@pytest.mark.parametrize("code", tuple(TRACKS))
def test_saved_action_log_replays_native_trajectory_exactly(code):
    spec = replace(TRACKS[code], horizon=8)
    schedule = EventSchedule(1, 4, 2, 8, 1, "A", "near")
    first = make_track(spec)
    try:
        if isinstance(first.action_space, spaces.Discrete):
            def policy(_obs):
                return 0
        else:
            action = np.zeros(first.action_space.shape, dtype=np.float32)
            def policy(_obs):
                return action
        trace = run_episode(first, policy, seed=8_371_901, arm="11",
                            mode="lag1", schedule=schedule)
    finally:
        first.close()

    replay = make_track(spec)
    try:
        observation, reset_info = replay.reset(seed=8_371_901)
        np.testing.assert_array_equal(reset_info["true_state"], trace.initial_state)
        for record in trace.steps:
            observation_before = np.asarray(observation).copy()
            observation, reward, terminated, truncated, info = replay.step(record.action_sent)
            np.testing.assert_array_equal(observation_before, record.environment_observation)
            np.testing.assert_array_equal(observation, record.next_observation)
            np.testing.assert_array_equal(info["true_state"], record.state_after)
            assert reward == pytest.approx(record.reward, rel=0, abs=1e-12)
            assert float(info["native_reward"]) == pytest.approx(record.native_reward, rel=0, abs=1e-12)
            assert bool(terminated) == record.terminated
            assert bool(truncated) == record.truncated
            assert bool(info["failure"]) == record.failure
            assert info.get("failure_reason") == record.failure_reason
            assert _rng_state_digest(replay) == record.environment_rng_state_after_sha256
            if terminated or truncated:
                break
    finally:
        replay.close()

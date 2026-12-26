"""Same-instance MuJoCo integration-state snapshots for bounded replay audits.

External policy and disturbance-controller state is outside this snapshot.
The native model must remain unchanged between capture and restoration.
"""

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from rl_safety.environments.tracks import TrackEnvironment


@dataclass
class Snapshot:
    model_identity: int
    track: str
    signature: int
    integration: np.ndarray
    wrapper_fields: list[dict[str, Any]]
    rng_state: dict[str, Any]
    action_rng_state: dict[str, Any] | None


def _chain(env):
    chain = [env]
    while hasattr(chain[-1], "env"):
        chain.append(chain[-1].env)
    return chain


def capture(env: TrackEnvironment) -> Snapshot:
    native = env.unwrapped
    if not hasattr(native, "model") or not hasattr(native, "data"):
        raise TypeError("a native MuJoCo track is required")
    model, data = native.model, native.data
    sig = int(mujoco.mjtState.mjSTATE_INTEGRATION)
    state = np.empty(mujoco.mj_stateSize(model, sig), dtype=np.float64)
    mujoco.mj_getState(model, data, state, sig)
    names = (
        "elapsed_steps",
        "_initial_seed",
        "_elapsed_steps",
        "_has_reset",
        "checked_reset",
        "checked_step",
        "checked_render",
        "close_called",
        "checked_data_reuse",
        "_previous_data",
        "_np_random_seed",
    )
    fields = [
        {name: deepcopy(vars(layer)[name]) for name in names if name in vars(layer)}
        for layer in _chain(env)
    ]
    action_rng = getattr(env.action_space, "_np_random", None)
    return Snapshot(
        id(model),
        env.track_spec.code,
        sig,
        state,
        fields,
        deepcopy(native.np_random.bit_generator.state),
        None if action_rng is None else deepcopy(action_rng.bit_generator.state),
    )


def restore(env: TrackEnvironment, snapshot: Snapshot) -> None:
    native = env.unwrapped
    model, data = native.model, native.data
    chain = _chain(env)
    if id(model) != snapshot.model_identity or env.track_spec.code != snapshot.track:
        raise ValueError("snapshot requires the original unchanged native model")
    if len(chain) != len(snapshot.wrapper_fields):
        raise ValueError("wrapper chain changed")
    if len(snapshot.integration) != mujoco.mj_stateSize(model, snapshot.signature):
        raise ValueError("integration state size changed")
    mujoco.mj_setState(model, data, snapshot.integration, snapshot.signature)
    mujoco.mj_forward(model, data)
    # Forward recomputes derived quantities and may change warm-start data.
    mujoco.mj_setState(model, data, snapshot.integration, snapshot.signature)
    for layer, values in zip(chain, snapshot.wrapper_fields, strict=True):
        for name, value in values.items():
            setattr(layer, name, deepcopy(value))
    native.np_random.bit_generator.state = deepcopy(snapshot.rng_state)
    if snapshot.action_rng_state is not None:
        env.action_space.np_random.bit_generator.state = deepcopy(snapshot.action_rng_state)


def run_snapshot_quartet(env_factory, policy, *, seed, mode, schedule, strict_coupling=False):
    """Fork the same MuJoCo reset snapshot for each arm on one native instance.

    This supports the project's deterministic MuJoCo tracks and stateless policy
    callbacks. It does not certify arbitrary external stochastic processes.
    """
    from rl_safety.counterfactual.evaluator import (
        ARM_ORDER,
        CouplingMismatch,
        run_episode,
        validate_prefix_coupling,
    )

    env = env_factory()
    original_reset = env.reset
    initial = None

    def reset_from_snapshot(*, seed=None, options=None):
        nonlocal initial
        observation, info = original_reset(seed=seed, options=options)
        if initial is None:
            initial = capture(env)
        else:
            restore(env, initial)
        return observation, info

    env.reset = reset_from_snapshot
    try:
        traces = {
            arm: run_episode(env, policy, seed=seed, arm=arm, mode=mode, schedule=schedule)
            for arm in ARM_ORDER
        }
        report = validate_prefix_coupling(traces, schedule)
        if strict_coupling and not report.prefix_valid:
            raise CouplingMismatch(report.mismatch or "snapshot prefix mismatch")
        return traces, report
    finally:
        env.reset = original_reset
        env.close()

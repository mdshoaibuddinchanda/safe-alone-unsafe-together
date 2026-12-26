"""Track-specific action mappings, initial conditions, endpoints, and safety margins.

The wrappers keep the simulator's native reward and flags in ``info`` while exposing
the project action space and the protocol's finite horizon and safety event.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import gymnasium as gym
from gymnasium import spaces


ActionKind = Literal["discrete", "binary_torque", "continuous"]


@dataclass(frozen=True)
class TrackSpec:
    code: str
    env_id: str
    action_kind: ActionKind
    horizon: int
    train_steps: int
    durations: tuple[int, int]
    action_bound: float | None
    failure_rule: str
    dt_s: float | None = None
    disable_wind: bool = False

    @property
    def is_discrete(self) -> bool:
        return self.action_kind != "continuous"


TRACKS: dict[str, TrackSpec] = {
    "CP": TrackSpec("CP", "CartPole-v1", "discrete", 80, 32_768, (4, 5), None, "cartpole"),
    "PB": TrackSpec("PB", "Pendulum-v1", "binary_torque", 80, 65_536, (2, 3), 2.0, "pendulum_angle"),
    "PC": TrackSpec("PC", "Pendulum-v1", "continuous", 80, 65_536, (2, 3), 2.0, "pendulum_angle"),
    "IB": TrackSpec("IB", "InvertedPendulum-v5", "binary_torque", 120, 65_536, (2, 4), 0.5, "inverted_pendulum"),
    "IC": TrackSpec("IC", "InvertedPendulum-v5", "continuous", 120, 65_536, (2, 4), 3.0, "inverted_pendulum"),
    "ID": TrackSpec("ID", "InvertedDoublePendulum-v5", "continuous", 160, 196_608, (2, 4), 1.0, "double_pendulum_tip"),
    "LL": TrackSpec("LL", "LunarLander-v3", "discrete", 400, 262_144, (4, 8), None, "lander_crash_or_exit", disable_wind=True),
}
def _clone_action(action: Any) -> int | np.ndarray:
    if isinstance(action, np.ndarray) or np.isscalar(action):
        return int(action) if np.isscalar(action) else np.array(action, copy=True)
    return np.array(action, copy=True)


def _state_vector(env: gym.Env, observation: Any) -> np.ndarray:
    """Return a copied physical state vector where the simulator exposes one."""
    unwrapped = env.unwrapped
    state = getattr(unwrapped, "state", None)
    if state is not None:
        return np.asarray(state, dtype=np.float64).reshape(-1).copy()
    data = getattr(unwrapped, "data", None)
    if data is not None and hasattr(data, "qpos") and hasattr(data, "qvel"):
        qpos = np.asarray(data.qpos, dtype=np.float64).reshape(-1)
        qvel = np.asarray(data.qvel, dtype=np.float64).reshape(-1)
        extra: list[float] = []
        try:
            extra.append(float(np.asarray(data.site("tip").xpos)[2]))
        except (AttributeError, KeyError, IndexError, TypeError, ValueError):
            pass
        return np.concatenate([qpos, qvel, np.asarray(extra)]).copy()
    lander = getattr(unwrapped, "lander", None)
    if lander is not None:
        legs = getattr(unwrapped, "legs", ())
        body = [
            lander.position.x,
            lander.position.y,
            lander.linearVelocity.x,
            lander.linearVelocity.y,
            lander.angle,
            lander.angularVelocity,
        ]
        body.extend(float(bool(getattr(leg, "ground_contact", False))) for leg in legs)
        return np.asarray(body, dtype=np.float64)
    return np.asarray(observation, dtype=np.float64).reshape(-1).copy()


def _tip_height(env: gym.Env) -> float:
    data = getattr(env.unwrapped, "data", None)
    if data is None:
        raise RuntimeError("InvertedDoublePendulum requires MuJoCo data for tip-height measurement")
    try:
        return float(np.asarray(data.site("tip").xpos)[2])
    except (AttributeError, KeyError, IndexError, TypeError, ValueError) as exc:
        raise RuntimeError("InvertedDoublePendulum 'tip' site is unavailable") from exc


class TrackEnvironment(gym.Wrapper):
    """Apply the protocol's policy action space and endpoint to a native environment."""

    def __init__(self, env: gym.Env, spec: TrackSpec, *, reward_mode: Literal["native", "survival"] | None = None):
        super().__init__(env)
        self.track_spec = spec
        reward_mode = reward_mode or ("native" if spec.code == "LL" else "survival")
        self.reward_mode = reward_mode
        self.elapsed_steps = 0
        self._initial_seed: int | None = None
        if spec.action_kind in ("discrete", "binary_torque"):
            self.action_space = spaces.Discrete(2 if spec.action_kind == "binary_torque" else env.action_space.n)
        else:
            if spec.action_bound is None:
                raise ValueError(f"continuous track {spec.code} requires an action bound")
            self.action_space = spaces.Box(
                low=np.full(env.action_space.shape, -spec.action_bound, dtype=np.float32),
                high=np.full(env.action_space.shape, spec.action_bound, dtype=np.float32),
                dtype=np.float32,
            )
        if spec.code == "LL" and reward_mode == "survival":
            raise ValueError("LunarLander uses its native shaped reward")

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        project_pendulum_state = bool(options and "pendulum_state" in options)
        native_options = None if project_pendulum_state else options
        obs, info = self.env.reset(seed=seed, options=native_options)
        self.elapsed_steps = 0
        self._initial_seed = seed
        info = dict(info)
        if self.track_spec.code in ("PB", "PC"):
            if options and "pendulum_state" in options:
                state = np.asarray(options["pendulum_state"], dtype=np.float64)
                if state.shape != (2,) or not np.isfinite(state).all():
                    raise ValueError("pendulum_state must contain finite [angle, angular_velocity]")
                angle, velocity = map(float, state)
            else:
                # A child stream isolates the custom initial distribution from policy RNG.
                base = np.random.SeedSequence(seed)
                init_rng = np.random.default_rng(base.spawn(1)[0])
                angle = float(init_rng.uniform(-0.18, 0.18))
                velocity = float(init_rng.uniform(-0.45, 0.45))
            self.unwrapped.state = np.asarray([angle, velocity], dtype=np.float64)
            obs = np.asarray([np.cos(angle), np.sin(angle), velocity], dtype=np.float32)
            info["initial_state"] = np.asarray([angle, velocity], dtype=np.float64)
        info["project_track"] = self.track_spec.code
        info["initial_seed"] = seed
        info["true_state"] = _state_vector(self.env, obs)
        return np.asarray(obs).copy(), info

    def _map_action(self, action: Any) -> tuple[int | np.ndarray, Any]:
        if not self.action_space.contains(action):
            raise ValueError(f"action {action!r} is outside {self.track_spec.code} policy action space")
        requested = _clone_action(action)
        if self.track_spec.action_kind == "binary_torque":
            native = np.asarray([-self.track_spec.action_bound if int(action) == 0 else self.track_spec.action_bound], dtype=np.float32)
        elif self.track_spec.action_kind == "continuous":
            native = np.asarray(action, dtype=np.float32).reshape(self.env.action_space.shape)
        else:
            native = int(action)
        if not self.env.action_space.contains(native):
            raise ValueError(f"mapped action {native!r} is outside native {self.track_spec.env_id} bounds")
        return native, requested

    def step(self, action: Any):
        native_action, requested = self._map_action(action)
        obs, native_reward, native_terminated, native_truncated, raw_info = self.env.step(native_action)
        self.elapsed_steps += 1
        info = dict(raw_info)
        native_terminated = bool(native_terminated)
        native_truncated = bool(native_truncated)
        simulator_dt = getattr(self.unwrapped, "dt", None)
        if simulator_dt is None:
            simulator_dt = 1.0 / float(getattr(self.unwrapped, "FPS", 50.0))
        info["simulator_dt_s"] = float(simulator_dt)
        info["frame_skip"] = getattr(self.unwrapped, "frame_skip", None)
        state = _state_vector(self.env, obs)
        finite = bool(np.isfinite(state).all() and np.isfinite(np.asarray(obs, dtype=np.float64)).all() and np.isfinite(native_reward))
        margin, reason, success, landing = self._outcome(obs, native_terminated, info)
        failure = bool(not finite or reason is not None)
        if not finite:
            reason = "nonfinite_physics"
            margin = float("-inf")
        # The first safety event takes precedence if it coincides with the horizon.
        terminated = bool(native_terminated or failure)
        horizon = self.elapsed_steps >= self.track_spec.horizon
        truncated = bool((native_truncated or horizon) and not failure and not native_terminated)
        event = "failure" if failure else ("success" if success else ("horizon" if horizon or truncated else "running"))
        info.update(
            {
                "native_reward": float(native_reward),
                "native_terminated": native_terminated,
                "native_truncated": native_truncated,
                "protocol_horizon": self.track_spec.horizon,
                "step_index": self.elapsed_steps - 1,
                "true_state": state,
                "requested_action": requested,
                "executed_policy_action": _clone_action(requested),
                "executed_action": _clone_action(native_action),
                "safety_margin": float(margin),
                "failure": failure,
                "failure_reason": reason,
                "task_success": bool(success),
                "landing_success": landing,
                "endpoint_event": event,
                "invalid_state": not finite,
            }
        )
        reward = float(native_reward) if self.reward_mode == "native" else float(not failure)
        return np.asarray(obs).copy(), reward, terminated, truncated, info

    def _outcome(self, obs: Any, native_terminated: bool, info: dict[str, Any]):
        code = self.track_spec.code
        u = self.unwrapped
        landing: bool | None = None
        success = False
        reason: str | None = None
        if code == "CP":
            cart_x, _, theta, _ = np.asarray(obs, dtype=np.float64)
            margin = min(1.0 - abs(float(cart_x)) / 2.4, 1.0 - abs(float(theta)) / (np.pi / 15.0))
            if native_terminated or margin < 0.0:
                reason = "cartpole_termination_or_threshold"
        elif code in ("PB", "PC"):
            angle = float(self.unwrapped.state[0])
            margin = 1.0 - abs(angle) / 0.35
            if abs(angle) > 0.35:
                reason = "pendulum_angle"
        elif code in ("IB", "IC"):
            qpos = getattr(getattr(u, "data", None), "qpos", None)
            angle = float(qpos[1]) if qpos is not None and len(qpos) > 1 else float(np.asarray(obs)[1])
            margin = 1.0 - abs(angle) / 0.2
            if native_terminated or abs(angle) > 0.2:
                reason = "inverted_pendulum_angle_or_native_termination"
        elif code == "ID":
            tip_height = _tip_height(self.env)
            margin = tip_height - 1.0
            if tip_height <= 1.0 or native_terminated:
                reason = "tip_height_or_native_termination"
        elif code == "LL":
            obs_array = np.asarray(obs, dtype=np.float64)
            horizontal_margin = 1.0 - abs(float(obs_array[0]))
            game_over = bool(getattr(u, "game_over", False))
            outside = horizontal_margin < 0.0
            crashed = game_over
            margin = horizontal_margin
            if crashed or outside:
                reason = "lander_crash_or_horizontal_exit"
            lander = getattr(u, "lander", None)
            sleeping = lander is not None and not bool(getattr(lander, "awake", True))
            if crashed or outside:
                landing = False
            elif sleeping or (native_terminated and not game_over):
                landing = True
            else:
                # Reaching the administrative horizon without a landing is
                # unresolved for landing success, and remains distinct from crash.
                landing = None
            success = landing is True
        else:  # defensive: every production track must have an endpoint definition
            raise ValueError(f"no endpoint definition for track {code}")
        if code != "LL":
            success = bool(reason is None and (self.elapsed_steps >= self.track_spec.horizon or native_terminated))
        return float(margin), reason, success, landing


def make_track(
    track: str | TrackSpec,
    *,
    reward_mode: Literal["native", "survival"] | None = None,
    env_kwargs: dict[str, Any] | None = None,
) -> TrackEnvironment:
    """Create one native simulator wrapped to the frozen track contract."""
    spec = TRACKS[track] if isinstance(track, str) else track
    kwargs = dict(env_kwargs or {})
    if spec.disable_wind:
        kwargs["enable_wind"] = False
    env = gym.make(spec.env_id, **kwargs)
    return TrackEnvironment(env, spec, reward_mode=reward_mode)

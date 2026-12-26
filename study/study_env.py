"""Versioned native environments for the ten-week study. No historical files are modified."""
from dataclasses import replace
from pathlib import Path
import numpy as np
import gymnasium as gym
from rl_safety.environments.tracks import TRACKS, TrackEnvironment

NOISE_NAMESPACE = 61037
NOISE_RHO = 0.20

class ActuatorGain(gym.Wrapper):
    """One IID uniform actuator gain per environment step, held over MuJoCo substeps."""
    def __init__(self, env, *, rho=NOISE_RHO, fork_at=None, fork_tag=0):
        super().__init__(env)
        if not 0 <= rho < 1:
            raise ValueError("rho must be in [0,1)")
        self.rho, self.fork_at, self.fork_tag = rho, fork_at, fork_tag
        self.tick = 0
        self.shocks = self.alternative = None

    def reset(self, *, seed=None, options=None):
        if seed is None:
            raise ValueError("A reset seed is required for indexed actuator noise")
        self.shocks = np.random.default_rng(
            np.random.SeedSequence([int(seed), NOISE_NAMESPACE, 0])
        ).uniform(-1., 1., size=TRACKS["IB"].horizon)
        self.alternative = np.random.default_rng(
            np.random.SeedSequence([int(seed), NOISE_NAMESPACE, 1, int(self.fork_tag)])
        ).uniform(-1., 1., size=TRACKS["IB"].horizon)
        self.tick = 0
        return self.env.reset(seed=seed, options=options)

    def step(self, action):
        if self.shocks is None:
            raise RuntimeError("reset required")
        t = self.tick
        stream = self.alternative if self.fork_at is not None and t >= self.fork_at else self.shocks
        shock = float(stream[t])
        command = np.asarray(action, dtype=np.float64)
        before_clip = command * (1 + self.rho * shock)
        applied = np.clip(before_clip, self.action_space.low, self.action_space.high).astype(self.action_space.dtype)
        obs, reward, term, trunc, info = self.env.step(applied)
        self.tick += 1
        info = dict(info)
        info.update(actuator_shock=shock, actuator_gain=1+self.rho*shock,
                    actuator_command=command.copy(), actuator_applied=applied.copy(),
                    actuator_clipped=bool(np.any(before_clip < self.action_space.low) or np.any(before_clip > self.action_space.high)))
        return obs, reward, term, trunc, info

def make_env(track, *, fork_at=None, fork_tag=0, rho=NOISE_RHO):
    if track in ("LL0", "LLW"):
        spec = replace(TRACKS["LL"], disable_wind=(track == "LL0"))
        native = gym.make(spec.env_id, enable_wind=(track == "LLW"),
                          wind_power=15.0, turbulence_power=1.5)
    elif track == "IBN":
        spec = TRACKS["IB"]
        native = ActuatorGain(gym.make(spec.env_id), rho=rho, fork_at=fork_at, fork_tag=fork_tag)
    else:
        raise ValueError(track)
    return TrackEnvironment(native, spec)

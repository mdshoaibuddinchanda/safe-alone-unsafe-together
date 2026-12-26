"""Apply command hold, one-step raw-command lag, or observation freeze."""

from __future__ import annotations

from copy import deepcopy
from enum import Enum
from typing import Any

import numpy as np

from .schedule import EventSchedule, event_active


def _copy(value: Any) -> Any:
    return np.array(value, copy=True) if isinstance(value, np.ndarray) else deepcopy(value)


class DisturbanceMode(str, Enum):
    HOLD = "hold"
    LAG1 = "lag1"
    FREEZE_OBS = "freeze_obs"


class DisturbanceController:
    """Stateful adapter between deterministic policy outputs and environment actions."""

    def __init__(self, mode: DisturbanceMode | str, schedule: EventSchedule):
        self.mode = DisturbanceMode(mode)
        self.schedule = schedule
        self.reset(None)

    def reset(self, initial_observation: Any | None) -> None:
        self.previous_raw_action: Any | None = None
        self.previous_raw_action_step: int | None = None
        self.last_executed_action: Any | None = None
        self.last_executed_action_origin_step: int | None = None
        self.last_delivered_observation = _copy(initial_observation) if initial_observation is not None else None
        self.last_delivered_observation_step = 0
        self._frozen_observation: Any | None = None
        self._frozen_observation_origin_step: int | None = None
        self._current_step = 0
        self.current_action_age = 0
        self.current_observation_age = 0
        self.current_fault_mask = 0
        self._current_action_origin_step = 0

    def observation_for(self, step: int, observation: Any, *, include_a: bool, include_b: bool) -> tuple[Any, bool, bool]:
        if step < 0:
            raise ValueError("step must be nonnegative")
        self._current_step = int(step)
        a_active = include_a and event_active(step, self.schedule.onset_a, self.schedule.duration)
        b_active = include_b and event_active(step, self.schedule.onset_b, self.schedule.duration)
        self.current_fault_mask = int(a_active) | (int(b_active) << 1)
        if self.mode != DisturbanceMode.FREEZE_OBS or not (a_active or b_active):
            self._frozen_observation = None
            self._frozen_observation_origin_step = None
            self.current_observation_age = 0
            return _copy(observation), a_active, b_active
        if self._frozen_observation is None:
            source = self.last_delivered_observation if self.last_delivered_observation is not None else observation
            self._frozen_observation = _copy(source)
            self._frozen_observation_origin_step = self.last_delivered_observation_step
        origin = self._frozen_observation_origin_step
        self.current_observation_age = max(0, step - (step if origin is None else origin))
        return _copy(self._frozen_observation), a_active, b_active

    def action_for(self, raw_action: Any, *, a_active: bool, b_active: bool, step: int | None = None) -> Any:
        current_step = self._current_step if step is None else int(step)
        if current_step < 0:
            raise ValueError("step must be nonnegative")
        if not (a_active or b_active):
            self._current_action_origin_step = current_step
            self.current_action_age = 0
            return _copy(raw_action)
        if self.mode == DisturbanceMode.HOLD:
            # The frozen manifest onsets occur after the first transition. For a
            # custom onset at step zero, use the current command and record the lack
            # of an earlier executed command rather than inventing an action.
            if self.last_executed_action is None or self.last_executed_action_origin_step is None:
                self._current_action_origin_step = current_step
                self.current_action_age = 0
                return _copy(raw_action)
            self._current_action_origin_step = self.last_executed_action_origin_step
            self.current_action_age = current_step - self.last_executed_action_origin_step
            return _copy(self.last_executed_action)
        if self.mode == DisturbanceMode.LAG1:
            if self.previous_raw_action is None or self.previous_raw_action_step is None:
                self._current_action_origin_step = current_step
                self.current_action_age = 0
                return _copy(raw_action)
            self._current_action_origin_step = self.previous_raw_action_step
            self.current_action_age = current_step - self.previous_raw_action_step
            return _copy(self.previous_raw_action)
        self._current_action_origin_step = current_step
        self.current_action_age = 0
        return _copy(raw_action)

    def after_step(
        self,
        raw_action: Any,
        action_sent: Any,
        delivered_observation: Any,
        info: dict[str, Any],
        *,
        a_active: bool,
        b_active: bool,
        step: int | None = None,
    ) -> None:
        current_step = self._current_step if step is None else int(step)
        if current_step < 0:
            raise ValueError("step must be nonnegative")
        self.previous_raw_action = _copy(raw_action)
        self.previous_raw_action_step = current_step
        # TrackEnvironment records the controller-space command that actually reached
        # its action mapper separately from the native simulator action.
        executed = info.get("executed_policy_action", action_sent)
        self.last_executed_action = _copy(executed)
        self.last_executed_action_origin_step = self._current_action_origin_step
        if self.mode != DisturbanceMode.FREEZE_OBS or not (a_active or b_active):
            # At transition t the controller has received delivered_observation o_t.
            # next_observation o_(t+1) may be blocked if the outage begins next tick.
            self.last_delivered_observation = _copy(delivered_observation)
            self.last_delivered_observation_step = current_step
            self._frozen_observation = None
            self._frozen_observation_origin_step = None
        self._current_step = current_step + 1

"""Half-open, step-indexed disturbance schedule primitives."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


Band = Literal["near", "far"]
Anchor = Literal["A", "B"]


def event_active(step: int, onset: int | None, duration: int) -> bool:
    """Whether an event is active at zero-based transition ``step``.

    Events occupy ``[onset, onset + duration)``. A missing onset means no event.
    """
    if step < 0 or duration < 0:
        raise ValueError("step and duration must be non-negative")
    return onset is not None and onset <= step < onset + duration


@dataclass(frozen=True)
class EventSchedule:
    onset_a: int
    onset_b: int
    duration: int
    horizon: int
    gap: int
    anchor: Anchor
    band: Band

    def __post_init__(self) -> None:
        if self.duration <= 0 or self.horizon <= 0:
            raise ValueError("duration and horizon must be positive")
        if self.onset_a < 0 or self.onset_b < 0:
            raise ValueError("event onsets must be non-negative")
        if self.gap < 0:
            raise ValueError("gap must be non-negative")
        if self.onset_a + self.duration > self.onset_b:
            raise ValueError("A and B events must be non-overlapping and ordered")
        if self.onset_b + self.duration > self.horizon:
            raise ValueError("B event must fit fully within the episode horizon")
        if self.anchor not in ("A", "B") or self.band not in ("near", "far"):
            raise ValueError("anchor must be A/B and band must be near/far")
        if self.onset_b - (self.onset_a + self.duration) != self.gap:
            raise ValueError("gap must count uninterrupted control steps between half-open events")

    @classmethod
    def from_anchor(
        cls,
        *,
        anchor: Anchor,
        fixed_onset: int,
        gap: int,
        duration: int,
        horizon: int,
        band: Band,
    ) -> "EventSchedule":
        if anchor == "A":
            onset_a = fixed_onset
            onset_b = onset_a + duration + gap
        elif anchor == "B":
            onset_b = fixed_onset
            onset_a = onset_b - duration - gap
        else:
            raise ValueError(f"unsupported anchor: {anchor}")
        return cls(onset_a, onset_b, duration, horizon, gap, anchor, band)

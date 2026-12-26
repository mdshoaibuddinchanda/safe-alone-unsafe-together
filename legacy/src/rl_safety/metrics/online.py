"""Constant-memory running summaries for validated, finite scalar values."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass
class RunningMoments:
    n: int = 0
    mean: float = 0.0
    m2: float = 0.0
    minimum: float = math.inf
    maximum: float = -math.inf

    def update(self, value: float) -> None:
        x = float(value)
        if not math.isfinite(x):
            raise ValueError("running moments accept finite values only")
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (x - self.mean)
        self.minimum = min(self.minimum, x)
        self.maximum = max(self.maximum, x)

    def merge(self, other: "RunningMoments") -> None:
        if other.n == 0:
            return
        if self.n == 0:
            self.n, self.mean, self.m2 = other.n, other.mean, other.m2
            self.minimum, self.maximum = other.minimum, other.maximum
            return
        delta = other.mean - self.mean
        total = self.n + other.n
        self.m2 += other.m2 + delta * delta * self.n * other.n / total
        self.mean += delta * other.n / total
        self.n = total
        self.minimum = min(self.minimum, other.minimum)
        self.maximum = max(self.maximum, other.maximum)

    @property
    def sample_variance(self) -> float | None:
        return self.m2 / (self.n - 1) if self.n > 1 else None

    @property
    def sample_sd(self) -> float | None:
        variance = self.sample_variance
        return math.sqrt(max(0.0, variance)) if variance is not None else None


class PatternCounter:
    """Incremental 16-pattern counter; retains no per-quartet outcome rows."""

    def __init__(self) -> None:
        self.counts = np.zeros(16, dtype=np.int64)

    def update(self, outcomes: np.ndarray) -> None:
        x = np.asarray(outcomes)
        if x.ndim != 2 or x.shape[1] != 4 or not np.isin(x, (0, 1, False, True)).all():
            raise ValueError("expected [quartet,4] binary outcomes ordered [clean,A,B,both]")
        codes = x.astype(np.uint8) @ np.asarray([8, 4, 2, 1], dtype=np.uint8)
        self.counts += np.bincount(codes, minlength=16).astype(np.int64)

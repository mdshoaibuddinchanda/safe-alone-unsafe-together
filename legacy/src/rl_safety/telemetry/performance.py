"""Small deterministic helpers for retained execution telemetry."""
from __future__ import annotations

import gzip
import json
from typing import Any


def resource_trace_sizes(samples: list[dict[str, Any]]) -> tuple[int, int, float]:
    """Return canonical uncompressed bytes, deterministic gzip bytes, and ratio."""
    if not samples:
        raise ValueError("at least one retained resource sample is required")
    encoded = json.dumps(samples, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    compressed = gzip.compress(encoded, mtime=0)
    return len(encoded), len(compressed), len(encoded) / len(compressed)


def simulation_rate(steps: int, elapsed_s: float) -> float:
    if steps < 0 or elapsed_s <= 0:
        raise ValueError("steps must be nonnegative and elapsed_s must be positive")
    return steps / elapsed_s

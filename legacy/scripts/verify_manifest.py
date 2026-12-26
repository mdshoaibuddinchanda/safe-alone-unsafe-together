"""Verify the frozen training manifest and preserved source hashes."""

from __future__ import annotations

from pathlib import Path

from rl_safety.scheduling.manifest import verify_baseline, verify_existing_training_csv

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    counts = verify_baseline()
    verify_existing_training_csv(ROOT / "manifest" / "training.csv")
    print(f"PASS frozen baseline: {counts}")


if __name__ == "__main__":
    main()

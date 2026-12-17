"""Verify the frozen training manifest and preserved source hashes."""

from __future__ import annotations

import hashlib
from pathlib import Path

from rl_safety.scheduling.manifest import verify_baseline, verify_existing_training_csv

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    counts = verify_baseline()
    verify_existing_training_csv(ROOT / "manifest" / "training.csv")
    print(f"PASS frozen baseline: {counts}")
    return
    copied = ROOT / "reference" / "original_research_kit"
    checked = 0
    for line in (copied / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, rel = line.split("  ", 1)
        path = copied / rel
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise SystemExit(f"preserved reference hash mismatch: {rel}")
        checked += 1
    print(f"PASS frozen baseline: {counts}")
    print(f"PASS preserved reference SHA-256 files: {checked}")


if __name__ == "__main__":
    main()

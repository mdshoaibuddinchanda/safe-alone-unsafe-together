"""Compute descriptive four-arm risks and coupling bounds from count tables."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

PATTERNS = [f"{i:04b}" for i in range(16)]


def summarize(counts):
    n = sum(counts)
    if n <= 0:
        raise ValueError("positive denominator required")
    marginals = [
        sum(c for c, bits in zip(counts, PATTERNS, strict=True) if bits[j] == "1") / n
        for j in range(4)
    ]
    p00, p10, p01, p11 = marginals
    eligible = sum(c for c, bits in zip(counts, PATTERNS, strict=True) if bits[:3] == "000")
    return {
        "n": n,
        "marginals": marginals,
        "joint": counts[1] / n,
        "joint_count": counts[1],
        "eligible": eligible,
        "conditional_joint": counts[1] / eligible if eligible else None,
        "signed": p11 - p10 - p01 + p00,
        "prevented": sum(
            c
            for c, b in zip(counts, PATTERNS, strict=True)
            if b[0] == b[3] == "0" and "1" in b[1:3]
        )
        / n,
        "lower": max(0.0, p11 - p00 - p10 - p01),
        "upper": min(p11, 1 - p00, 1 - p10, 1 - p01),
        "patterns": counts,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--counts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    grouped = defaultdict(list)
    with args.counts.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["mode"] != "hold" or (row["track"], row["duration"]) not in {
                ("IB", "4"),
                ("LL", "8"),
            }:
                continue
            key = (
                row["track"],
                "selected" if row["selected"].lower() == "true" else "unselected",
                row["band"],
            )
            grouped[key].append([int(row["pattern_" + p]) for p in PATTERNS])
    output = {}
    for key, cells in sorted(grouped.items()):
        pooled = summarize([sum(c[i] for c in cells) for i in range(16)])
        # Conditional on each recorded policy/schedule cell, then weight by its denominator.
        total = pooled["n"]
        bounds = [
            (sum(summarize(c)[side] * sum(c) for c in cells) / total) for side in ("lower", "upper")
        ]
        output["/".join(key)] = dict(pooled, cell_weighted_bounds=bounds)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

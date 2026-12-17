"""Descriptive group-level associations of spacing contrasts."""

import csv
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "reports/research_redesign"


def main():
    with (OUT / "SPACING_MECHANISM.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    result = []
    for track in ("all", *sorted({r["track"] for r in rows})):
        group = [r for r in rows if track == "all" or r["track"] == track]
        for variable in ("deviation_difference", "margin_difference"):
            pairs = [
                (float(r[variable]), float(r["joint_difference"])) for r in group if r[variable]
            ]
            a = np.array(pairs)
            corr = (
                float(np.corrcoef(a.T)[0, 1]) if len(a) > 1 and np.all(a.std(axis=0) > 0) else None
            )
            result.append(
                dict(
                    track=track,
                    variable=variable,
                    adjustment="none",
                    groups=len(a),
                    correlation=corr,
                )
            )
            if track == "all" and len(a) > 1:
                labels = [r["track"] for r in group if r[variable]]
                residual = a.copy()
                for label in set(labels):
                    mask = np.array(labels) == label
                    residual[mask] -= residual[mask].mean(axis=0)
                corr = (
                    float(np.corrcoef(residual.T)[0, 1])
                    if np.all(residual.std(axis=0) > 0)
                    else None
                )
                result.append(
                    dict(
                        track=track,
                        variable=variable,
                        adjustment="within_track",
                        groups=len(a),
                        correlation=corr,
                    )
                )
    (OUT / "MECHANISM_ASSOCIATIONS.json").write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()

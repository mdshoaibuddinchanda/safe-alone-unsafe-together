"""Audit held-out predictions and calculate paired descriptive loss differences."""

import csv
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs/research_redesign"
OUT = ROOT / "reports/research_redesign"
FAMILY = {
    "CP": "cartpole",
    "PB": "pendulum",
    "PC": "pendulum",
    "IB": "inverted_pendulum",
    "IC": "inverted_pendulum",
    "ID": "double_inverted_pendulum",
    "LL": "lunar_lander",
}


def write(name, rows):
    with (OUT / name).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    d = pq.read_table(
        DATA / "landmarks.parquet",
        columns=["task", "index", "rep", "track", "algorithm", "phase", "prefix_alive", "joint"],
    ).to_pydict()
    selected = json.loads(
        (ROOT / "reports/HYPERPARAMETER_SELECTION.json").read_text(encoding="utf8")
    )["selection_by_cell"]
    chosen = np.array(
        [
            selected[t + "::" + alg]["selected_candidate"] == phase[-1]
            for t, alg, phase in zip(d["track"], d["algorithm"], d["phase"])
        ]
    )
    tables = [
        pq.read_table(DATA / f).to_pydict()
        for f in (
            "oof_predictions.parquet",
            "STATE_oof_predictions.parquet",
            "ABLATION_oof_predictions.parquet",
        )
    ]
    a, b, c = tables
    if any(
        a[k] != other[k]
        for other in (b, c)
        for k in ("population", "scheme", "task", "row_id", "index", "outcome")
    ):
        raise ValueError("Prediction files are misaligned")
    all_rows, selected_scores = [], []
    rng = np.random.default_rng(664211)
    for pop in ("scheduled", "landmark_alive"):
        di = np.flatnonzero(
            np.ones(len(d["joint"]), dtype=bool)
            if pop == "scheduled"
            else np.array(d["prefix_alive"], dtype=bool)
        )
        for scheme in ("rep", "family"):
            ix = np.flatnonzero(
                (np.array(a["population"]) == pop) & (np.array(a["scheme"]) == scheme)
            )
            if list(np.array(d["task"])[di]) != list(np.array(a["task"])[ix]):
                raise ValueError("Landmark alignment failed")
            y = np.array(d["joint"])[di]
            groups = {
                "rep": np.array(d["rep"])[di],
                "track": np.array(d["track"])[di],
                "algorithm": np.array(d["algorithm"])[di],
                "family": np.array([FAMILY[t] for t in np.array(d["track"])[di]]),
            }
            from redesign_models import scores

            for source in (a, b, c):
                for model in (
                    k
                    for k in source
                    if k
                    not in (
                        "population",
                        "scheme",
                        "task",
                        "row_id",
                        "index",
                        "rep",
                        "track",
                        "outcome",
                    )
                ):
                    mask = chosen[di]
                    selected_scores.append(
                        dict(
                            population=pop,
                            scheme=scheme,
                            model=model,
                            selection="selected_on_full_development_data",
                            **scores(y[mask], np.array(source[model])[ix][mask]),
                        )
                    )
            for base, candidate in (
                ("schedule_competence", "recovery"),
                ("schedule_state_critic", "schedule_state_critic_recovery"),
                ("schedule_state_critic_exposure", "schedule_state_critic_recovery"),
                ("schedule_spline", "schedule_spline_recovery"),
                ("schedule_margin", "recovery"),
                ("schedule_deviation", "recovery"),
            ):
                source = next(t for t in tables if base in t)
                target = next(t for t in tables if candidate in t)
                p, q = (
                    np.clip(np.array(source[base])[ix], 1e-12, 1 - 1e-12),
                    np.clip(np.array(target[candidate])[ix], 1e-12, 1 - 1e-12),
                )
                gain = (p - y) ** 2 - (q - y) ** 2
                for dimension, g in {"all": np.zeros(len(y), dtype=int), **groups}.items():
                    for level in sorted(set(g)):
                        mask = g == level
                        all_rows.append(
                            dict(
                                population=pop,
                                scheme=scheme,
                                baseline=base,
                                candidate=candidate,
                                grouping=dimension,
                                level=str(level),
                                n=int(mask.sum()),
                                events=int(y[mask].sum()),
                                brier_gain=float(gain[mask].mean()),
                                log_loss_gain=float(
                                    np.mean(
                                        (
                                            -y[mask] * np.log(p[mask])
                                            - (1 - y[mask]) * np.log1p(-p[mask])
                                        )
                                        - (
                                            -y[mask] * np.log(q[mask])
                                            - (1 - y[mask]) * np.log1p(-q[mask])
                                        )
                                    )
                                ),
                                bootstrap_low=None,
                                bootstrap_high=None,
                            )
                        )
                for omitted in sorted(set(groups["family"])):
                    mask = groups["family"] != omitted
                    all_rows.append(
                        dict(
                            population=pop,
                            scheme=scheme,
                            baseline=base,
                            candidate=candidate,
                            grouping="omit_family_from_pooled_scores",
                            level=str(omitted),
                            n=int(mask.sum()),
                            events=int(y[mask].sum()),
                            brier_gain=float(gain[mask].mean()),
                            log_loss_gain=None,
                            bootstrap_low=None,
                            bootstrap_high=None,
                        )
                    )
                blocks = groups[scheme]
                levels = sorted(set(blocks))
                means = np.array([gain[blocks == k].mean() for k in levels])
                samples = rng.choice(means, size=(10000, len(means)), replace=True).mean(axis=1)
                all_rows.append(
                    dict(
                        population=pop,
                        scheme=scheme,
                        baseline=base,
                        candidate=candidate,
                        grouping="equal_block_bootstrap",
                        level="descriptive",
                        n=len(y),
                        events=int(y.sum()),
                        brier_gain=float(means.mean()),
                        log_loss_gain=None,
                        bootstrap_low=float(np.quantile(samples, 0.025)),
                        bootstrap_high=float(np.quantile(samples, 0.975)),
                    )
                )
    write("PAIRED_SCORE_AUDIT.csv", all_rows)
    write("SELECTED_MODEL_SCORES.csv", selected_scores)


if __name__ == "__main__":
    main()

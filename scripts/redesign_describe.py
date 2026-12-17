"""Descriptive heterogeneity, exposure and paired schedule contrasts."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "outputs/calibration/cal-20261214-215728-0e6f8da-9b21d202"
DATA = ROOT / "outputs/research_redesign"
OUT = ROOT / "reports/research_redesign"


def write(name, rows):
    with (OUT / name).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = pq.read_table(DATA / "landmarks.parquet").to_pydict()
    n = len(d["joint"])
    exposure = {}
    for p in (RUN / "evaluation").rglob("quartets.jsonl"):
        for line in p.read_text(encoding="utf8").splitlines():
            r = json.loads(line)
            s = r["schedule"]
            length = r["trace_length_by_arm"]["11"]
            exposure[
                (r["task"]["id"], s["mode"], s["duration"], s["anchor"], s["index"], s["band"])
            ] = (
                max(0, min(length, s["onset_B"] + s["duration"]) - s["onset_B"]),
                bool(r["paired_metrics"]["both_fully_applied"]),
            )
    groups, pairs, marg = defaultdict(list), defaultdict(dict), defaultdict(list)
    for i in range(n):
        key = tuple(d[k][i] for k in ("task", "mode", "duration", "anchor", "index"))
        pairs[key][d["band"][i]] = i
        group = tuple(
            d[k][i]
            for k in ("track", "algorithm", "phase", "rep", "mode", "duration", "anchor", "band")
        )
        groups[group].append(i)
        marg[(d["track"][i], d["band"][i])].append(i)
    rows = []
    for k, ix in sorted(groups.items()):
        counts = np.bincount(np.array(d["pattern"])[ix], minlength=16)
        ex = [
            exposure[
                tuple(d[t][i] for t in ("task", "mode", "duration", "anchor", "index", "band"))
            ]
            for i in ix
        ]
        eligible = sum(int(d["pattern"][i] in (0, 1)) for i in ix)
        rows.append(
            dict(
                zip(("track", "algorithm", "phase", "rep", "mode", "duration", "anchor", "band"), k)
            )
            | dict(
                n=len(ix),
                eligible=eligible,
                joint=int(counts[1]),
                conditional_joint=counts[1] / eligible if eligible else None,
                reached=sum(d["reached"][i] for i in ix),
                b_steps=sum(v[0] for v in ex),
                fully_exposed=sum(v[1] for v in ex),
                **{f"pattern_{j:04b}": int(counts[j]) for j in range(16)},
            )
        )
    write("CONDITION_PATTERNS.csv", rows)
    pair_rows = []
    for key, pair in sorted(pairs.items()):
        if set(pair) != {"near", "far"}:
            raise ValueError("Unmatched schedule bands")
        a, b = pair["near"], pair["far"]
        pair_rows.append(
            dict(
                track=d["track"][a],
                algorithm=d["algorithm"][a],
                phase=d["phase"][a],
                rep=d["rep"][a],
                mode=d["mode"][a],
                duration=d["duration"][a],
                anchor=d["anchor"][a],
                index=d["index"][a],
                near_joint=d["joint"][a],
                far_joint=d["joint"][b],
                difference=d["joint"][b] - d["joint"][a],
                both_difference=d["both"][b] - d["both"][a],
                near_reached=d["reached"][a],
                far_reached=d["reached"][b],
            )
        )
    write("PAIRED_SPACING.csv", pair_rows)
    summaries = []
    for track in sorted(set(d["track"])):
        for anchor in ("A", "B", "all"):
            p = [
                r
                for r in pair_rows
                if r["track"] == track and (anchor == "all" or r["anchor"] == anchor)
            ]
            summaries.append(
                dict(
                    track=track,
                    anchor=anchor,
                    pairs=len(p),
                    near_joint=sum(r["near_joint"] for r in p),
                    far_joint=sum(r["far_joint"] for r in p),
                    far_minus_near_pp=100 * np.mean([r["difference"] for r in p]),
                    combined_failure_delta_pp=100 * np.mean([r["both_difference"] for r in p]),
                    near_reach=np.mean([r["near_reached"] for r in p]),
                    far_reach=np.mean([r["far_reached"] for r in p]),
                )
            )
    write("SPACING_SUMMARY.csv", summaries)
    controls = {}
    for p in (RUN / "evaluation").rglob("controls.jsonl"):
        for line in p.read_text(encoding="utf8").splitlines():
            r = json.loads(line)
            s = r["schedule"]
            controls[(r["task"]["id"], s["mode"], s["base_duration"], s["index"])] = int(
                r["outcome"]
            )
    control_groups = defaultdict(list)
    for key, pair in pairs.items():
        task, mode, duration, anchor, index = key
        if anchor != "A":
            continue
        if (task, mode, duration, index) not in controls:
            raise ValueError("Missing contiguous control")
        a, b = pair["near"], pair["far"]
        control_groups[(d["track"][a], d["algorithm"][a], d["phase"][a], mode, duration)].append(
            (controls[(task, mode, duration, index)], d["both"][a], d["both"][b])
        )
    cr = []
    for key, values in sorted(control_groups.items()):
        x = np.array(values)
        cr.append(
            dict(zip(("track", "algorithm", "phase", "mode", "duration"), key))
            | dict(
                n=len(x),
                control_risk=float(x[:, 0].mean()),
                near_risk=float(x[:, 1].mean()),
                far_risk=float(x[:, 2].mean()),
                near_minus_control=float((x[:, 1] - x[:, 0]).mean()),
                far_minus_control=float((x[:, 2] - x[:, 0]).mean()),
            )
        )
    write("CONTIGUOUS_CONTROLS.csv", cr)
    summary = dict(
        quartets=n,
        pairs=len(pair_rows),
        controls=len(controls),
        joint=sum(d["joint"]),
        reached=sum(d["reached"]),
        prefix_alive=sum(d["prefix_alive"]),
        missing_pre_b=n - sum(d["pre_b_observed"]),
        pattern_counts=np.bincount(d["pattern"], minlength=16).tolist(),
        near=sum(r["near_joint"] for r in pair_rows),
        far=sum(r["far_joint"] for r in pair_rows),
    )
    (OUT / "DATA_SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    # Full-data normalization is descriptive only and never used in held-out fits.
    from redesign_models import load, normalized_deviation

    features = load()
    dev = normalized_deviation(features, np.ones(n, dtype=bool))[0]
    variables = {
        "pre_b_deviation": dev,
        "pre_a_margin": np.asarray(features["margin_a"], dtype=float),
        "pre_b_margin": np.asarray(features["margin_b"], dtype=float),
        "clean_pre_b_margin": np.asarray(features["clean_margin_b"], dtype=float),
        "training_late_return": features["late_return"],
    }
    mechanism = defaultdict(list)
    for pair in pairs.values():
        a, b = pair["near"], pair["far"]
        key = tuple(d[k][a] for k in ("track", "algorithm", "mode", "duration", "anchor"))
        mechanism[key].append((a, b))
    mrows = []
    for key, ix in sorted(mechanism.items()):
        near, far = np.asarray(ix).T
        complete = np.isfinite(dev[near]) & np.isfinite(dev[far])
        margin = np.asarray(features["margin_b"], dtype=float)
        mvalid = np.isfinite(margin[near]) & np.isfinite(margin[far])
        mrows.append(
            dict(zip(("track", "algorithm", "mode", "duration", "anchor"), key))
            | dict(
                pairs=len(near),
                matched_deviation_pairs=int(complete.sum()),
                joint_difference=float(
                    np.mean(np.array(d["joint"])[far] - np.array(d["joint"])[near])
                ),
                combined_difference=float(
                    np.mean(np.array(d["both"])[far] - np.array(d["both"])[near])
                ),
                deviation_difference=float(np.mean(dev[far][complete] - dev[near][complete]))
                if complete.any()
                else None,
                margin_difference=float(np.mean(margin[far][mvalid] - margin[near][mvalid]))
                if mvalid.any()
                else None,
                matched_margin_pairs=int(mvalid.sum()),
            )
        )
    write("SPACING_MECHANISM.csv", mrows)
    bins = []
    for track in sorted(set(d["track"])):
        for name, values in variables.items():
            valid = (
                (np.array(d["track"]) == track) & np.array(d["prefix_alive"]) & np.isfinite(values)
            )
            if not valid.any():
                continue
            edges = np.unique(np.quantile(values[valid], [0, 0.2, 0.4, 0.6, 0.8, 1]))
            labels = np.searchsorted(edges[1:-1], values, side="right")
            for j in range(max(1, len(edges) - 1)):
                ix = np.flatnonzero(valid & (labels == j))
                if len(ix):
                    bins.append(
                        dict(
                            track=track,
                            variable=name,
                            bin=j,
                            low=float(edges[j]),
                            high=float(edges[min(j + 1, len(edges) - 1)]),
                            n=len(ix),
                            joint=int(np.array(d["joint"])[ix].sum()),
                            risk=float(np.array(d["joint"])[ix].mean()),
                            combined_risk=float(np.array(d["both"])[ix].mean()),
                        )
                    )
    write("DESCRIPTIVE_FEATURE_BINS.csv", bins)
    print(summary)


if __name__ == "__main__":
    main()

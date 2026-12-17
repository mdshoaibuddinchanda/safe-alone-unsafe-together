"""Cross-fitted exploratory prediction from pre-B landmarks; no policy training."""

import os

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import csv
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs/research_redesign"
OUT = ROOT / "reports/research_redesign"
RUN = ROOT / "outputs/calibration/cal-20261214-215728-0e6f8da-9b21d202"
FAMILY = {
    "CP": "cartpole",
    "PB": "pendulum",
    "PC": "pendulum",
    "IB": "inverted_pendulum",
    "IC": "inverted_pendulum",
    "ID": "double_inverted_pendulum",
    "LL": "lunar_lander",
}
EXTRA = os.environ.get("REDESIGN_EXTRA") == "1"
SECONDARY = os.environ.get("REDESIGN_SECONDARY") == "1"
ABLATION = os.environ.get("REDESIGN_ABLATION") == "1"
MODELS = (
    ("schedule_state_critic_exposure",)
    if ABLATION
    else (
        "schedule_competence",
        "schedule_deviation",
        "schedule_margin",
        "recovery",
        "schedule_state_critic",
        "schedule_state_critic_recovery",
        "schedule_spline",
        "schedule_spline_recovery",
    )
    if SECONDARY
    else (
        "state_critic",
        "schedule_state_critic",
        "schedule_state_critic_recovery",
        "schedule_spline",
        "schedule_spline_recovery",
    )
    if EXTRA
    else (
        "intensity",
        "spacing",
        "single_risk",
        "competence",
        "deviation",
        "margin",
        "schedule",
        "schedule_competence",
        "schedule_deviation",
        "schedule_margin",
        "recovery",
        "shuffled_recovery",
    )
)


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def load():
    d = pq.read_table(DATA / "landmarks.parquet").to_pydict()
    for k in d:
        if k not in ("delta", "clean_state"):
            d[k] = np.asarray(d[k], dtype=object if isinstance(d[k][0], str) else None)
    d["delta"] = np.asarray(d["delta"], dtype=float).reshape(-1, 5, 8)
    d["clean_state"] = np.asarray(d["clean_state"], dtype=float)
    comp = {}
    for p in RUN.glob("tune*/*/*/*/training_summary.json"):
        j = json.loads(p.read_text(encoding="utf8"))
        returns = np.asarray(j["episode_returns"], dtype=float)
        q = max(1, len(returns) // 5)
        t = j["task"]
        comp[t["id"]] = (
            float(returns[-q:].mean()),
            float(returns[-q:].mean() - returns[:q].mean()),
        )
    d["late_return"] = np.array([comp[k][0] for k in d["task"]])
    d["return_change"] = np.array([comp[k][1] for k in d["task"]])
    d["family"] = np.array([FAMILY[t] for t in d["track"]])
    return d


def normalized_deviation(d, train):
    # Fit coordinate scales only on training landmarks. Unseen tracks use
    # predeclared unit scales because their physical coordinates differ.
    scale = np.ones((len(train), 8))
    for track in set(d["track"]):
        fit = train & (d["track"] == track)
        use = d["track"] == track
        if not fit.any():
            continue
        x = d["clean_state"][fit]
        for j in range(8):
            v = x[:, j]
            v = v[np.isfinite(v)]
            if len(v) > 1:
                scale[use, j] = max(float(v.std(ddof=1)), 0.001)
    delta = d["delta"] / scale[:, None, :]
    count = np.isfinite(delta).sum(axis=2)
    rms = np.sqrt(
        np.divide(
            np.nansum(delta**2, axis=2), count, out=np.full(count.shape, np.nan), where=count > 0
        )
    )
    rms[np.arange(5)[None, :] >= d["gap"][:, None]] = np.nan
    mean = np.divide(
        np.nansum(rms, axis=1),
        np.isfinite(rms).sum(axis=1),
        out=np.full(len(rms), np.nan),
        where=np.isfinite(rms).sum(axis=1) > 0,
    )
    sustained = np.where(np.isfinite(rms).sum(axis=1) == 5, (rms <= 0.25).all(axis=1), np.nan)
    last_lag = np.maximum(0, np.isfinite(rms).sum(axis=1) - 1)
    return [rms[:, 0], mean, rms[:, 0] - rms[np.arange(len(rms)), last_lag], sustained]


def risk_features(d, train, rep):
    # Cross-fit the single-arm prevalence estimates for training rows by rep.
    keys = list(zip(d["track"], d["algorithm"], d["mode"], d["duration"]))
    result = np.zeros((len(train), 4))
    for excluded in [None, *sorted(set(rep[train]))]:
        fit = train if excluded is None else train & (rep != excluded)
        use = ~train if excluded is None else train & (rep == excluded)
        if not use.any():
            continue
        if not fit.any():
            fit = train
        values = np.column_stack([d[k] for k in ("clean", "a", "b")]).astype(float)
        prior = values[fit].mean(axis=0)
        sums, counts = {}, {}
        for i in np.flatnonzero(fit):
            k = keys[i]
            if k not in sums:
                sums[k], counts[k] = np.zeros(3), 0
            sums[k] += values[i]
            counts[k] += 1
        for i in np.flatnonzero(use):
            k = keys[i]
            p = (sums.get(k, np.zeros(3)) + 10 * prior) / (counts.get(k, 0) + 10)
            result[i] = [*p, (1 - p[0]) * (1 - p[1]) * (1 - p[2])]
    return list(result.T)


def design(d, train, model, dev, risks):
    cats = []
    nums = []
    state_features = False
    if model in ("intensity",):
        cats = ["mode"]
        nums = [d["duration"]]
    elif model == "spacing":
        nums = [d["gap"]]
    elif model == "single_risk":
        nums = risks
    elif model == "competence":
        cats = ["track", "algorithm"]
        nums = [d["late_return"], d["return_change"]]
    elif model == "deviation":
        nums = dev
    elif model in ("margin", "state_critic"):
        nums = [d["margin_a"], d["margin_b"], d["clean_margin_b"]]
        if model == "state_critic":
            cats = ["track", "algorithm"]
            state_features = True
    else:
        cats = ["track", "algorithm", "phase", "mode", "anchor", "band"]
        nums = [d[k] for k in ("duration", "gap", "onset_a", "onset_b", "horizon", "dt")]
        if model in ("schedule_competence", "recovery", "shuffled_recovery"):
            nums += [d["late_return"], d["return_change"]]
        if model in ("schedule_deviation", "recovery", "shuffled_recovery"):
            nums += dev
        if model in ("schedule_margin", "recovery", "shuffled_recovery"):
            nums += [d["margin_a"], d["margin_b"], d["clean_margin_b"]]
        if model in ("recovery", "shuffled_recovery"):
            nums += [d["a_exposure"], d["prefix_alive"].astype(float)]
        if model in (
            "schedule_state_critic",
            "schedule_state_critic_recovery",
            "schedule_state_critic_exposure",
        ):
            nums += [
                d["late_return"],
                d["return_change"],
                d["margin_a"],
                d["margin_b"],
                d["clean_margin_b"],
            ]
            state_features = True
        if model == "schedule_state_critic_exposure":
            nums += [d["a_exposure"], d["prefix_alive"].astype(float)]
        if model == "schedule_state_critic_recovery":
            nums += dev + [d["a_exposure"], d["prefix_alive"].astype(float)]
        if model in ("schedule_spline", "schedule_spline_recovery"):
            nums += [d["late_return"], d["return_change"]]
            for key in ("gap", "onset_a", "onset_b", "duration"):
                for knot in np.unique(np.quantile(d[key][train], [0.25, 0.5, 0.75])):
                    nums.append(np.maximum(d[key] - knot, 0))
            if model == "schedule_spline_recovery":
                nums += dev + [
                    d["margin_a"],
                    d["margin_b"],
                    d["clean_margin_b"],
                    d["a_exposure"],
                    d["prefix_alive"].astype(float),
                ]
    columns = [np.ones(len(train))]
    for k in cats:
        for level in sorted(set(d[k][train])):
            columns.append((d[k] == level).astype(float))
    for v in nums:
        a = np.asarray(v, dtype=float)
        valid = np.isfinite(a)
        observed = a[train & valid]
        med = float(np.median(observed)) if len(observed) else 0.0
        sd = float(np.std(observed)) if len(observed) else 1.0
        sd = max(sd, 1e-8)
        lower, upper = np.quantile(observed, [0.005, 0.995]) if len(observed) else (0.0, 0.0)
        bounded = np.clip(np.where(valid, a, med), lower, upper)
        columns.append(np.clip((bounded - med) / sd, -8, 8))
        if not valid[train].all():
            columns.append((~valid).astype(float))
    if state_features:
        state = d["clean_state"] + d["delta"][:, 0, :]
        for track in sorted(set(d["track"][train])):
            group = d["track"] == track
            for j in range(state.shape[1]):
                values = state[:, j]
                valid = group & np.isfinite(values)
                observed = values[train & valid]
                if len(observed) < 2:
                    continue
                low, high = np.quantile(observed, [0.005, 0.995])
                v = np.zeros(len(train))
                v[valid] = (np.clip(values[valid], low, high) - np.median(observed)) / max(
                    observed.std(), 1e-8
                )
                columns.append(np.clip(v, -8, 8))
                if (train & group & ~valid).any():
                    columns.append((group & ~valid).astype(float))
    return np.column_stack(columns)


def fit_predict(x, train, y, test):
    xt, yt = x[train], y[train].astype(float)

    def loss(w):
        z = xt @ w
        penalty = w.copy()
        penalty[0] = 0
        return (
            np.logaddexp(0, z).sum() - yt @ z + 5 * (penalty @ penalty),
            xt.T @ (expit(z) - yt) + 10 * penalty,
        )

    w = np.zeros(x.shape[1])
    w[0] = np.log((yt.sum() + 0.5) / (len(yt) - yt.sum() + 0.5))
    if len(np.unique(yt)) < 2:
        return np.full(test.sum(), (yt.sum() + 0.5) / (len(yt) + 1)), True
    opt = minimize(loss, w, jac=True, method="L-BFGS-B", options={"maxiter": 1000, "ftol": 1e-9})
    return expit(x[test] @ opt.x), bool(opt.success)


def scores(y, p):
    y = np.asarray(y, dtype=int)
    p = np.clip(p, 1e-12, 1 - 1e-12)
    pos, neg = int(y.sum()), int((1 - y).sum())
    auc = (rankdata(p)[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg) if pos and neg else None
    # Average precision at distinct score thresholds, including ties together.
    ix = np.argsort(-p, kind="stable")
    sy, sp = y[ix], p[ix]
    ends = np.r_[np.flatnonzero(np.diff(sp)), len(sp) - 1]
    tp = np.cumsum(sy)[ends]
    ap = float(np.sum(np.diff(np.r_[0, tp]) * tp / (ends + 1)) / pos) if pos else None
    return dict(
        n=len(y),
        events=pos,
        prevalence=float(y.mean()),
        brier=float(np.mean((p - y) ** 2)),
        log_loss=float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p))),
        roc_auc=auc,
        average_precision=ap,
        mean_prediction=float(p.mean()),
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = load()
    target = "both" if SECONDARY else "joint"
    n = len(d["joint"])
    results, predictions, calibration = [], [], []
    rng = np.random.default_rng(773122)
    for population in ("scheduled", "landmark_alive"):
        eligible = (
            np.ones(n, dtype=bool) if population == "scheduled" else d["prefix_alive"].astype(bool)
        )
        for scheme, group in (("rep", d["rep"]), ("family", d["family"])):
            oof = {m: np.full(n, np.nan) for m in MODELS}
            for held in sorted(set(group)):
                train, test = eligible & (group != held), eligible & (group == held)
                dev = normalized_deviation(d, train)
                risks = risk_features(d, train, d["rep"])
                for model in MODELS:
                    x = design(d, train, model, dev, risks)
                    y = d[target].copy()
                    if model == "shuffled_recovery":
                        for t, r in set(zip(d["track"][train], d["rep"][train])):
                            ix = np.flatnonzero(train & (d["track"] == t) & (d["rep"] == r))
                            y[ix] = rng.permutation(y[ix])
                    p, converged = fit_predict(x, train, y, test)
                    oof[model][test] = p
                    results.append(
                        dict(
                            population=population,
                            scheme=scheme,
                            model=model,
                            fold=str(held),
                            converged=converged,
                            **scores(d[target][test], p),
                        )
                    )
            for model, all_p in oof.items():
                y, p = d[target][eligible], all_p[eligible]
                results.append(
                    dict(
                        population=population,
                        scheme=scheme,
                        model=model,
                        fold="pooled",
                        converged=True,
                        **scores(y, p),
                    )
                )
                for lo, hi in zip(
                    (0, 0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5),
                    (0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.00001),
                ):
                    mask = (p >= lo) & (p < hi)
                    if mask.any():
                        calibration.append(
                            dict(
                                population=population,
                                scheme=scheme,
                                model=model,
                                lower=lo,
                                upper=hi,
                                n=int(mask.sum()),
                                predicted=float(p[mask].mean()),
                                observed=float(y[mask].mean()),
                            )
                        )
            for i in np.flatnonzero(eligible):
                predictions.append(
                    dict(
                        population=population,
                        scheme=scheme,
                        task=str(d["task"][i]),
                        row_id=int(i),
                        index=int(d["index"][i]),
                        rep=int(d["rep"][i]),
                        track=str(d["track"][i]),
                        outcome=int(d[target][i]),
                        **{m: float(oof[m][i]) for m in MODELS},
                    )
                )
            print(population, scheme, "complete", flush=True)
    prefix = "ABLATION_" if ABLATION else "COMBINED_" if SECONDARY else "STATE_" if EXTRA else ""
    write_csv(OUT / (prefix + "MODEL_SCORES.csv"), results)
    write_csv(OUT / (prefix + "CALIBRATION_BINS.csv"), calibration)
    import pyarrow as pa

    pq.write_table(
        pa.Table.from_pylist(predictions),
        DATA / (prefix + "oof_predictions.parquet"),
        compression="zstd",
    )


if __name__ == "__main__":
    main()

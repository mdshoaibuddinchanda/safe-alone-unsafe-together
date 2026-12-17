"""Final, grouped audit of shared physical recovery features."""

import os

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"

import csv
import json
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs/generalization_audit"
OUT = ROOT / "reports/generalization_audit"

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    auc,
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

FAMILY = {
    "CP": "cartpole",
    "PB": "pendulum",
    "PC": "pendulum",
    "IB": "inverted_pendulum",
    "IC": "inverted_pendulum",
    "ID": "double_inverted_pendulum",
    "LL": "lunar_lander",
}
# Engineering reference units, fixed before fitting. Roles are position,
# velocity, angle, angular velocity. Other coordinates are retained in RMS.
PHYS = {
    "CP": ([2.4, 3, np.pi / 15, 3], [0], [1], [2], [3]),
    "PB": ([0.35, 8], [], [], [0], [1]),
    "PC": ([0.35, 8], [], [], [0], [1]),
    "IB": ([2.4, 0.2, 3, 3], [0], [2], [1], [3]),
    "IC": ([2.4, 0.2, 3, 3], [0], [2], [1], [3]),
    "ID": ([2.4, 0.2, 0.2, 3, 3, 3, 1], [0], [3], [1, 2], [4, 5]),
    "LL": ([10, 15, 5, 5, np.pi, 5, 1, 1], [0, 1], [2, 3], [4], [5]),
}


def load():
    d = pq.read_table(ROOT / "outputs/research_redesign/landmarks.parquet").to_pydict()
    e = pq.read_table(DATA / "disturbance_end.parquet").to_pydict()
    for k in ("task", "mode", "duration", "anchor", "band", "index"):
        if d[k] != e[k]:
            raise ValueError("Disturbance-end snapshot alignment failed: " + k)
    for k in d:
        d[k] = np.asarray(d[k])
    d["delta"] = d["delta"].astype(float).reshape(-1, 5, 8)
    d["clean_state"] = d["clean_state"].astype(float)
    d["end"] = np.asarray(e["delta_end"], dtype=float)
    d["family"] = np.array([FAMILY[t] for t in d["track"]])
    return d


def features(d, alternate=False):
    n = len(d["track"])
    scales = np.ones((n, 8))
    roles = np.zeros((n, 4))
    current = d["clean_state"] + d["delta"][:, 0]
    for track, (scale, *indices) in PHYS.items():
        mask = d["track"] == track
        scale = np.array(scale, dtype=float)
        if alternate:
            scale = scale * np.array(
                [2 if i in indices[0] or i in indices[2] else 0.5 for i in range(len(scale))]
            )
        scales[mask, : len(scale)] = scale
        for j in indices[2]:
            current[mask, j] = (current[mask, j] + np.pi) % (2 * np.pi) - np.pi
        for j, ix in enumerate(indices):
            if ix:
                v = np.abs(current[mask][:, ix] / scale[ix])
                roles[mask, j] = np.max(v, axis=1)
            else:
                roles[mask, j] = np.nan
    scaled = d["delta"] / scales[:, None, :]

    def rms(x):
        count = np.isfinite(x).sum(axis=-1)
        return np.sqrt(
            np.divide(
                np.nansum(x * x, axis=-1), count, out=np.full(count.shape, np.nan), where=count > 0
            )
        )

    dev = rms(scaled)
    dev[np.arange(5)[None, :] >= d["gap"][:, None]] = np.nan
    end = rms(d["end"] / scales)
    dt = np.maximum(d["dt"].astype(float), 1e-8)
    gap = d["gap"].astype(float)
    velocity = (end - dev[:, 0]) / np.maximum(gap * dt, 1e-8)
    acceleration = np.where(gap >= 3, (dev[:, 0] - 2 * dev[:, 1] + dev[:, 2]) / dt**2, np.nan)
    local_velocity = np.where(gap >= 2, (dev[:, 1] - dev[:, 0]) / dt, np.nan)
    relative = dev[:, 0] / np.maximum(end, 0.001)
    margin = d["margin_b"].astype(float)
    ma = d["margin_a"].astype(float)
    state = np.column_stack([roles, margin])
    exposure = np.column_stack(
        [
            d["duration"],
            d["a_exposure"],
            *[(d["mode"] == m).astype(float) for m in ("hold", "lag1", "freeze_obs")],
        ]
    )
    schedule = np.column_stack(
        [
            gap,
            d["onset_a"] / d["horizon"],
            d["onset_b"] / d["horizon"],
            (d["horizon"] - d["onset_b"]) / d["horizon"],
            (d["anchor"] == "A").astype(float),
        ]
    )
    hist = np.column_stack(
        [
            dev[:, 0],
            np.nanmean(dev, axis=1),
            np.where(np.isfinite(dev).sum(axis=1) == 5, (dev <= 0.25).all(axis=1), np.nan),
        ]
    )
    margins = np.column_stack(
        [
            np.sign(margin) * np.log1p(np.abs(margin)),
            np.sign(ma) * np.log1p(np.abs(ma)),
            margin - ma,
        ]
    )
    motion = np.column_stack([velocity, local_velocity, acceleration])
    rel = np.column_stack([end, relative])
    mechanism = np.column_stack(
        [
            dev[:, 0] * margin,
            velocity * margin,
            gap / np.maximum(d["duration"], 1),
            *[dev[:, 0] * (d["mode"] == m) for m in ("hold", "lag1", "freeze_obs")],
        ]
    )

    def join(*parts):
        return np.column_stack(parts)

    full = join(state, exposure, schedule, hist, margins, motion, rel, mechanism)
    return {
        "spacing": schedule,
        "exposure": exposure,
        "state": state,
        "state_exposure": join(state, exposure),
        "history": join(state, exposure, schedule, hist, margins),
        "dimensionless": join(state, exposure, schedule, hist),
        "velocity": join(state, exposure, schedule, hist, motion),
        "relative": join(state, exposure, schedule, hist, rel),
        "mechanism": full,
        "no_motion": join(
            state, exposure, schedule, hist, margins, rel, mechanism[:, [0, 2, 3, 4, 5]]
        ),
        "no_margin": join(roles, exposure, schedule, hist, motion, rel),
        "no_relative": join(state, exposure, schedule, hist, margins, motion[:, 1:]),
        "no_mechanism": join(state, exposure, schedule, hist, margins, motion, rel),
        "no_reference": join(state, exposure, schedule),
    }


class Preprocess:
    """Fit numeric clipping, median imputation and scaling on training only."""

    def fit(self, x):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            self.lo = np.nanquantile(x, 0.005, axis=0)
            self.hi = np.nanquantile(x, 0.995, axis=0)
            self.med = np.nanmedian(x, axis=0)
        self.lo = np.nan_to_num(self.lo)
        self.hi = np.nan_to_num(self.hi)
        self.med = np.nan_to_num(self.med)
        a = np.clip(np.where(np.isfinite(x), x, self.med), self.lo, self.hi)
        self.sd = np.maximum(a.std(axis=0), 1e-8)
        return self

    def transform(self, x):
        missing = ~np.isfinite(x)
        a = np.clip(np.where(missing, self.med, x), self.lo, self.hi)
        return np.column_stack([(a - self.med) / self.sd, missing.astype(float)])


def fit_model(kind, param, x, y):
    if kind == "tree":
        model = HistGradientBoostingClassifier(
            max_iter=80,
            max_leaf_nodes=param,
            learning_rate=0.08,
            l2_regularization=2,
            min_samples_leaf=40,
            early_stopping=False,
            random_state=1941,
        )
    else:
        model = LogisticRegression(C=param, max_iter=400, solver="lbfgs")
    if len(np.unique(y)) < 2:
        return None, float((y.sum() + 0.5) / (len(y) + 1))
    model.fit(x, y)
    return model, None


def predict(fit, x):
    model, constant = fit
    return np.full(len(x), constant) if model is None else model.predict_proba(x)[:, 1]


def metrics(y, p, base):
    p = np.clip(p, 1e-10, 1 - 1e-10)
    brier = float(np.mean((y - p) ** 2))
    bs0 = float(np.mean((y - base) ** 2))
    both = len(np.unique(y)) == 2
    intercept = slope = None
    if both:
        z = logit(p)
        if z.std() > 1e-8:

            def loss(w):
                v = w[0] + w[1] * z
                return np.logaddexp(0, v).sum() - y @ v, np.array(
                    [(expit(v) - y).sum(), (z * (expit(v) - y)).sum()]
                )

            opt = minimize(loss, [0.0, 1.0], jac=True, method="BFGS")
            if opt.success and np.max(np.abs(opt.x)) < 100:
                intercept, slope = map(float, opt.x)
    pr = ap = roc = None
    recalls = [None] * 3
    if both:
        precision, recall, _ = precision_recall_curve(y, p)
        pr = float(auc(recall, precision))
        ap = float(average_precision_score(y, p))
        roc = float(roc_auc_score(y, p))
        fpr, tpr, _ = roc_curve(y, p)
        recalls = [float(tpr[fpr <= f].max()) for f in (0.01, 0.05, 0.10)]
    return dict(
        n=len(y),
        events=int(y.sum()),
        prevalence=float(y.mean()),
        brier=brier,
        brier_skill=1 - brier / bs0 if bs0 else None,
        log_loss=float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p))),
        pr_auc=pr,
        average_precision=ap,
        roc_auc=roc,
        calibration_intercept=intercept,
        calibration_slope=slope,
        recall_fpr01=recalls[0],
        recall_fpr05=recalls[1],
        recall_fpr10=recalls[2],
    )


def csvwrite(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    d = load()
    feat, alt = features(d), features(d, alternate=True)
    n = len(d["joint"])
    configs = [(k, k, "logistic") for k in feat]
    configs += [
        ("tree_state_exposure", "state_exposure", "tree"),
        ("tree_mechanism", "mechanism", "tree"),
        ("alternate_scales", "mechanism", "alt"),
        ("shuffled_control", "mechanism", "shuffle"),
    ]
    results, timing, preds = [], [], []
    rng = np.random.default_rng(401922)
    old = pq.read_table(
        ROOT / "outputs/research_redesign/oof_predictions.parquet",
        columns=["population", "scheme", "row_id", "recovery"],
    ).to_pydict()
    for population in ("landmark_alive", "scheduled"):
        eligible = (
            np.ones(n, dtype=bool) if population == "scheduled" else d["prefix_alive"].astype(bool)
        )
        use_configs = (
            configs
            if population == "landmark_alive"
            else [(k, k, "logistic") for k in ("state_exposure", "mechanism")]
            + [("tree_mechanism", "mechanism", "tree")]
        )
        for scheme, group in (("rep", d["rep"]), ("family", d["family"])):
            outp = {name: np.full(n, np.nan) for name, _, _ in use_configs}
            base = np.full(n, np.nan)
            for held in sorted(set(group)):
                train, test = eligible & (group != held), eligible & (group == held)
                assert not np.any(train & test)
                base[test] = d["joint"][train].mean()
                inner_rep = sorted(set(d["rep"][train]))[0]
                itrain, valid = train & (d["rep"] != inner_rep), train & (d["rep"] == inner_rep)
                assert itrain.any() and valid.any()
                for name, feature, kind in use_configs:
                    start = time.perf_counter()
                    x = alt[feature] if kind == "alt" else feat[feature]
                    y = d["joint"].astype(int).copy()
                    if kind == "shuffle":
                        for track, rep in sorted(set(zip(d["track"][train], d["rep"][train]))):
                            idx = np.flatnonzero(train & (d["track"] == track) & (d["rep"] == rep))
                            y[idx] = rng.permutation(y[idx])
                    prep = Preprocess().fit(x[itrain])
                    a, b = prep.transform(x[itrain]), prep.transform(x[valid])
                    tree = kind == "tree"
                    params = (7, 15) if tree else (0.1, 1.0)
                    losses = []
                    for param in params:
                        p = predict(
                            fit_model("tree" if tree else "logistic", param, a, y[itrain]), b
                        )
                        losses.append(float(np.mean((p - y[valid]) ** 2)))
                    best = params[int(np.argmin(losses))]
                    prep = Preprocess().fit(x[train])
                    fitted = fit_model(
                        "tree" if tree else "logistic", best, prep.transform(x[train]), y[train]
                    )
                    p = predict(fitted, prep.transform(x[test]))
                    elapsed = time.perf_counter() - start
                    outp[name][test] = p
                    timing.append(
                        dict(
                            population=population,
                            scheme=scheme,
                            fold=str(held),
                            model=name,
                            selected_parameter=best,
                            seconds=elapsed,
                            features=x.shape[1],
                        )
                    )
                    results.append(
                        dict(
                            population=population,
                            scheme=scheme,
                            fold=str(held),
                            model=name,
                            **metrics(d["joint"][test].astype(int), p, base[test]),
                        )
                    )
                print(population, scheme, held, flush=True)
            oi = np.flatnonzero(
                (np.array(old["population"]) == population) & (np.array(old["scheme"]) == scheme)
            )
            ids = np.array(old["row_id"])[oi]
            assert np.array_equal(ids, np.flatnonzero(eligible))
            outp["previous_history"] = np.full(n, np.nan)
            outp["previous_history"][ids] = np.array(old["recovery"])[oi]
            outp["prevalence"] = base
            for name, p in outp.items():
                results.append(
                    dict(
                        population=population,
                        scheme=scheme,
                        fold="pooled",
                        model=name,
                        **metrics(d["joint"][eligible].astype(int), p[eligible], base[eligible]),
                    )
                )
                for sub, values in (("rep", d["rep"]), ("family", d["family"])):
                    for level in sorted(set(values[eligible])):
                        m = eligible & (values == level)
                        results.append(
                            dict(
                                population=population,
                                scheme=scheme,
                                fold=f"{sub}:{level}",
                                model=name,
                                **metrics(d["joint"][m].astype(int), p[m], base[m]),
                            )
                        )
            for i in np.flatnonzero(eligible):
                preds.append(
                    dict(
                        population=population,
                        scheme=scheme,
                        row_id=int(i),
                        outcome=int(d["joint"][i]),
                        **{k: float(v[i]) for k, v in outp.items()},
                    )
                )
    csvwrite(OUT / "SCORES.csv", results)
    csvwrite(OUT / "TIMINGS.csv", timing)
    # Different populations have different method sets.
    for pop in ("landmark_alive", "scheduled"):
        pq.write_table(
            pa.Table.from_pylist([r for r in preds if r["population"] == pop]),
            DATA / (pop + "_predictions.parquet"),
            compression="zstd",
        )
    (OUT / "RUN_CONFIG.json").write_text(
        json.dumps(
            dict(
                sklearn=__import__("sklearn").__version__,
                seed=1941,
                inner="first remaining repetition",
                primary="joint-only",
                tuning="inner Brier, C=.1/1 or leaves=7/15",
                physical_scales={k: v[0] for k, v in PHYS.items()},
                notes="Fixed physical scales and feature definitions. All tuning and numeric transforms use outer training only.",
            ),
            indent=2,
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    run()

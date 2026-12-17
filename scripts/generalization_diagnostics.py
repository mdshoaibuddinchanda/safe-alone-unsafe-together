"""Post-fit diagnostics on frozen out-of-fold predictions."""

import os

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
import json

import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import minimize
from scipy.special import expit, logit

from generalization_models import ROOT, DATA, OUT, FAMILY, metrics, csvwrite


def calibration(y, p):
    z = logit(np.clip(p, 1e-10, 1 - 1e-10))
    if z.std() < 1e-9 or len(np.unique(y)) < 2:
        return None, None

    def loss(w):
        v = w[0] + w[1] * z
        err = expit(v) - y
        return np.mean(np.logaddexp(0, v) - y * v), np.array([err.mean(), (err * z).mean()])

    opt = minimize(
        loss, [0.0, 1.0], jac=True, method="BFGS", options={"gtol": 1e-9, "maxiter": 500}
    )
    if np.linalg.norm(loss(opt.x)[1]) > 1e-6 or np.max(np.abs(opt.x)) > 100:
        return None, None
    return tuple(map(float, opt.x))


def main():
    land = pq.read_table(
        ROOT / "outputs/research_redesign/landmarks.parquet",
        columns=[
            "track",
            "algorithm",
            "phase",
            "rep",
            "reached",
            "prefix_alive",
            "joint",
            "a_exposure",
            "duration",
        ],
    ).to_pydict()
    fam = np.array([FAMILY[t] for t in land["track"]])
    len(fam)
    exposure = []
    for f in sorted(set(fam)):
        for label, mask in (
            ("scheduled", fam == f),
            ("reached_B", (fam == f) & np.array(land["reached"])),
            ("landmark_alive", (fam == f) & np.array(land["prefix_alive"])),
        ):
            y = np.array(land["joint"])[mask]
            exposure.append(
                dict(
                    family=f,
                    population=label,
                    n=int(mask.sum()),
                    events=int(y.sum()),
                    prevalence=float(y.mean()) if len(y) else None,
                )
            )
    csvwrite(OUT / "EXPOSURE_SELECTION.csv", exposure)
    selection = json.loads(
        (ROOT / "reports/HYPERPARAMETER_SELECTION.json").read_text(encoding="utf8")
    )["selection_by_cell"]
    chosen = np.array(
        [
            selection[t + "::" + a]["selected_candidate"] == p[-1]
            for t, a, p in zip(land["track"], land["algorithm"], land["phase"])
        ]
    )
    cal, sensitivity = [], []
    for pop in ("landmark_alive", "scheduled"):
        d = pq.read_table(DATA / (pop + "_predictions.parquet")).to_pydict()
        ids = np.array(d["row_id"])
        scheme = np.array(d["scheme"])
        y = np.array(d["outcome"])
        models = [k for k in d if k not in ("population", "scheme", "row_id", "outcome")]
        for sc in ("rep", "family"):
            base = np.array(d["prevalence"])
            groups = {"pooled": np.ones(len(ids), dtype=bool)}
            for j in range(3):
                groups[f"rep:{j}"] = np.array(land["rep"])[ids] == j
            for f in sorted(set(fam)):
                groups[f"family:{f}"] = fam[ids] == f
            held = np.array(land["rep"])[ids] if sc == "rep" else fam[ids]
            for level in sorted(set(held)):
                groups[f"held:{level}"] = held == level
            for model in models:
                p = np.array(d[model])
                for label, mask in groups.items():
                    mask = mask & (scheme == sc)
                    if not mask.any():
                        continue
                    a, b = calibration(y[mask], p[mask])
                    cal.append(
                        dict(
                            population=pop,
                            scheme=sc,
                            model=model,
                            group=label,
                            n=int(mask.sum()),
                            intercept=a,
                            slope=b,
                        )
                    )
                if model not in (
                    "prevalence",
                    "state_exposure",
                    "mechanism",
                    "tree_mechanism",
                    "previous_history",
                ):
                    continue
                for label, mask in (("selected", chosen[ids]), ("unselected", ~chosen[ids])):
                    mask = mask & (scheme == sc)
                    sensitivity.append(
                        dict(
                            population=pop,
                            scheme=sc,
                            model=model,
                            selection=label,
                            **metrics(y[mask], p[mask], base[mask]),
                        )
                    )
    csvwrite(OUT / "CALIBRATION_DIAGNOSTICS.csv", cal)
    csvwrite(OUT / "SELECTION_SENSITIVITY.csv", sensitivity)
    print("PASS exposure, selection and calibration diagnostics")


if __name__ == "__main__":
    main()

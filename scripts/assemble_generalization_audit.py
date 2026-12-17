"""Summarize the final generalization audit without fitting models."""

import csv
import statistics
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/generalization_audit"


def read(name):
    with (OUT / name).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(name, rows):
    with (OUT / name).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def write(name, s):
    (OUT / name).write_text(s.strip() + "\n", encoding="utf8")


def main():
    scores, times = read("SCORES.csv"), read("TIMINGS.csv")

    def subset(pop, scheme, fold):
        return {
            r["model"]: r
            for r in scores
            if r["population"] == pop and r["scheme"] == scheme and r["fold"] == fold
        }

    summaries, gains, costs = [], [], []
    for pop in ("landmark_alive", "scheduled"):
        for scheme in ("rep", "family"):
            pooled = subset(pop, scheme, "pooled")
            {r["fold"][7:]: r for r in []}
            for name, row in pooled.items():
                fam = {
                    r["fold"][7:]: r
                    for r in scores
                    if r["population"] == pop
                    and r["scheme"] == scheme
                    and r["model"] == name
                    and r["fold"].startswith("family:")
                }
                reps = [
                    float(r["brier"])
                    for r in scores
                    if r["population"] == pop
                    and r["scheme"] == scheme
                    and r["model"] == name
                    and r["fold"].startswith("rep:")
                ]
                worst = max(fam, key=lambda k: float(fam[k]["brier"]))
                skill_fam = [k for k in fam if fam[k]["brier_skill"]]
                worst_skill = (
                    min(skill_fam, key=lambda k: float(fam[k]["brier_skill"])) if skill_fam else ""
                )
                summaries.append(
                    dict(
                        population=pop,
                        scheme=scheme,
                        model=name,
                        seed_brier_sd=statistics.stdev(reps) if len(reps) > 1 else None,
                        seed_brier_min=min(reps),
                        seed_brier_max=max(reps),
                        worst_brier_family=worst,
                        worst_brier=float(fam[worst]["brier"]),
                        worst_skill_family=worst_skill,
                        worst_skill=float(fam[worst_skill]["brier_skill"]) if worst_skill else None,
                    )
                )
            for baseline, candidate in (
                ("prevalence", "mechanism"),
                ("state_exposure", "mechanism"),
                ("previous_history", "mechanism"),
                ("mechanism", "tree_mechanism"),
                ("tree_state_exposure", "tree_mechanism"),
                ("mechanism", "alternate_scales"),
                ("no_reference", "mechanism"),
            ):
                if baseline not in pooled or candidate not in pooled:
                    continue
                for fold in [
                    "pooled",
                    *[f"rep:{i}" for i in range(3)],
                    *[
                        f"family:{k}"
                        for k in (
                            "cartpole",
                            "pendulum",
                            "inverted_pendulum",
                            "double_inverted_pendulum",
                            "lunar_lander",
                        )
                    ],
                ]:
                    part = subset(pop, scheme, fold)
                    if baseline not in part or candidate not in part:
                        continue
                    a, b = part[baseline], part[candidate]
                    gains.append(
                        dict(
                            population=pop,
                            scheme=scheme,
                            baseline=baseline,
                            candidate=candidate,
                            fold=fold,
                            n=int(a["n"]),
                            events=int(a["events"]),
                            brier_gain=float(a["brier"]) - float(b["brier"]),
                            log_loss_gain=float(a["log_loss"]) - float(b["log_loss"]),
                        )
                    )
            for name in pooled:
                tt = [
                    r
                    for r in times
                    if r["population"] == pop and r["scheme"] == scheme and r["model"] == name
                ]
                if tt:
                    costs.append(
                        dict(
                            population=pop,
                            scheme=scheme,
                            model=name,
                            folds=len(tt),
                            total_seconds=sum(float(r["seconds"]) for r in tt),
                            median_fold_seconds=statistics.median(float(r["seconds"]) for r in tt),
                        )
                    )
    write_csv("WORST_FAMILY_AND_SEED_VARIABILITY.csv", summaries)
    write_csv("PAIRED_GAINS.csv", gains)
    write_csv("COMPUTATIONAL_COST.csv", costs)
    rep = subset("landmark_alive", "rep", "pooled")
    fam = subset("landmark_alive", "family", "pooled")
    lines = [
        "| Method | Seed Brier | Family Brier | Family skill | Family PR-AUC | Family ROC-AUC |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k in rep:
        a, b = rep[k], fam[k]
        lines.append(
            f"| {k} | {float(a['brier']):.5f} | {float(b['brier']):.5f} | "
            f"{float(b['brier_skill']):.3f} | {float(b['pr_auc']):.3f} | {float(b['roc_auc']):.3f} |"
        )
    fg = [
        r
        for r in gains
        if r["population"] == "landmark_alive"
        and r["scheme"] == "family"
        and r["baseline"] == "state_exposure"
        and r["candidate"] == "mechanism"
        and r["fold"].startswith("family:")
    ]
    flines = ["| Held-out family | Cases | Events | Brier gain |", "|---|---:|---:|---:|"]
    for r in fg:
        flines.append(f"| {r['fold'][7:]} | {r['n']} | {r['events']} | {r['brier_gain']:.5f} |")
    positive = sum(r["brier_gain"] > 0 for r in fg)
    weighted = sorted(fg, key=lambda r: r["n"] * r["brier_gain"], reverse=True)
    total_gain = sum(r["n"] * r["brier_gain"] for r in fg)
    positive_gain = sum(max(0, r["n"] * r["brier_gain"]) for r in fg)
    contribution = (
        weighted[0]["n"] * weighted[0]["brier_gain"] / positive_gain if positive_gain else 0
    )
    tree_gains = [
        r
        for r in gains
        if r["population"] == "landmark_alive"
        and r["scheme"] == "family"
        and r["baseline"] == "tree_state_exposure"
        and r["candidate"] == "tree_mechanism"
    ]
    tree_pooled = next(r["brier_gain"] for r in tree_gains if r["fold"] == "pooled")
    tree_positive = sum(r["brier_gain"] > 0 for r in tree_gains if r["fold"].startswith("family:"))
    calibration = {
        (r["scheme"], r["model"]): r
        for r in read("CALIBRATION_DIAGNOSTICS.csv")
        if r["population"] == "landmark_alive" and r["group"] == "pooled"
    }
    selection = {
        (r["selection"], r["model"]): r
        for r in read("SELECTION_SENSITIVITY.csv")
        if r["population"] == "landmark_alive" and r["scheme"] == "family"
    }
    exposure = read("EXPOSURE_SELECTION.csv")
    exp_totals = {
        p: (
            sum(int(r["n"]) for r in exposure if r["population"] == p),
            sum(int(r["events"]) for r in exposure if r["population"] == p),
        )
        for p in ("scheduled", "reached_B", "landmark_alive")
    }
    detail = [
        "| Family holdout | Log loss | Calibration intercept | Slope | Recall at 1% / 5% / 10% FPR |",
        "|---|---:|---:|---:|---:|",
    ]
    for k in ("prevalence", "state_exposure", "dimensionless", "mechanism", "tree_mechanism"):
        r, c = fam[k], calibration["family", k]
        def fmt(v):
            return f"{float(v):.3f}" if v not in ("", None) else "undefined"
        detail.append(
            f"| {k} | {float(r['log_loss']):.4f} | {fmt(c['intercept'])} | {fmt(c['slope'])} | "
            f"{float(r['recall_fpr01']):.3f} / {float(r['recall_fpr05']):.3f} / {float(r['recall_fpr10']):.3f} |"
        )
    seed_lines = [
        "| Repetition | State + exposure | Mechanism | Tree mechanism |",
        "|---|---:|---:|---:|",
    ]
    for i in range(3):
        r = subset("landmark_alive", "rep", f"rep:{i}")
        seed_lines.append(
            f"| {i} | {float(r['state_exposure']['brier']):.5f} | "
            f"{float(r['mechanism']['brier']):.5f} | {float(r['tree_mechanism']['brier']):.5f} |"
        )
    cost_base = next(
        r["median_fold_seconds"]
        for r in costs
        if r["population"] == "landmark_alive"
        and r["scheme"] == "family"
        and r["model"] == "state_exposure"
    )
    cost_full = next(
        r["median_fold_seconds"]
        for r in costs
        if r["population"] == "landmark_alive"
        and r["scheme"] == "family"
        and r["model"] == "mechanism"
    )
    write(
        "FINAL_GENERALIZATION_AUDIT.md",
        f"""
# Final methodological discovery and generalization audit

## Decision

**B. Retain the project as a descriptive safety measurement study with explicitly limited claims.**
No independent RL training or production was launched. This closes the redesign
cycle. The evidence comes from the same development calibration used to form
the hypotheses. It cannot establish prospective generalization.

## Evaluation design

The primary endpoint is joint-only failure, the coupled pattern 0001 in
clean/A/B/combined order. The primary population contains 60,935 cases with
both A-only and clean states alive before B, with 2,290 events. The scheduled
sensitivity uses all 72,576 quartets. The combined arm reached B in 60,962 cases.
Conditioning on survival selects a different population. The joint-only rates
are {exp_totals["scheduled"][1] / exp_totals["scheduled"][0]:.2%} scheduled,
{exp_totals["reached_B"][1] / exp_totals["reached_B"][0]:.2%} among B-reaching cases,
and {exp_totals["landmark_alive"][1] / exp_totals["landmark_alive"][0]:.2%} at the
matched landmark. The original coupling
audit did not establish full hidden simulator equivalence. Joint-only outcomes
depend on the recorded coupling.

Three global repetition holdouts keep shared training seeds and reset groups
together. Five native-family holdouts keep PB/PC and IB/IC together. All arms of
each quartet remain together. Each method uses the same eligible rows and outer
folds. Inner validation holds out the first remaining repetition, selecting
regularization or tree leaf count by Brier loss. Imputation, clipping and
scaling are fitted only on the corresponding training partition. Feature
definitions and physical scales were fixed for this audit. These choices remain
exploratory because prior analysis used the same dataset.

## Results

{chr(10).join(lines)}

Brier skill uses the training-fold prevalence predictor as its reference.
PR-AUC is trapezoidal area. Average precision, log loss and recall at empirical
FPR limits are in SCORES.csv. The more robust recalculation of calibration
intercept and slope is in CALIBRATION_DIAGNOSTICS.csv. Calibration fits are
diagnostic on held-out predictions. Fixed-FPR recall uses held-out ROC
thresholds and is not a deployable threshold estimate.

{chr(10).join(detail)}

The dimensionless model shows some ranking signal across families, with
log loss {float(fam["dimensionless"]["log_loss"]):.4f} and ROC-AUC
{float(fam["dimensionless"]["roc_auc"]):.3f}. Its Brier skill remains
{float(fam["dimensionless"]["brier_skill"]):.3f}, and its calibration slope
is far from one. The result supports a limited discrimination finding.

### Repetition variability

{chr(10).join(seed_lines)}

### Family dependence

Positive Brier gain favors the mechanism model over state plus exposure.

{chr(10).join(flines)}

The logistic mechanism model improves in {positive}/5 families. The largest
positive contribution is {weighted[0]["fold"][7:]}, accounting for {contribution:.1%}
of positive case-weighted gains. The pooled signed gain is
{total_gain / sum(r["n"] for r in fg):.5f}. The tree mechanism model gains
{tree_pooled:.5f} over the tree state-plus-exposure model and improves in
{tree_positive}/5 families. PAIRED_GAINS.csv contains matched gains for all
comparisons. Worst-family Brier and skill and seed-block variability are in
WORST_FAMILY_AND_SEED_VARIABILITY.csv. These five fixed families and three
repetition blocks do not support precise population uncertainty.

The tree mechanism family Brier is {float(fam["tree_mechanism"]["brier"]):.5f},
versus {float(fam["prevalence"]["brier"]):.5f} for training-fold prevalence.
The logistic mechanism model has family skill
{float(fam["mechanism"]["brier_skill"]):.3f}. Removing motion gives
{float(fam["no_motion"]["brier"]):.5f} Brier, and alternative physical scales
give {float(fam["alternate_scales"]["brier"]):.5f}. These sensitivity results
offer little support for a stable derivative-based improvement.

In the selected-policy subset, family Brier was
{float(selection["selected", "mechanism"]["brier"]):.5f} for the logistic mechanism
and {float(selection["selected", "prevalence"]["brier"]):.5f} for prevalence.
The unselected subset gave {float(selection["unselected", "mechanism"]["brier"]):.5f}
and {float(selection["unselected", "prevalence"]["brier"]):.5f}. Selection used
the development calibration, so these are descriptive sensitivity results.

### Computation

Median family-fold time including inner tuning and refit was {cost_base:.2f}s
for state plus exposure and {cost_full:.2f}s for mechanism features. Timings
use one CPU thread and exclude raw extraction. See COMPUTATIONAL_COST.csv.
These are measured local timings, not training-runtime forecasts.

## Interpretation

State-only and state-plus-exposure are shared physical-summary safety-critic
proxies. The previous history model is the saved earlier out-of-fold predictor.
Its unseen-family state columns were track-specific and its scales changed on
unseen tracks, so it is an imperfect transfer comparator. The new shared
representation uses fixed physical units and is tested with alternative units.
Gradient boosting and regularized logistic models use matched feature sets.
Published safety critics motivate the proxies. Their policy-learning procedures
were not reproduced because this audit uses existing policies only.

The mechanism representation adds dimensionless deviations, normalized margin
transforms, average and local recovery velocity, local acceleration, deviation
relative to the end of A, and interactions with disturbance mode and timing.
All features stop before B. A positive velocity means movement toward the
matched clean trajectory. Acceleration is the second difference of deviation
per squared recorded step duration. Short gaps lack sufficient history.
Feature ablations remove motion, margin, relative deviation or interactions.
The shuffled control permutes training labels within track and repetition.

The no-reference model uses current disturbed state and planned exposure and
schedule. The matched clean reference is privileged simulator information.
The landmark population itself requires a clean reference. Actual B exposure,
future recovery and outcomes are excluded. Actual A exposure is truncated at B.
Lunar Lander's stored margin covers horizontal position only. Margins differ
in physical meaning across tasks. A dose effect cannot be isolated from mode
and duration. No causal mediation, new safety theorem or deployment guarantee
is supported.

## Scientific conclusion

The evidence supports descriptive comparisons of matched outcomes and timing
under the recorded coupling. Cross-family predictions remain sensitive to
representation and family composition. The audit cannot justify a new
24-fit pilot without independent evidence of consistent added value. Preserve
all original results, including unsuccessful policies and negative findings.
The decision is final for this research direction under the requested scope.

See LITERATURE_REVIEW.md for the originality assessment, RUN_CONFIG.json for
fixed choices, and VALIDATION_NOTES.md for provenance and limitations.
""",
    )
    # Shared scale, lower Brier is better.
    names = [
        "prevalence",
        "spacing",
        "state",
        "state_exposure",
        "previous_history",
        "mechanism",
        "tree_state_exposure",
        "tree_mechanism",
        "alternate_scales",
    ]
    maxv = max(float(t[k]["brier"]) for t in (rep, fam) for k in names)
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="860" height="480">',
        '<rect width="860" height="480" fill="white"/>',
        '<text x="20" y="28" font-family="sans-serif" font-size="19">Landmark Brier score</text>',
        '<text x="20" y="48" font-family="sans-serif" font-size="12">Blue: repetition holdout · Orange: family holdout · Lower is better</text>',
    ]
    for i, k in enumerate(names):
        y = 66 + 44 * i
        svg.append(
            f'<text x="15" y="{y + 16}" font-family="sans-serif" font-size="13">{escape(k)}</text>'
        )
        for j, (t, color) in enumerate(((rep, "#2463a5"), (fam, "#d97921"))):
            v = float(t[k]["brier"])
            w = 480 * v / maxv
            svg.append(
                f'<rect x="230" y="{y + 18 * j}" width="{w:.2f}" height="14" fill="{color}"/>'
            )
            svg.append(
                f'<text x="{235 + w:.2f}" y="{y + 18 * j + 11}" font-family="sans-serif" font-size="11">{v:.4f}</text>'
            )
    svg.append("</svg>")
    write("FIGURE_BRIER.svg", "\n".join(svg))
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="850" height="300">',
        '<rect width="850" height="300" fill="white"/>',
        '<text x="15" y="25" font-family="sans-serif" font-size="18">Family Brier gain over state + exposure</text>',
        '<text x="15" y="45" font-family="sans-serif" font-size="12">Positive values favor mechanism features</text>',
    ]
    scale = 250 / max(abs(r["brier_gain"]) for r in fg) if fg else 1
    for i, r in enumerate(fg):
        y = 65 + 44 * i
        v = r["brier_gain"]
        width = abs(v) * scale
        x = 450 if v >= 0 else 450 - width
        svg.append(
            f'<text x="12" y="{y + 15}" font-family="sans-serif" font-size="13">{escape(r["fold"][7:])}</text>'
        )
        svg.append(
            f'<rect x="{x:.2f}" y="{y}" width="{width:.2f}" height="18" fill="{"#248456" if v >= 0 else "#c34a3b"}"/>'
        )
        svg.append(
            f'<text x="{min(800, x + width + 5):.2f}" y="{y + 14}" font-family="sans-serif" font-size="11">{v:.4f}</text>'
        )
    svg.append("</svg>")
    write("FIGURE_FAMILY_GAINS.svg", "\n".join(svg))


if __name__ == "__main__":
    main()

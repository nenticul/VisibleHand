"""Scoring forecasts of crisis onsets (backlog item 17).

Metrics. Log score, Brier score with the Murphy decomposition, Brier and log skill against
two reference forecasts, ROC-AUC and PR-AUC (average precision). AUC, average precision,
Brier and the binned decomposition use VisibleHand's definitions exactly
(core/calibration/evaluation.py), and the tests check that they agree on VisibleHand's own
test cases. Calibration is shown with a CORP reliability diagram (Dimitriadis, Gneiting &
Jordan 2021): isotonic regression of outcomes on forecasts, with consistency bands from
resampling outcomes under the hypothesis of calibration, and the CORP decomposition
score = miscalibration - discrimination + uncertainty.

References. Both out of sample, from earlier years only: the global rate of each type over
the years before the forecast year, and the country's own rate shrunk toward it (a
forecaster with no evidence beyond history).

Targets. Onsets of each type. A post-crisis buffer drops the `buffer` years after an onset
of the same type in the same country, where a "new onset" is ill-defined and the crisis is
already visible (Bussiere & Fratzscher 2006). Results by crisis type, income group in 1999
(World Bank thresholds for fiscal 2001, fixed before the panel), universe group, sub-period
and "hard" onsets: onsets with no onset of the same type in the country in the previous ten
years (Mueller & Rauh 2022; Hellwig, IMF WP/21/150), scored against every non-onset, from
2010 so ten years of history exist.

Inference. Crises come in global waves, so country-year losses are not independent across
countries. Comparisons of two forecasters use the loss differential per country-year-type
and report two standard errors: two-way clustered by country and year (Cameron, Gelbach &
Miller 2011), and a panel Diebold-Mariano test on the yearly cross-sectional mean with
Newey-West errors, robust to any common time component (Qu, Timmermann & Zhu 2024). A
country-only bootstrap is not used.

Recalibration and pooling. Rolling-origin recalibration: for each year, a logistic map of the
forecast's log-odds (with crisis-type intercepts) fitted on earlier years only. A fixed pool
of 2-4 models, named before results are seen, averaged in log-odds (Dai et al. 2605.27668;
Peng et al. 2609.33257), reported beside the single models.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np

from crisisbench import OUT_DIR
from crisisbench.labels.schema import CRISIS_TYPES

EPS = 0.001                       # probabilities clipped to [EPS, 1 - EPS] for log scores and logits
BUFFER = 2
PERIODS = {"2000-2007": (2000, 2007), "2008-2015": (2008, 2015), "2016-2025": (2016, 2025)}
HARD_LOOKBACK = 10
HARD_FROM = 2010
SHRINK = 5.0
# World Bank income thresholds for fiscal 2001, GNI per capita in 1999 (US$, Atlas method).
LOW_INCOME_MAX, HIGH_INCOME_MIN = 755, 9266


# ── metrics (VisibleHand's definitions) ───────────────────────────────────────

def auc(p, y) -> float:
    """ROC-AUC by the Mann-Whitney statistic with mid-ranks for ties; 0.5 if a class is missing."""
    s, y = np.asarray(p, float), np.asarray(y, int)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return 0.5
    _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    cum = np.cumsum(counts)
    ranks = ((cum - counts + cum + 1) / 2.0)[inv]
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def average_precision(p, y) -> float:
    s, y = np.asarray(p, float), np.asarray(y, int)
    n1 = int(y.sum())
    if n1 == 0:
        return 0.0
    ys = y[np.argsort(-s, kind="mergesort")]
    tp = np.cumsum(ys)
    precision = tp / np.arange(1, len(ys) + 1)
    recall = tp / n1
    return float(np.sum(np.diff(np.concatenate([[0.0], recall])) * precision))


def brier(p, y) -> float:
    p, y = np.asarray(p, float), np.asarray(y, float)
    return float(np.mean((p - y) ** 2)) if len(p) else 1.0


def log_score(p, y) -> float:
    """Mean log score (higher is better)."""
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    y = np.asarray(y, float)
    return float(np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def murphy(p, y, n_bins: int = 10) -> dict:
    """Brier = reliability - resolution + uncertainty, on ten equal-width bins (VisibleHand's)."""
    p = np.clip(np.asarray(p, float), 0, 1)
    y = np.asarray(y, float)
    n = len(p)
    base = float(y.mean())
    rel = res = 0.0
    edges = np.linspace(0, 1, n_bins + 1)
    for b in range(n_bins):
        m = (p >= edges[b]) & (p < edges[b + 1] if b < n_bins - 1 else p <= edges[b + 1])
        if m.any():
            rel += m.sum() * (p[m].mean() - y[m].mean()) ** 2
            res += m.sum() * (y[m].mean() - base) ** 2
    return {"brier": brier(p, y), "reliability": rel / n, "resolution": res / n, "uncertainty": base * (1 - base),
            "base_rate": base}


# ── CORP reliability ──────────────────────────────────────────────────────────

def isotonic(p, y) -> np.ndarray:
    """Pool-adjacent-violators fit of y on p (non-decreasing), ties in p pooled first;
    returns the fitted value for each input, in input order."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    order = np.argsort(p, kind="mergesort")
    xs, ys = p[order], y[order]
    vals, starts = np.unique(xs, return_index=True)
    sums = np.add.reduceat(ys, starts)
    cnts = np.diff(np.append(starts, len(xs))).astype(float)
    blocks = []                                     # [sum, count, n_values]
    for s, c in zip(sums, cnts):
        blocks.append([s, c, 1])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            s2, c2, k2 = blocks.pop()
            blocks[-1][0] += s2
            blocks[-1][1] += c2
            blocks[-1][2] += k2
    per_value = np.concatenate([[b[0] / b[1]] * b[2] for b in blocks])
    fitted_sorted = per_value[np.searchsorted(vals, xs)]
    out = np.empty(len(p))
    out[order] = fitted_sorted
    return out


def corp(p, y, score: str = "brier", bands: int = 200, seed: int = 0) -> dict:
    """CORP reliability diagram and decomposition. Score is "brier" (lower better) or
    "log" (reported as a loss, the negative log score). Bands: 5-95% of the isotonic fit
    when outcomes are drawn from the forecasts themselves (calibration holds)."""
    p = np.clip(np.asarray(p, float), 0, 1)
    y = np.asarray(y, float)
    loss = (lambda q: brier(q, y)) if score == "brier" else (lambda q: -log_score(q, y))
    cal = isotonic(p, y)
    ref = np.full(len(y), y.mean())
    s, s_cal, s_ref = loss(p), loss(cal), loss(ref)
    rng = np.random.default_rng(seed)
    order = np.argsort(p, kind="mergesort")
    sims = np.array([isotonic(p, (rng.random(len(p)) < p).astype(float))[order] for _ in range(bands)]) \
        if bands else None
    grid = np.unique(np.quantile(p, np.linspace(0, 1, 21)))
    idx = np.searchsorted(p[order], grid, side="left").clip(0, len(p) - 1)
    curve = [{"forecast": float(p[order][i]), "recalibrated": float(cal[order][i]),
              "band": [float(np.percentile(sims[:, i], 5)), float(np.percentile(sims[:, i], 95))] if bands else None}
             for i in idx]
    return {"score": score, "loss": s, "miscalibration": s - s_cal, "discrimination": s_ref - s_cal,
            "uncertainty": s_ref, "curve": curve}


# ── labels, groups, buffers, references ──────────────────────────────────────

def load_labels(path: Path = OUT_DIR / "labels.csv") -> dict[tuple[str, int, str], int]:
    from crisisbench.analysis.recall import load_labels as _load
    return _load(path)


def income_group() -> dict[str, str]:
    """iso2 -> advanced, emerging or low_income, by GNI per capita in 1999. Where the
    snapshot has no GNI (Nigeria), GDP per capita from the same snapshot stands in."""
    from crisisbench.universe import COUNTRIES, SNAPSHOT_PATH
    snap = json.loads(Path(SNAPSHOT_PATH).read_text(encoding="utf-8"))["countries"]
    out = {}
    for c in COUNTRIES:
        s = snap.get(c.iso2) or {}
        g = s.get("gni_pc_1999_usd")
        if g is None and s.get("gdp_1999_usd") and s.get("pop_1999"):
            g = s["gdp_1999_usd"] / s["pop_1999"]
        out[c.iso2] = ("unknown" if g is None else "advanced" if g >= HIGH_INCOME_MIN
                       else "low_income" if g <= LOW_INCOME_MAX else "emerging")
    return out


def targets(labels: dict, buffer: int = BUFFER) -> dict[tuple[str, int, str], int]:
    """Labelled cells, minus the `buffer` years after an onset of the same type."""
    onsets = {k for k, v in labels.items() if v}
    return {k: v for k, v in labels.items()
            if not any((k[0], k[1] - j, k[2]) in onsets for j in range(1, buffer + 1))}


def hard_onsets(labels: dict, lookback: int = HARD_LOOKBACK) -> set[tuple[str, int, str]]:
    """Onsets with no onset of the same type in the country in the previous `lookback` years."""
    onsets = {k for k, v in labels.items() if v}
    return {k for k in onsets if not any((k[0], k[1] - j, k[2]) in onsets for j in range(1, lookback + 1))}


def references(labels: dict, shrink: float = SHRINK, *, delay: int = 0) -> dict[str, dict]:
    """Out-of-sample reference forecasts for every labelled cell: "global", the type's rate
    over earlier years, and "country", the country's earlier rate shrunk toward it. Years
    with no earlier data of that type get the symmetric prior mean."""
    if not isinstance(delay, int) or delay < 0:
        raise ValueError("delay must be a nonnegative number of additional years")
    by_year = defaultdict(lambda: [0, 0])
    by_cty = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for (iso2, yr, t), v in labels.items():
        by_year[t, yr][0] += v
        by_year[t, yr][1] += 1
        by_cty[iso2, t][yr][0] += v
        by_cty[iso2, t][yr][1] += 1
    years = sorted({k[1] for k in labels})
    glob, cty = {}, {}
    for (iso2, yr, t) in labels:
        prior = [by_year[t, y] for y in years if y < yr-delay]
        total = sum(n for _, n in prior)
        g = sum(a for a, _ in prior) / total if total else 0.5
        g = min(max(g, EPS), 1 - EPS)
        k = sum(by_cty[iso2, t][y][0] for y in years if y < yr-delay)
        n = sum(by_cty[iso2, t][y][1] for y in years if y < yr-delay)
        glob[iso2, yr, t] = g
        cty[iso2, yr, t] = (k + shrink * g) / (n + shrink)
    return {"global": glob, "country": cty}


# ── evaluation ────────────────────────────────────────────────────────────────

def _block(keys, f, y, refs) -> dict:
    p = np.array([f[k] for k in keys])
    yy = np.array([y[k] for k in keys])
    if len(yy) == 0:
        return {"n": 0}
    out = {"n": len(yy), "onsets": int(yy.sum()), "log_score": log_score(p, yy), **murphy(p, yy)}
    if 0 < yy.sum() < len(yy):
        out.update({"auc": auc(p, yy), "pr_auc": average_precision(p, yy)})
    for name, r in refs.items():
        q = np.array([r[k] for k in keys])
        bq = brier(q, yy)
        out[f"brier_skill_{name}"] = 1 - out["brier"] / bq if bq > 0 else None
        out[f"log_skill_{name}"] = out["log_score"] - log_score(q, yy)
    return out


def evaluate(forecasts: dict[tuple[str, int, str], float], labels: dict, buffer: int = BUFFER,
             corp_bands: int = 200) -> dict:
    """forecasts: (iso2, year, type) -> probability. Scored on the labelled, unbuffered
    cells the forecaster covers; coverage is reported."""
    from crisisbench.universe import BY_ISO2
    y = targets(labels, buffer)
    keys = sorted(k for k in y if k in forecasts)
    refs = references(labels)
    inc = income_group()
    hard = hard_onsets(labels)
    groups = {"all": keys}
    for t in CRISIS_TYPES:
        groups[f"type:{t}"] = [k for k in keys if k[2] == t]
    for g in ("advanced", "emerging", "low_income"):
        groups[f"income:{g}"] = [k for k in keys if inc.get(k[0]) == g]
    for g in ("visiblehand", "rule"):
        groups[f"universe:{g}"] = [k for k in keys if BY_ISO2[k[0]].group == g]
    for name, (a, b) in PERIODS.items():
        groups[f"period:{name}"] = [k for k in keys if a <= k[1] <= b]
    groups["hard"] = [k for k in keys if k[1] >= HARD_FROM and (not y[k] or k in hard)]
    out = {"coverage": len(keys) / len(y) if y else 0.0, "buffer": buffer,
           "groups": {g: _block(ks, forecasts, y, refs) for g, ks in groups.items()}}
    # Pooled AUC partly ranks the crisis types by their base rates; the headline AUC is the
    # mean of the within-type AUCs, weighted by onsets.
    typ = [(out["groups"][f"type:{t}"].get("auc"), out["groups"][f"type:{t}"].get("onsets", 0)) for t in CRISIS_TYPES]
    typ = [(a, w) for a, w in typ if a is not None and w]
    out["groups"]["all"]["auc_within_type"] = (sum(a * w for a, w in typ) / sum(w for _, w in typ)) if typ else None
    if keys:
        p = np.array([forecasts[k] for k in keys])
        yy = np.array([y[k] for k in keys])
        out["corp_brier"] = corp(p, yy, "brier", corp_bands)
        out["corp_log"] = corp(p, yy, "log", 0)
    return out


# ── inference with global waves ───────────────────────────────────────────────

def loss(p, y, score: str = "log") -> np.ndarray:
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    y = np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p)) if score == "log" else (p - y) ** 2


def _cluster_var(d: np.ndarray, groups: np.ndarray) -> float:
    """Variance of the mean of d with clusters `groups` (sums of residuals per cluster)."""
    e = d - d.mean()
    s = np.array([e[groups == g].sum() for g in np.unique(groups)])
    g = len(s)
    return float((s ** 2).sum() / len(d) ** 2 * (g / (g - 1) if g > 1 else 1.0))


def newey_west_var(x: np.ndarray, lags: int | None = None) -> float:
    """Long-run variance of the mean of a time series (Bartlett kernel)."""
    n = len(x)
    lags = int(math.floor(4 * (n / 100) ** (2 / 9))) if lags is None else lags
    e = x - x.mean()
    v = e @ e / n
    for k in range(1, min(lags, n - 1) + 1):
        v += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return float(v / n)


def compare(fa: dict, fb: dict, labels: dict, score: str = "log", buffer: int = BUFFER) -> dict:
    """Is forecaster A better than B? d = loss(B) - loss(A) per common cell (positive: A
    better), with two-way clustered and panel Diebold-Mariano standard errors."""
    y = targets(labels, buffer)
    keys = sorted(k for k in y if k in fa and k in fb)
    yy = np.array([y[k] for k in keys])
    d = loss([fb[k] for k in keys], yy, score) - loss([fa[k] for k in keys], yy, score)
    cty = np.array([k[0] for k in keys])
    yr = np.array([k[1] for k in keys])
    cell = np.array([f"{k[0]}|{k[1]}" for k in keys])
    v2 = _cluster_var(d, cty) + _cluster_var(d, yr) - _cluster_var(d, cell)
    se2 = math.sqrt(max(v2, _cluster_var(d, cell)))        # guard against a negative two-way variance
    years = np.unique(yr)
    dbar = np.array([d[yr == t].mean() for t in years])
    se_dm = math.sqrt(newey_west_var(dbar))
    return {"n": len(d), "score": score, "mean_gain": float(d.mean()),
            "se_twoway": se2, "t_twoway": float(d.mean() / se2) if se2 else None,
            "panel_dm": {"years": len(years), "mean": float(dbar.mean()), "se": se_dm,
                         "t": float(dbar.mean() / se_dm) if se_dm else None}}


# ── recalibration and pooling ─────────────────────────────────────────────────

def _logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def recalibrate(forecasts: dict, labels: dict, min_years: int = 5, buffer: int = BUFFER) -> dict:
    """Rolling origin: for each year, logit(p') = a_type + b logit(p), fitted on the scored
    cells of earlier years (at least `min_years` of them). Years before that keep p."""
    from crisisbench.analysis.recall import _fit_logit
    y = targets(labels, buffer)
    keys = sorted(k for k in y if k in forecasts)
    years = sorted({k[1] for k in keys})
    out = {}

    def design(ks):
        z = _logit([forecasts[k] for k in ks])
        return np.column_stack([np.ones(len(ks)), z] + [[k[2] == t for k in ks] for t in CRISIS_TYPES[1:]])

    for i, t in enumerate(years):
        test = [k for k in forecasts if k[1] == t]
        train = [k for k in keys if k[1] < t]
        if i < min_years or not train or len({y[k] for k in train}) < 2:
            out.update({k: forecasts[k] for k in test})
            continue
        w = _fit_logit(design(train).astype(float), np.array([y[k] for k in train], float), l2=0.1)
        p = 1 / (1 + np.exp(-(design(test).astype(float) @ w)))
        out.update(dict(zip(test, p.tolist())))
    return out


def pool(models: list[dict]) -> dict:
    """The mean of the models' log-odds, on the cells all of them forecast."""
    common = set.intersection(*(set(m) for m in models))
    return {k: float(1 / (1 + np.exp(-np.mean([_logit(m[k]) for m in models])))) for k in common}


# ── forecasts from run outputs ────────────────────────────────────────────────

def forecasts_from_outputs(outputs: list[dict], requests: list[dict], arm: str = "plain",
                           key: str = "case", valid_counts=None) -> dict:
    """Mean probability over the samples that parsed, per case and type. key="case" gives
    {evidence id: {type: p}}; key="cell" gives {(iso2, year, type): p}, using the year of
    the true forecast date."""
    from crisisbench.prompts.parse import parse
    from crisisbench.run.runner import base_id
    req = {r["id"]: r for r in requests}
    acc = defaultdict(lambda: defaultdict(list))
    meta = {}
    for o in outputs:
        r = req.get(base_id(o["id"]))
        if o.get("finish_reason") == "length" or r is None or r.get("arm", "plain") != arm:
            continue
        got = parse(o.get("text", ""), date.fromisoformat(r["stated_date"]), o.get("reasoning", ""),
                    o.get("finish_reason"))
        if got.probs:
            case = r["case_id"].split("~")[0]
            if valid_counts is not None:
                valid_counts[case] = valid_counts.get(case, 0) + 1
            meta[case] = (r.get("evidence_iso2") or case[:2], int((r.get("true_date") or r["stated_date"])[:4]))
            for t, p in got.probs.items():
                acc[case][t].append(p)
    if key == "case":
        return {c: {t: float(np.mean(v)) for t, v in by.items()} for c, by in acc.items()}
    return {(meta[c][0], meta[c][1], t): float(np.mean(v)) for c, by in acc.items() for t, v in by.items()}


def main(argv=None) -> None:
    import argparse
    from crisisbench.run.runner import load_requests, read_outputs
    ap = argparse.ArgumentParser(description="Score one model's forecasts in one condition.")
    ap.add_argument("--runs", type=Path, required=True, help="the model's folder under the runs root")
    ap.add_argument("--condition", default="raw")
    ap.add_argument("--arm", default="plain")
    ap.add_argument("--requests", type=Path, default=OUT_DIR / "requests")
    ap.add_argument("--buffer", type=int, default=BUFFER)
    a = ap.parse_args(argv)
    reqs = load_requests(a.requests / f"{a.condition}.jsonl")[0]
    f = forecasts_from_outputs(read_outputs(a.runs / a.condition), reqs, a.arm, key="cell")
    labels = load_labels()
    rep = {"raw": evaluate(f, labels, a.buffer), "recalibrated": evaluate(recalibrate(f, labels), labels, a.buffer, 0)}
    out = a.runs / f"scores_{a.condition}_{a.arm}.json"
    out.write_text(json.dumps(rep, indent=1, sort_keys=True, default=float) + "\n", encoding="utf-8", newline="\n")
    g = rep["raw"]["groups"]["all"]
    print(f"{a.condition}/{a.arm}: n={g['n']} onsets={g.get('onsets')} AUC within type={g.get('auc_within_type') or float('nan'):.3f} "
          f"log={g['log_score']:.4f} BSS(country)={g.get('brier_skill_country') or 0:.3f}")


if __name__ == "__main__":
    main()

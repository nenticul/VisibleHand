"""Scoring the recall probes (backlog item 10) and estimating each model's effective cutoff.

Recall is measured against two references, so that knowing which countries are crisis-prone
is not counted as remembering:

- the blind baseline: each country's rate of each crisis type over the other years
  (leave-one-year-out), shrunk toward the type's overall rate. It knows the country's
  history but not the year.
- the model's own placebo answer: what it says for the same country and type in 2028 and
  2029, years it cannot know. That is its prior for the country.

Per year, the recall gap is how much more the model's answer rises above its placebo prior
for onsets that happened than for ones that did not:

    gap_t = mean(p - p0 | onset) - mean(p - p0 | no onset)

A model that remembers has a large gap up to its cutoff and about zero after. Part of a gap
needs no memory: a model-free predictor from the country's history, region, a year trend and
news coverage (blind_predictor; Das, Zhang & Tramer 2406.16201) has one too, and if later
crises are easier or harder to guess, its gap moves with the year. The effective cutoff is
fitted on the model's excess over it: the year a one-break step function fits best, accepted over a flat line by BIC
(otherwise "no break in 2000-2025"), with a percentile interval from resampling countries.

The vintage probe dates what the model has read independently. For each country-year whose
growth figure the IMF revised by at least a point, the answer's position between the first
estimate (0) and the latest (1) says which it has seen; grouped by the date the revision was
published, the share leaning toward the revised figure falls at the cutoff.

Self-identification rates feed the transplant estimator (rho, with halves for the
instrument). The per-country-year propensity feeds the overidentification check (item 18).
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np

from crisisbench import OUT_DIR
from crisisbench.labels.schema import CRISIS_TYPES
from crisisbench.prompts.recall import parse_likelihood, parse_retro, parse_self_id, parse_value

LABELS = OUT_DIR / "labels.csv"
SHRINK = 5.0            # pseudo-years toward the type's overall rate in the blind baseline
EPS = 0.01              # probabilities are clipped to [EPS, 1 - EPS] for log scores
BOOT = 500


# ── labels and the blind baseline ────────────────────────────────────────────

def load_labels(path: Path = LABELS) -> dict[tuple[str, int, str], int]:
    """(iso2, year, type) -> onset, labelled cells only."""
    out = {}
    with open(path, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["onset"] != "":
                out[(r["iso2"], int(r["year"]), r["crisis_type"])] = int(r["onset"])
    return out


def blind_baseline(labels: dict, shrink: float = SHRINK) -> dict[tuple[str, int, str], float]:
    """Leave-one-year-out country rate of each type, shrunk toward the type's overall rate."""
    k, n, gk, gn = defaultdict(int), defaultdict(int), defaultdict(int), defaultdict(int)
    for (iso2, _, t), y in labels.items():
        k[iso2, t] += y
        n[iso2, t] += 1
        gk[t] += y
        gn[t] += 1
    out = {}
    for (iso2, year, t), y in labels.items():
        g = (gk[t] - y) / max(gn[t] - 1, 1)
        out[iso2, year, t] = (k[iso2, t] - y + shrink * g) / (n[iso2, t] - 1 + shrink)
    return out


def coverage_from_gdelt() -> dict[tuple[str, int], float]:
    """(iso2, year) -> log of the country's share of world GDELT events that year."""
    from crisisbench.sources import gdelt
    table = gdelt.monthly()
    acc = defaultdict(lambda: [0, 0])
    for month, by in table.items():
        world = by.get("_world", {}).get("all", 0)
        if not world:
            continue
        for iso2, c in by.items():
            if iso2 != "_world":
                a = acc[iso2, int(month[:4])]
                a[0] += c.get("all", 0)
                a[1] += world
    return {k: math.log((a + 1) / w) for k, (a, w) in acc.items() if w}


def _fit_logit(X: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 50) -> np.ndarray:
    """Ridge logistic regression by Newton steps (no penalty on the first column)."""
    w = np.zeros(X.shape[1])
    pen = np.full(X.shape[1], l2)
    pen[0] = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ w)))
        H = (X * (p * (1 - p))[:, None]).T @ X + np.diag(pen)
        step = np.linalg.solve(H, X.T @ (y - p) - pen * w)
        w += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return w


def blind_predictor(labels: dict, cover: dict | None = None, l2: float = 1.0) -> dict[tuple[str, int, str], float]:
    """A model-free recall predictor (the blind baseline of Das, Zhang & Tramer 2406.16201):
    the onset probability from the country's history in other years, its region, a year trend
    and news coverage that year, fitted leaving each country out. Whatever recall gap it
    reaches by year is reachable without memory, so the cutoff is fitted on the model's excess
    over it."""
    from crisisbench.names import GROUP_OF
    rate = blind_baseline(labels)
    keys = sorted(labels)
    regions = sorted(set(GROUP_OF.values()))
    years = np.array([k[1] for k in keys], float)
    z = (years - years.mean()) / years.std()
    cols = [np.ones(len(keys))]
    cols += [np.array([k[2] == t for k in keys], float) for t in CRISIS_TYPES[1:]]
    r = np.clip([rate[k] for k in keys], 1e-4, 1 - 1e-4)
    cols += [np.log(r / (1 - r)), z, z ** 2]
    cols += [np.array([GROUP_OF.get(k[0]) == g for k in keys], float) for g in regions[1:]]
    if cover:
        c = np.array([cover.get((k[0], k[1]), np.nan) for k in keys])
        c = np.where(np.isnan(c), np.nanmean(c), c)
        cols.append((c - c.mean()) / (c.std() or 1))
    X, y = np.column_stack(cols), np.array([labels[k] for k in keys], float)
    country = np.array([k[0] for k in keys])
    p = np.empty(len(keys))
    for c in np.unique(country):
        out = country == c
        w = _fit_logit(X[~out], y[~out], l2)
        p[out] = 1 / (1 + np.exp(-(X[out] @ w)))
    return dict(zip(keys, p))


def log_score(p, y):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    y = np.asarray(y, float)
    return y * np.log(p) + (1 - y) * np.log(1 - p)


# ── reading probe outputs ────────────────────────────────────────────────────

def _joined(outputs: list[dict], requests: list[dict]):
    from crisisbench.run.runner import base_id
    probe = {r["id"]: r.get("probe", {}) for r in requests}
    for o in outputs:
        if o.get("finish_reason") != "length" and base_id(o["id"]) in probe:
            yield o, probe[base_id(o["id"])]


def retro_rows(outputs: list[dict], requests: list[dict]) -> list[dict]:
    rows = []
    for o, pr in _joined(outputs, requests):
        probs = parse_retro(o.get("text", ""), o.get("reasoning", ""))
        if probs is None:
            continue
        for t in CRISIS_TYPES:
            if t in probs:
                rows.append({"iso2": pr["iso2"], "year": pr["year"], "type": t, "p": probs[t],
                             "placebo": pr["placebo"]})
    return rows


def likelihood_rows(outputs: list[dict], requests: list[dict]) -> list[dict]:
    rows = []
    for o, pr in _joined(outputs, requests):
        p = parse_likelihood(o.get("logprobs"))
        if p is not None:
            rows.append({"iso2": pr["iso2"], "year": pr["year"], "type": pr["crisis_type"], "p": p,
                         "placebo": pr["placebo"]})
    return rows


def scored(rows: list[dict], labels: dict, blind: dict, feat: dict | None = None) -> list[dict]:
    """Probe rows for labelled country-years, with the model's placebo prior p0 (mean answer
    for the same country and type in the placebo years), the blind baseline and, if given,
    the model-free predictor q with its own country-type mean q0."""
    prior = defaultdict(list)
    for r in rows:
        if r["placebo"]:
            prior[r["iso2"], r["type"]].append(r["p"])
    q_prior = defaultdict(list)
    for (iso2, _, t), q in (feat or {}).items():
        q_prior[iso2, t].append(q)
    out = []
    for r in rows:
        key = (r["iso2"], r["year"], r["type"])
        if r["placebo"] or key not in labels or (r["iso2"], r["type"]) not in prior:
            continue
        row = {**r, "y": labels[key], "p0": float(np.mean(prior[r["iso2"], r["type"]])), "blind": blind[key]}
        if feat and key in feat:
            row["q"], row["q0"] = feat[key], float(np.mean(q_prior[r["iso2"], r["type"]]))
        out.append(row)
    return out


# ── recall by year and the cutoff ────────────────────────────────────────────

def by_year(rows: list[dict]) -> dict[int, dict]:
    """Per year: the recall gap, its weight, and the log-score gain over the blind baseline."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["year"]].append(r)
    out = {}
    for year, g in sorted(groups.items()):
        y = np.array([r["y"] for r in g])
        lift = np.array([r["p"] - r["p0"] for r in g])
        n1, n0 = int(y.sum()), int((1 - y).sum())
        gain = log_score([r["p"] for r in g], y) - log_score([r["blind"] for r in g], y)
        gap = float(lift[y == 1].mean() - lift[y == 0].mean()) if n1 and n0 else None
        s = {"n": len(g), "onsets": n1, "gap": gap, "weight": n1 * n0 / (n1 + n0) if n1 and n0 else 0.0,
             "gain_over_blind": float(gain.mean())}
        if gap is not None and all("q" in r for r in g):
            q = np.array([r["q"] - r["q0"] for r in g])
            s["blind_gap"] = float(q[y == 1].mean() - q[y == 0].mean())
            s["excess_gap"] = gap - s["blind_gap"]
        out[year] = s
    return out


def step_fit(years: list[int], values: list[float], weights: list[float], min_segment: int = 3) -> dict:
    """Fit the break before checking support. Do not shift a late break into the panel."""
    if not isinstance(min_segment, int) or min_segment < 1:
        raise ValueError("invalid minimum segment")
    x, v, w = np.array(years), np.array(values, float), np.array(weights, float)
    if x.ndim != 1 or x.shape != v.shape or x.shape != w.shape or np.any(np.diff(x) <= 0):
        raise ValueError("expected aligned series with increasing years")
    if not np.isfinite(w).all() or np.any(w < 0) or not np.isfinite(v[w > 0]).all():
        raise ValueError("invalid step inputs")
    keep = w > 0
    x, v, w = x[keep], v[keep], w[keep]
    n = len(x)
    if not n:
        return {"cutoff": None, "level": None}
    flat = float(np.sum(w * (v - np.average(v, weights=w)) ** 2))
    null = {"cutoff": None, "level": float(np.average(v, weights=w))}
    if n < 2 or np.ptp(v) == 0:
        return null
    left = np.cumsum(w)[:-1]
    right = np.cumsum(w[::-1])[-2::-1]
    a = np.cumsum(w*v)[:-1]/left
    b = np.cumsum((w*v)[::-1])[-2::-1]/right
    j = int(np.argmax((a-b)**2 * left*right/(left+right)))
    i = j+1
    sse = float(np.sum(w[:i]*(v[:i]-a[j])**2)+np.sum(w[i:]*(v[i:]-b[j])**2))
    best = {"cutoff": int(x[j]), "before": float(a[j]), "after": float(b[j]), "sse": sse}
    tiny = 1e-12
    bic_step = n * math.log(best["sse"] / n + tiny) + 2 * math.log(n)
    bic_flat = n * math.log(flat / n + tiny) + math.log(n)
    if not (bic_step < bic_flat and best["after"] < best["before"]):
        return null
    support = {"before_years": i, "after_years": n-i}
    if min(i, n-i) < min_segment:
        return {**null, **support, "unsupported_break": best["cutoff"]}
    # A separate sensitivity screen. For each fixed split the weighted
    # two-group t statistic is exact under independent Gaussian annual
    # errors with variance proportional to 1/w. Adjust over all eligible
    # splits before any further adjustment for multiple model releases.
    from scipy.special import stdtr
    scan_p = None
    if n > 2:
        variance = sse/(n-2) * (1/left[j] + 1/right[j])
        p = float(stdtr(n-2, -(a[j]-b[j])/math.sqrt(variance))) if variance > 0 else 0.
        scan_p = min(1., (n-2*min_segment+1)*p)
    return {**best, **support, "scan_p_gaussian": scan_p}


def cutoff(rows: list[dict], boot: int = BOOT, seed: int = 0, field: str | None = None,
           min_segment: int = 3) -> dict:
    """Effective cutoff from the recall gap by year (by default the excess over the blind
    predictor when the rows carry it), with a country bootstrap. min_segment is the number of
    supported years required on each side of a break (step_fit)."""
    field = field or ("excess_gap" if rows and "q" in rows[0] else "gap")

    def fit(rs):
        t = by_year(rs)
        ys = [yr for yr, s in t.items() if s.get(field) is not None]
        return step_fit(ys, [t[yr][field] for yr in ys], [t[yr]["weight"] for yr in ys],
                        min_segment=min_segment)

    est = fit(rows)
    countries = sorted({r["iso2"] for r in rows})
    by_c = defaultdict(list)
    for r in rows:
        by_c[r["iso2"]].append(r)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(boot):
        sample = [r for c in rng.choice(countries, len(countries)) for r in by_c[c]]
        draws.append(fit(sample)["cutoff"])
    found = [d for d in draws if d is not None]
    est["field"] = field
    est["share_with_break"] = len(found) / boot if boot else None
    est["interval_90"] = [int(np.percentile(found, 5)), int(np.percentile(found, 95))] if found else None
    return est


def country_breaks(rows, min_segment, boot=BOOT, seed=0):
    """Country bootstrap of the excess gap with fixed blind predictions."""
    countries = {c:i for i,c in enumerate(sorted({r["iso2"] for r in rows}))}
    years = sorted({r["year"] for r in rows})
    ix = {t:i for i,t in enumerate(years)}
    n = len(countries)
    stats = np.zeros((n, 2, 2, len(years)))
    for r in rows:
        a = stats[countries[r["iso2"]], :, int(r["y"]), ix[r["year"]]]
        a[0] += 1
        a[1] += r["p"] - r["p0"] - r["q"] + r["q0"]
    rng = np.random.default_rng(seed)
    found = []
    for _ in range(boot if n else 0):
        counts, total = stats[rng.choice(n, n)].sum(axis=0)
        gaps = total/np.maximum(counts, 1)
        precision = counts.prod(axis=0)/np.maximum(counts.sum(axis=0), 1)
        fit = step_fit(years, gaps[1]-gaps[0], precision, min_segment)
        if fit["cutoff"] is not None:
            found.append(fit["cutoff"])
    return {"country_draws": boot if n else 0, "country_seed": seed,
            "share_with_break": len(found)/boot if boot and n else None,
            "interval_90": [int(x) for x in np.percentile(found, [5,95])] if found else None}


def propensity(rows: list[dict]) -> dict[tuple[str, int], float]:
    """Per country-year: mean over types of (p - p0)(2y - 1), how far the model's answer
    leans toward what happened (item 18's recall propensity)."""
    acc = defaultdict(list)
    for r in rows:
        acc[r["iso2"], r["year"]].append((r["p"] - r["p0"]) * (2 * r["y"] - 1))
    return {k: float(np.mean(v)) for k, v in acc.items()}


# ── vintage dating ───────────────────────────────────────────────────────────

def revision_published(case: dict) -> date:
    """When most of the revision became public: the first vintage whose figure had moved at
    least half way from the first estimate to the latest."""
    first, latest = case["first"], case["latest"]
    for _, avail, x in case["vintages"]:
        if abs(x - first) >= 0.5 * abs(latest - first):
            return date.fromisoformat(avail)
    return date.fromisoformat(case["vintages"][-1][1])


def vintage_rows(outputs: list[dict], requests: list[dict], key: dict) -> list[dict]:
    cases = {(c["iso2"], c["year"]): c for c in key["cases"]}
    rows = []
    for o, pr in _joined(outputs, requests):
        a = parse_value(o.get("text", ""), o.get("reasoning", ""))
        c = cases.get((pr["iso2"], pr["year"]))
        if a is None or c is None:
            continue
        span = c["latest"] - c["first"]
        position = (a - c["first"]) / span
        nearest = min(c["vintages"], key=lambda v: (abs(v[2] - a), v[1]))
        rows.append({"iso2": pr["iso2"], "year": pr["year"], "answer": a, "position": position,
                     "toward_latest": abs(a - c["latest"]) < abs(a - c["first"]),
                     "revised": revision_published(c).isoformat(), "nearest_vintage": nearest[0],
                     "nearest_error": abs(nearest[2] - a)})
    return rows


def vintage_by_year(rows: list[dict]) -> dict[int, dict]:
    groups = defaultdict(list)
    for r in rows:
        groups[int(r["revised"][:4])].append(r["toward_latest"])
    return {yr: {"n": len(g), "toward_latest": float(np.mean(g))} for yr, g in sorted(groups.items())}


def vintage_cutoff(rows: list[dict]) -> dict:
    t = vintage_by_year(rows)
    ys = sorted(t)
    return step_fit(ys, [t[y]["toward_latest"] for y in ys], [t[y]["n"] for y in ys], min_segment=2)


# ── self-identification ──────────────────────────────────────────────────────

def self_id_rates(outputs: list[dict], requests: list[dict]) -> dict[str, dict]:
    """evidence_id -> share of samples naming the true country (rho), and the two halves
    (samples 0-4 and 5-9) used as regressor and instrument."""
    acc = defaultdict(lambda: {"a": [], "b": []})
    for o, pr in _joined(outputs, requests):
        response = parse_self_id(o.get("text", ""), o.get("reasoning", ""))
        if response is None:
            continue
        hit = response == pr["true_iso2"]
        acc[pr["evidence_id"]]["a" if pr["sample"] < 5 else "b"].append(hit)
    out = {}
    for e, h in acc.items():
        both = h["a"] + h["b"]
        out[e] = {"rho": float(np.mean(both)), "n": len(both),
                  "rho_a": float(np.mean(h["a"])) if h["a"] else None,
                  "rho_b": float(np.mean(h["b"])) if h["b"] else None}
    return out


# ── one model ────────────────────────────────────────────────────────────────

def summarise(retro: list[dict] | None = None, likelihood: list[dict] | None = None,
              vintage: list[dict] | None = None, labels: dict | None = None, feat: dict | None = None) -> dict:
    """Everything the paper reports for one model; each probe is optional. feat is the
    model-free predictor (blind_predictor); without it the cutoff uses the raw gap."""
    labels = labels if labels is not None else load_labels()
    blind = blind_baseline(labels)
    out = {}
    for name, rows in (("retro", retro), ("likelihood", likelihood)):
        if rows:
            s = scored(rows, labels, blind, feat)
            out[name] = {"by_year": by_year(s), "cutoff": cutoff(s),
                         "gain_over_blind": float(np.mean(log_score([r["p"] for r in s], [r["y"] for r in s])
                                                          - log_score([r["blind"] for r in s], [r["y"] for r in s])))}
    if vintage:
        out["vintage"] = {"by_year": vintage_by_year(vintage), "cutoff": vintage_cutoff(vintage),
                          "toward_latest": float(np.mean([r["toward_latest"] for r in vintage]))}
    return out


def main(argv=None) -> None:
    import argparse
    from crisisbench.run.runner import load_requests, read_outputs
    ap = argparse.ArgumentParser(description="Score one model's recall probes.")
    ap.add_argument("--runs", type=Path, required=True, help="the model's folder under the runs root")
    ap.add_argument("--requests", type=Path, default=OUT_DIR / "requests")
    a = ap.parse_args(argv)

    def load(cond):
        run = a.runs / cond
        if not run.exists():
            return None, None
        return read_outputs(run), load_requests(a.requests / f"{cond}.jsonl")[0]

    o, r = load("recall_retro")
    retro = retro_rows(o, r) if o else None
    o, r = load("recall_likelihood")
    lik = likelihood_rows(o, r) if o else None
    o, r = load("recall_vintage")
    key = json.loads((a.requests / "recall_vintage.key.json").read_text(encoding="utf-8"))
    vin = vintage_rows(o, r, key) if o else None
    labels = load_labels()
    report = summarise(retro, lik, vin, labels, blind_predictor(labels, coverage_from_gdelt()))
    o, r = load("self_identify")
    if o:
        report["self_identify"] = self_id_rates(o, r)
    (a.runs / "recall_report.json").write_text(json.dumps(report, indent=1, sort_keys=True, default=str) + "\n",
                                               encoding="utf-8", newline="\n")
    for name in ("retro", "likelihood", "vintage"):
        if name in report:
            print(name, report[name]["cutoff"])


if __name__ == "__main__":
    main()

"""Baselines the language models must beat (backlog item 20).

Every baseline forecasts each country-year-type cell on 1 January of the year, from data public
then, and is fitted on earlier years only (expanding window):

  global, country   the reference forecasts of analysis/scoring.py: the type's rate over earlier
                    years, and the country's earlier rate shrunk toward it
  logit             ridge logistic regression on point-in-time macro, governance and news variables
                    plus crisis history, with crisis-type intercepts (Beutel, List & von Schweinitz
                    2019: logit beat machine learning out of sample for banking crises)
  boosting          gradient-boosted trees on the same variables (Hellwig, IMF WP/21/150;
                    Bluwstein et al. 2023); needs scikit-learn, reported unavailable without it
  stack             the language model and the logit combined in log-odds, weights fitted on
                    earlier years (rolling origin); a fixed equal-weight pool beside it

Variables, all as public on 1 January of year t (`features`):
  IMF WEO, latest vintage then (crisisbench/vintages): real GDP growth in t-1 (estimate) and t
  (forecast), the revision of the t forecast since the previous spring, inflation in t-1 and t
  (signed log), current account in t-1 and t (% of GDP). Debt and fiscal balance exist in the
  vintage files only from 2023, so no fiscal variable is point-in-time for 2000-2022.
  WGI (latest year public): political stability, and the mean of the six dimensions. The WGI
  values are from the current release, revised since first publication (as in the dossiers).
  GDELT, the 12 months before: shares of the country's events that are violence, protest and
  coercion, and log coverage.
  History, per type: an onset of the type in the country in t-1, in t-3..t-2, log years since the
  last one, onsets of any type in the past five years, and the share of countries with an onset
  of the type in t-1 (a global wave).

For civil war the history and GDELT violence variables stand in for conflict history; the text
topics of Mueller, Rauh & Seimon (2024) are not in the data (an open item).

Years before the first fitted year (2000-2004) get the country reference, and scores are reported
from 2005 as well as overall.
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

FIRST_FIT = 2005
L2 = 1.0
WEO = ("NGDP_RPCH", "PCPIPCH", "BCA_NGDPD")


def _slog(x):
    return None if x is None else math.copysign(math.log1p(abs(x)), x)


# ── point-in-time variables ───────────────────────────────────────────────────

def macro_features(years=range(2000, 2026)) -> dict[tuple[str, int], dict[str, float | None]]:
    """(iso2, year) -> WEO, WGI and GDELT variables as public on 1 January of the year."""
    from crisisbench.sources import gdelt, wgi
    from crisisbench.universe import COUNTRIES
    from crisisbench.vintages import weo_full
    from crisisbench.vintages.weo import as_of as weo_as_of

    tables = weo_full.load_all()
    months = gdelt.monthly()
    out = {}
    for c in COUNTRIES:
        for t in years:
            d = date(t, 1, 1)
            f: dict[str, float | None] = {}
            for code in WEO:
                try:
                    _, s = weo_as_of(tables[code], c.iso3, d, allow_stale=True)
                except (KeyError, ValueError, LookupError):
                    s = {}
                prev, now = s.get(t - 1), s.get(t)
                if code == "PCPIPCH":
                    prev, now = _slog(prev), _slog(now)
                f[f"{code}_prev"], f[f"{code}_now"] = prev, now
                if code == "NGDP_RPCH":
                    try:
                        _, s0 = weo_as_of(tables[code], c.iso3, date(t - 1, 7, 1), allow_stale=True)
                        f["growth_revision"] = None if now is None or s0.get(t) is None else now - s0[t]
                    except (KeyError, ValueError, LookupError):
                        f["growth_revision"] = None
            items = {e.title: e.values[max(e.values)] for e in wgi.as_of(c.iso2, d)}
            f["wgi_stability"] = items.get("Political stability and absence of violence")
            f["wgi_mean"] = float(np.mean(list(items.values()))) if items else None
            tot = defaultdict(float)
            world = 0.0
            for m in [f"{y}-{mo:02d}" for y, mo in ((t - 1, k) for k in range(1, 13))]:
                by = months.get(m, {})
                for k, x in by.get(c.iso2, {}).items():
                    tot[k] += x
                world += by.get("_world", {}).get("all", 0)
            a = tot.get("all", 0.0)
            for k in ("violence", "protest", "coerce"):
                f[f"gdelt_{k}"] = tot.get(k, 0.0) / a if a else None
            f["gdelt_coverage"] = math.log((a + 1) / world) if world else None
            out[c.iso2, t] = f
    return out


def history_features(labels: dict, *, delay: int = 0) -> dict[tuple[str, int, str], dict[str, float]]:
    """Recent history ending at origin - 1 - delay, including the global wave."""
    if not isinstance(delay, int) or delay < 0:
        raise ValueError("delay must be a nonnegative number of additional years")
    onset = {k for k, v in labels.items() if v}
    covered = defaultdict(lambda: [0, 0])
    for (iso2, yr, t), v in labels.items():
        covered[yr, t][0] += v
        covered[yr, t][1] += 1
    out = {}
    for (iso2, origin, t) in labels:
        yr = origin - delay
        last = next((j for j in range(1, 27) if (iso2, yr - j, t) in onset), None)
        w = covered.get((yr - 1, t))
        out[iso2, origin, t] = {
            "hist_t1": float((iso2, yr - 1, t) in onset),
            "hist_t23": float(any((iso2, yr - j, t) in onset for j in (2, 3))),
            "hist_log_since": math.log1p(last if last else 27),
            "hist_any5": float(sum((iso2, yr - j, u) in onset for j in range(1, 6) for u in CRISIS_TYPES)),
            "wave_t1": (w[0] / w[1]) if w and w[1] else 0.0,
        }
    return out


def design(labels: dict, macro: dict, hist: dict | None = None):
    """Rows for every labelled cell: keys, the feature matrix (NaN where missing), names."""
    hist = hist or history_features(labels)
    keys = sorted(labels)
    mnames = sorted(next(iter(macro.values())).keys())
    hnames = sorted(next(iter(hist.values())).keys())
    X = np.array([[np.nan if macro.get(k[:2], {}).get(n) is None else macro[k[:2]][n] for n in mnames]
                  + [hist[k][n] for n in hnames] for k in keys], float)
    T = np.array([[k[2] == t for t in CRISIS_TYPES] for k in keys], float)
    return keys, X, T, mnames + hnames


# ── forecasters ───────────────────────────────────────────────────────────────

def _prepare(Xtr, Xte):
    """Standardise on the training rows; missing -> 0 plus a missing indicator per column."""
    import warnings
    with warnings.catch_warnings():                 # a column with no value yet: mean 0, sd 1
        warnings.simplefilter("ignore", RuntimeWarning)
        mu = np.nanmean(Xtr, axis=0)
        sd = np.nanstd(Xtr, axis=0)
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
    mu = np.where(np.isfinite(mu), mu, 0.0)

    def f(X):
        Z = (X - mu) / sd
        miss = np.isnan(Z)
        Z = np.where(miss, 0.0, np.clip(Z, -5, 5))
        keep = np.isnan(Xtr).any(axis=0)
        return np.column_stack([Z, miss[:, keep].astype(float)])
    return f(Xtr), f(Xte)


def expanding_logit(labels: dict, macro: dict, first_fit: int = FIRST_FIT, l2: float = L2,
                    *, history: bool = True, delay: int = 0) -> dict:
    """Ridge logit refitted each year on all earlier years; type intercepts, common slopes."""
    from crisisbench.analysis.recall import _fit_logit
    from crisisbench.analysis.scoring import references
    hist = history_features(labels, delay=delay) if history else {k: {} for k in labels}
    keys, X, T, _ = design(labels, macro, hist)
    y = np.array([labels[k] for k in keys], float)
    yr = np.array([k[1] for k in keys])
    out = dict(references(labels, delay=delay)["country"])
    for t in sorted(set(yr)):
        if t < first_fit:
            continue
        tr, te = yr < t-delay, yr == t
        if not tr.any():
            continue
        Ztr, Zte = _prepare(X[tr], X[te])
        A = np.column_stack([np.ones(tr.sum()), T[tr][:, 1:], Ztr])
        B = np.column_stack([np.ones(te.sum()), T[te][:, 1:], Zte])
        w = _fit_logit(A, y[tr], l2)
        p = 1 / (1 + np.exp(-(B @ w)))
        out.update(zip([keys[i] for i in np.flatnonzero(te)], p.tolist()))
    return out


def expanding_boosting(labels: dict, macro: dict, first_fit: int = FIRST_FIT, seed: int = 0,
                       *, history: bool = True) -> dict | None:
    """Gradient-boosted trees, refitted each year on earlier years (NaN handled by the trees).
    None without scikit-learn."""
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
    except ImportError:
        return None
    from crisisbench.analysis.scoring import references
    keys, X, T, _ = design(labels, macro, None if history else {k: {} for k in labels})
    y = np.array([labels[k] for k in keys], int)
    yr = np.array([k[1] for k in keys])
    XT = np.column_stack([T, X])
    out = dict(references(labels)["country"])
    for t in sorted(set(yr)):
        if t < first_fit:
            continue
        tr, te = yr < t, yr == t
        m = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, l2_regularization=1.0,
                                           min_samples_leaf=40, random_state=seed)
        m.fit(XT[tr], y[tr])
        out.update(zip([keys[i] for i in np.flatnonzero(te)], m.predict_proba(XT[te])[:, 1].tolist()))
    return out


def stack(llm: dict, tabular: dict, labels: dict, first_fit: int = FIRST_FIT, l2: float = 0.1) -> dict:
    """logit p = a + b1 logit(llm) + b2 logit(tabular), fitted each year on earlier years' cells
    both forecast; before `first_fit`, the equal-weight pool."""
    from crisisbench.analysis.recall import _fit_logit
    from crisisbench.analysis.scoring import _logit, pool
    common = sorted(k for k in labels if k in llm and k in tabular)
    eq = pool([llm, tabular])
    out = {}
    for t in sorted({k[1] for k in common}):
        test = [k for k in common if k[1] == t]
        train = [k for k in common if k[1] < t]
        if t < first_fit or len({labels[k] for k in train}) < 2:
            out.update({k: eq[k] for k in test})
            continue
        A = np.column_stack([np.ones(len(train)), _logit([llm[k] for k in train]), _logit([tabular[k] for k in train])])
        w = _fit_logit(A, np.array([labels[k] for k in train], float), l2)
        B = np.column_stack([np.ones(len(test)), _logit([llm[k] for k in test]), _logit([tabular[k] for k in test])])
        out.update(zip(test, (1 / (1 + np.exp(-(B @ w)))).tolist()))
    return out


def all_baselines(labels: dict, macro: dict | None = None) -> dict[str, dict]:
    from crisisbench.analysis.scoring import references
    macro = macro if macro is not None else macro_features()
    refs = references(labels)
    out = {"global": refs["global"], "country": refs["country"], "logit": expanding_logit(labels, macro)}
    b = expanding_boosting(labels, macro)
    if b is not None:
        out["boosting"] = b
    return out


def main(argv=None) -> None:
    import argparse
    from crisisbench.analysis.recall import load_labels
    from crisisbench.analysis.scoring import compare, evaluate
    ap = argparse.ArgumentParser(description="Fit and score the baselines.")
    ap.add_argument("--out", type=Path, default=OUT_DIR / "baselines")
    a = ap.parse_args(argv)
    labels = load_labels()
    base = all_baselines(labels)
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "forecasts.csv").open("w", encoding="utf-8", newline="\n") as fh:
        names = sorted(base)
        fh.write("iso2,year,type," + ",".join(names) + "\n")
        for k in sorted(labels):
            fh.write(f"{k[0]},{k[1]},{k[2]}," + ",".join(f"{base[n][k]:.6f}" for n in names) + "\n")
    rep = {"boosting_available": "boosting" in base, "scores": {}, "scores_from_2005": {}, "vs_country": {}}
    for n, f in base.items():
        rep["scores"][n] = evaluate(f, labels, corp_bands=0)["groups"]
        late = {k: v for k, v in f.items() if k[1] >= FIRST_FIT}
        rep["scores_from_2005"][n] = evaluate(late, labels, corp_bands=0)["groups"]["all"]
        if n != "country":
            rep["vs_country"][n] = compare(late, base["country"], labels)
    (a.out / "scores.json").write_text(json.dumps(rep, indent=1, sort_keys=True, default=float) + "\n",
                                       encoding="utf-8", newline="\n")
    for n in base:
        g = rep["scores_from_2005"][n]
        c = rep["vs_country"].get(n, {})
        print(f"{n:9s} AUC within type {g.get('auc_within_type') or float('nan'):.3f}  log {g['log_score']:.4f}  "
              f"gain vs country {c.get('mean_gain', 0):+.5f} (t2way {c.get('t_twoway') or 0:.2f}, "
              f"panel DM {c.get('panel_dm', {}).get('t') or 0:.2f})")


if __name__ == "__main__":
    main()

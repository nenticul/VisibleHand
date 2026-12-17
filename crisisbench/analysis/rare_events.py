"""Conditional crisis location scores and sharp sparse-leakage sensitivity.

See docs/research/rare_events.md for assumptions. Prospective evidence tests
the reference conditional allocation law, not equality of mean log scores.
This module neither estimates a cutoff nor reads production model results.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math

import numpy as np

from crisisbench.analysis import baselines, scoring
from crisisbench.labels.schema import CRISIS_TYPES


def _logits(p):
    p = np.asarray(p, float)
    if p.ndim != 1 or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("expected finite probabilities in [0,1]")
    p = np.clip(p, scoring.EPS, 1-scoring.EPS)
    return np.log(p) - np.log1p(-p)


def _location(z, event):
    """Log probability of this unordered onset set given its size, O(n*k)."""
    k = int(event.sum())
    if k == 0 or k == len(z):
        return 0.
    if k > len(z)//2:
        return _location(-z, ~event)
    # Coefficient of x^k in product (1 + x exp(z_i)), in log space.
    coef = np.full(k+1, -np.inf)
    coef[0] = 0.
    for a in z:
        coef[1:] = np.logaddexp(coef[1:], coef[:-1] + a)
    return float(z[event].sum() - coef[k])


def conditional_log_score(p, y):
    """One year and crisis type. Inputs must use the same country order."""
    z, y = _logits(p), np.asarray(y)
    if y.shape != z.shape or not len(z) or not np.isin(y, [0, 1]).all():
        raise ValueError("expected aligned binary outcomes")
    return _location(z, y.astype(bool))


def _worst(z, event, budget):
    """Minimum conditional log probability for each at-most budget."""
    n = len(z)
    result = np.zeros(budget + 1)
    if not event.any() or event.all():
        return result
    yes = np.flatnonzero(event)
    no = np.flatnonzero(~event)
    yes = yes[np.argsort(-z[yes])]
    no = no[np.argsort(z[no])]
    lo, hi = _logits([0., 1.])
    for b in range(min(n, budget)+1):
        choices = []
        for j in range(max(0, b-len(no)), min(b, len(yes))+1):
            v = z.copy()
            v[yes[:j]], v[no[:b-j]] = lo, hi
            choices.append(_location(v, event))
        result[b] = min(choices)
    if n < budget:
        result[n+1:] = result[n]
    return result


def _merge(a, b, *, mixture=False):
    """Allocate a common budget across disjoint blocks in log units."""
    op = np.logaddexp if mixture else np.add
    return np.array([op(a[:j+1], b[j::-1]).min() for j in range(len(a))])


def _totals(rows):
    if not rows:
        return {"cells": 0, "onsets": 0, "available": False}
    n = sum(r["cells"] for r in rows)
    k = sum(r["onsets"] for r in rows)
    full = math.fsum(r["gain"] for r in rows)
    loc = math.fsum(r["location"] for r in rows)
    return {"cells": n, "onsets": k, "available": True,
            "informative_blocks": sum(0 < r["onsets"] < r["cells"] for r in rows),
            "total_gain": full, "location_gain": loc, "count_gain": full-loc}


def _summary(years, kinds):
    rows = [r for t in years.values() for r in t["rows"]]
    result = _totals(rows)
    if rows:
        result["log_e"] = math.fsum(t["e"][0] for t in years.values())
        result["by_type"] = {kind: _totals([r for r in rows if r["type"] == kind])
                             for kind in kinds}
    return result


def _dossier_bounds(score, cases):
    """Sharp ordinary-score thresholds for grouped or diffuse odds changes."""
    if not cases:
        return {"available": False}
    ids = {k: j for j, k in enumerate(sorted(cases))}
    group = [ids[k] for k, values in cases.items() for _ in values]
    log_w = np.array([s for values in cases.values() for s in values])
    max_loss = np.maximum(0., log_w-math.log(scoring.EPS))

    def damage(factor):
        losses = max_loss if factor is None else np.minimum(
            max_loss, np.log1p((factor-1)*(-np.expm1(log_w))))
        return np.bincount(group, weights=losses)

    out = {"available": True, "eligible_dossiers": len(ids), "scenarios": []}
    for factor in (1.1, 2., None):
        amounts = np.sort(damage(factor))[::-1]
        first = np.flatnonzero(np.cumsum(amounts) >= score)
        out["scenarios"].append({
            "odds_factor": factor, "worst_total_gain": float(score-amounts.sum()),
            "dossiers_to_erase_lead": 0 if score <= 0 else (int(first[0])+1 if first.size else None)})
    # The entire clipped interval is reachable at this factor.
    lo, hi = 1., ((1-scoring.EPS)/scoring.EPS)**2
    if score <= 0:
        critical = 1.
    elif max_loss.sum() < score:
        critical = None
    else:
        for _ in range(70):
            mid = (lo+hi)/2
            if damage(mid).sum() >= score:
                hi = mid
            else:
                lo = mid
        critical = hi
    out["all_dossiers_break_even_odds_factor"] = critical
    return out


def evaluate(labels, candidate, reference, *, cutoff, budget=10,
             start=baselines.FIRST_FIT, kinds=CRISIS_TYPES):
    """Use complete paired forecasts on the benchmark's buffered population.

    cutoff is an externally specified scenario. Only years <= cutoff can
    be altered. Use the last year to allow contamination everywhere.
    Forecasts are mappings keyed by (country, year, type). No silent dropping.
    """
    kinds = tuple(kinds)
    if (type(cutoff) is not int or type(start) is not int or type(budget) is not int
            or budget < 0 or not kinds or len(set(kinds)) != len(kinds)
            or not set(kinds).issubset(CRISIS_TYPES)):
        raise ValueError("invalid year, budget or crisis types")
    if any(v not in (0, 1) for v in labels.values()):
        raise ValueError("expected binary labels")
    blocks = defaultdict(list)
    for key in sorted(scoring.targets(labels)):
        if key[1] >= start and key[2] in kinds:
            if key not in candidate or key not in reference:
                raise ValueError(f"incomplete paired risk set at {key}")
            if any(isinstance(f[key], (bool, np.bool_)) or not isinstance(
                    f[key], (int, float, np.integer, np.floating)) for f in (candidate,reference)):
                raise ValueError(f"expected numeric probabilities at {key}")
            blocks[key[1], key[2]].append(key)
    if not blocks:
        raise ValueError("empty evaluation")
    years = {}
    loss = []
    dossiers = defaultdict(list)
    for year in sorted({t for t, _ in blocks}):
        rows = []
        loc = np.zeros(budget+1)
        mix = np.full(budget+1, -np.inf)
        for kind in kinds:
            keys = blocks[year, kind]
            if not keys:
                # The preallocated weight on an empty type stays at one.
                mix = np.logaddexp(mix, 0.)
                continue
            z, u = [_logits([f[key] for key in keys]) for f in (candidate, reference)]
            event = np.array([labels[key] for key in keys], bool)
            sign = np.where(event, 1., -1.)
            realized = -np.logaddexp(0., -sign*z)
            gain = float(np.sum(realized + np.logaddexp(0., -sign*u)))
            if year <= cutoff:
                loss.extend(np.maximum(0., realized-math.log(scoring.EPS)))
                for key, value in zip(keys, realized):
                    dossiers[key[:2]].append(value)
                curve = _worst(z, event, budget)
            else:
                curve = np.full(budget+1, _location(z, event))
            curve -= _location(u, event)
            rows.append({"type": kind, "cells": len(keys), "onsets": int(event.sum()),
                         "gain": gain, "location": float(curve[0])})
            loc = _merge(loc, curve)
            mix = _merge(mix, curve, mixture=True)
        # All-neutral years multiply evidence by exactly one, even when
        # logaddexp accumulates a small roundoff error.
        evidence = mix-math.log(len(kinds))
        if not any(0 < row["onsets"] < row["cells"] for row in rows):
            evidence.fill(0.)
        years[year] = {"rows": rows, "loc": loc, "e": evidence}
    full = _summary(years, kinds)
    post = _summary({y: t for y, t in years.items() if y > cutoff}, kinds)
    loc = np.zeros(budget+1)
    log_e = np.zeros(budget+1)
    for t in years.values():
        loc = _merge(loc, t["loc"])
        log_e = _merge(log_e, t["e"])
    damage = np.cumsum([0.] + sorted(loss, reverse=True)[:budget])
    return {"cutoff_scenario": cutoff, "eligible_for_changes": len(loss),
            "full": full, "post": post,
            "dossier_sensitivity": _dossier_bounds(full["total_gain"], dossiers),
            "annual": {str(y): {**_totals(t["rows"]), "log_e": float(t["e"][0])}
                       for y, t in years.items()},
            "minima": [{"budget": b, "total_gain": float(full["total_gain"]-damage[min(b,len(loss))]),
                        "location_gain": float(loc[b]), "log_e": float(log_e[b])}
                       for b in range(budget+1)]}


def rehearsal():
    """Retrospective tabular exercise. Refit the published baseline pair."""
    labels = scoring.load_labels()
    candidate = baselines.expanding_logit(labels, baselines.macro_features())
    reference = scoring.references(labels)["country"]
    report = evaluate(labels, candidate, reference, cutoff=2022, budget=16)
    report["description"] = "Retrospective ridge logit vs country history. No LLM. Total nats."
    report["labels_sha256"] = hashlib.sha256(json.dumps(sorted(labels.items())).encode()).hexdigest()
    report["later_windows"] = {}
    for year in (2023, 2024, 2025):
        alt = evaluate(labels, candidate, reference, cutoff=year, budget=16)
        report["later_windows"][str(year)] = {
            k: alt[k] for k in ("post", "minima", "eligible_for_changes", "dossier_sensitivity")}
    return report


def main():
    print(json.dumps(rehearsal(), sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

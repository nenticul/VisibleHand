"""Exploratory one-intervention sensitivity analysis. No deployment guarantee."""
from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np

from crisisbench.analysis import identification as ident
from crisisbench.analysis.audit import offset_frontier

CAP, ALPHA, PRICE = .05, .05, .01
LIMIT = math.log((1 - ident.EPS) / ident.EPS)


def inputs(model, labels, coverage, draws, seed):
    """Retain aggregate moments only. Pair before stratifying and hold the cuts fixed."""
    if model.cutoff is None:
        return {"available": False, "reason": "no locked cutoff"}
    rows = []
    matched = 0
    for ev, named in sorted(model.tables_named.items()):
        cell = ident._cell(ev)
        masked = model.neutered.get(ev, {})
        for kind in sorted(named.keys() & masked.keys()):
            key = (*cell, kind)
            if key not in labels:
                continue
            matched += 1
            if not np.isfinite(coverage.get(cell, np.nan)):
                continue
            pre = cell[1] <= model.cutoff
            if pre:
                value = 1 - model.reident.get(ev, np.nan)
            else:
                y = labels[key]
                value = ident._ls(ident._logit(named[kind]), y) - ident._ls(ident._logit(masked[kind]), y)
            rows.append((cell, pre, coverage[cell], float(value)))
    out = {"available": False, "matched": matched, "with_coverage": len(rows)}
    if not rows:
        return {**out, "reason": "no covered pairs"}
    cells, pre, cov, values = zip(*rows)
    pre, cov, values = map(np.asarray, (pre, cov, values))
    if not pre.any() or (~pre).sum() < 30:
        return {**out, "reason": "need pre-break pairs and 30 covered post-break cells"}
    cuts = np.quantile(cov[pre], [1/3, 2/3])
    group = np.digitize(cov, cuts)
    masks = [(pre == early) & (group == j) & np.isfinite(values)
             for early in (False, True) for j in range(3)]
    out.update(cuts=cuts.tolist(), counts=[int(s.sum()) for s in masks],
               pre_pairs=int(pre.sum()), draws=draws, seed=seed)
    if not all(s.any() for s in masks):
        return {**out, "reason": "missing post-break gap or pre-break probe stratum"}
    # Collapse repeated crisis types within country-year before resampling.
    units = sorted(set(cells))
    index = {c: i for i, c in enumerate(units)}
    ix = np.array([index[c] for c in cells])
    counts = np.stack([np.bincount(ix[s], minlength=len(units)) for s in masks])
    sums = np.stack([np.bincount(ix[s], values[s], minlength=len(units)) for s in masks])
    out.update(available=True, means=(sums.sum(axis=1) / counts.sum(axis=1)).tolist())
    frame = [ident._cell(e) for e in set(model.raw) | set(model.tables_named)]
    samples = []
    for w in ident.pigeonhole(*zip(*frame), draws, seed):
        weights = np.fromiter(map(w, units), dtype=float)
        den = counts @ weights
        if den.min() > 0:
            samples.append((sums @ weights) / den)
    out["valid_draws"] = len(samples)
    if len(samples) >= max(2, .95 * draws):
        out["se"] = np.std(samples, axis=0, ddof=1).tolist()
    return out


def _frontier(width, exposure):
    if exposure <= 0:
        return {"R": None, "infinite_R": True, "weight": 0.}
    r = width / exposure
    return {"R": r, "infinite_R": False,
            "weight": min(1., PRICE * offset_frontier(r, CAP, alpha=ALPHA))}


def _model(data):
    if not data.get("available"):
        return {"available": False, "reason": data.get("reason", "missing diagnostic inputs")}
    b, v = np.asarray(data["means"], float).reshape(2, 3)
    if not (np.isfinite(b).all() and np.all((0 <= v) & (v <= 1))
            and min(b) >= -LIMIT and max(b) + CAP * max(v) <= LIMIT):
        return {"available": False, "reason": "infeasible response or score support"}
    result = {"available": True, "B": [float(min(b)), float(max(b))],
              "V": [float(min(v)), float(max(v))], **_frontier(float(np.ptp(b)), float(min(v))),
              "valid_draws": data["valid_draws"], "draws": data["draws"], "uncertainty": None}
    if "se" not in data or data["valid_draws"] < max(2, .95 * data["draws"]):
        return {**result, "suppression": "insufficient joint draws"}
    se = np.asarray(data["se"], float)
    if not np.all(np.isfinite(se) & (se > 0)):
        return {**result, "suppression": "degenerate marginal variation"}
    # Project a simultaneous normal rectangle, avoiding a bootstrap of a minimum at ties.
    db, dv = (NormalDist().inv_cdf(1 - .05 / 12) * se).reshape(2, 3)
    bl, bu = b - db, b + db
    vl, vu = np.maximum(0., v - dv), np.minimum(1., v + dv)
    if min(bl) < -LIMIT or max(bu) + CAP * max(vu) > LIMIT:
        return {**result, "suppression": "rectangle exceeds score support"}
    narrow = _frontier(float(max(0., max(bl) - min(bu))), float(min(vu)))
    wide = _frontier(float(max(bu) - min(bl)), float(min(vl)))
    result["uncertainty"] = {
        "B_outer": [float(min(bl)), float(max(bu))], "V_outer": [float(min(vl)), float(max(vu))],
        "R": [narrow["R"], wide["R"]], "weight": [wide["weight"], narrow["weight"]]}
    return result


def diagnose(results: dict) -> dict:
    """Pure mapping from production results.json, ignoring any earlier diagnostic."""
    return {"status": "exploratory conditional limit, not a deployment certificate",
            "M": CAP, "alpha": ALPHA, "P_over_beta": PRICE,
            "weight_allowing_invisible_route": 0.,
            "models": {name: _model(row.get("diagnostic_inputs", {}))
                       for name, row in results["models"].items()}}

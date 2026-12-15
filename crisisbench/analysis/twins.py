"""Controlled experimental audit channels and benchmark sensitivity.

The exposure law is imposed on saved predictions. There is no trained LLM
here. Every outcome-dependent branch executes only after the clean refits.
"""
from __future__ import annotations

import math

import numpy as np

from crisisbench.analysis import baselines, portfolio, scoring
from crisisbench.universe import BY_ISO2

# Full, remove history, remove WEO, remove both. The first column is implicit.
RESPONSES = np.array([[1., 0., 1.], [0., 1., 1.]])
MENUS = {"History": [0], "WEO": [1], "Both": [2], "Separate": [0,1], "All": [0,1,2]}
PENALTIES = (.1, 1., 10., 100.)
CAP = .05
ALPHA = .05
FINE_RATIO = .01


def inject(probabilities, outcomes, gains):
    """Allocate the same log-score increments across channels wherever they survive."""
    p = np.clip(np.asarray(probabilities, float), scoring.EPS, 1-scoring.EPS)
    y = np.asarray(outcomes)
    g = np.asarray(gains, float)
    if (p.shape != (len(y), 4) or y.ndim != 1 or not np.isin(y, [0, 1]).all()
            or g.shape != (len(y), 2) or not np.isfinite(p).all()
            or not np.isfinite(g).all() or np.min(g) < 0):
        raise ValueError("invalid forecast matrix, labels or memory allocation")
    increments = g @ np.column_stack([np.ones(2), 1-RESPONSES])
    realized = np.where(y[:,None], p, 1-p)
    if np.any(increments > np.log((1-scoring.EPS)/realized)+1e-12):
        raise ValueError("requested dose exceeds available headroom")
    updated = realized*np.exp(increments)
    return np.where(y[:,None], updated, 1-updated)


def twins(p, y):
    """Exercise three dose levels and pure or mixed strategic allocations."""
    y = np.asarray(y)
    loss = scoring.loss(p, y[:,None])
    gap = loss[:,1:] - loss[:,:1]
    room = np.maximum(0., np.min(loss, axis=1)+math.log1p(-scoring.EPS))
    error = 0.
    if room.mean() < CAP:
        raise ValueError("insufficient common score headroom for configured doses")
    for x in (.001,.01,CAP):
        for share in (0., .5, 1.):
            g = (x*room/room.mean())[:,None] * np.array([share, 1-share])
            updated = scoring.loss(inject(p, y, g), y[:,None])
            change = updated[:,1:] - updated[:,:1] - gap
            error = max(error, float(abs(change.mean(axis=0) - g.mean(axis=0) @ RESPONSES).max()),
                        abs(float((loss[:,0]-updated[:,0]).mean()) - x))
    return {"gaps": gap.mean(axis=0).tolist(), "headroom": float(room.mean()), "max_error": error}


def calibration(labels, macro, keys):
    """Refit historical controls and measure variation over regularization settings."""
    news = {k: {n: v for n, v in d.items() if n.startswith("gdelt_")} for k, d in macro.items()}
    y = np.array([labels[k] for k in keys])
    records = []
    for penalty in (*PENALTIES, None):
        columns = []
        for features, history in ((macro,True), (macro,False), (news,True), (news,False)):
            pred = (baselines.expanding_logit(labels, features, l2=penalty, history=history)
                    if penalty is not None else baselines.expanding_boosting(labels, features, history=history))
            if pred is None:
                raise RuntimeError("The audit transfer experiment requires scikit-learn")
            columns.append([pred[k] for k in keys])
        records.append({"penalty": penalty, **twins(np.column_stack(columns), y)})
    tree = records.pop()
    b = np.array([r["gaps"] for r in records])
    tree["distance"] = portfolio.distance(b, tree["gaps"])
    tree["projected"] = {}
    tree["padded_limits"] = {}
    cases = []
    for r in (0., .0005, .002):
        for name, ix in MENUS.items():
            opt = portfolio.design(b[:,ix], RESPONSES[:,ix], radius=r, cap=CAP, alpha=ALPHA)
            row = {"menu": name, "radius": r, **opt, "limit_weight": min(1.,opt["slope"]*FINE_RATIO)}
            if opt["contrast"] is not None:
                q = np.array(opt["contrast"])
                if r == 0:
                    z = float(np.array(tree["gaps"])[ix] @ q)
                    tree["projected"][name] = {"value": z, "min": opt["low"], "max": opt["high"]}
                    padded = portfolio.design(b[:,ix], RESPONSES[:,ix], radius=tree["distance"], cap=CAP)
                    tree["padded_limits"][name] = min(1., FINE_RATIO*padded["slope"])
                # All differences share the first report. The coefficient vector
                # (sum q, -q) sums to zero, giving a sharp support bound.
                bound = math.log((1-scoring.EPS)/scoring.EPS)*(abs(q.sum()) + abs(q).sum())/2
                t = portfolio.threshold(len(keys), bound, opt["low"], opt["high"], CAP, ALPHA)
                row.update(bound=float(bound), finite=t, finite_weight=min(1.,t["slope"]*FINE_RATIO))
            else:
                row["finite_weight"] = 0.
            if r == 0:
                # The equal mix is feasible. A blind channel is already covered by
                # the zero asymptotic upper bound in the single-removal rows.
                upper = portfolio.directional_upper(
                    len(keys), math.log((1-scoring.EPS)/scoring.EPS),
                    min(b[:,ix], key=portfolio.span), RESPONSES[:,ix].mean(axis=0), CAP, ALPHA)
                row["finite_upper"] = min(row["limit_weight"], FINE_RATIO*upper)
                row["finite_lower"] = max([row["finite_weight"]] + [
                    x["finite_weight"] for x in cases
                    if x["radius"] == 0 and set(MENUS[x["menu"]]).issubset(ix)])
                if row["finite_upper"] + 1e-10 < row["finite_lower"]:
                    raise ArithmeticError("contradictory contract bounds")
            cases.append(row)
    return {"honest": records, "transfer": tree, "menus": cases, "responses": RESPONSES.tolist(),
            "draws": len(keys), "cap": CAP, "alpha": ALPHA, "fine_ratio": FINE_RATIO}


def _cross(gains, deficit):
    if deficit < 0:
        return 0
    i = int(np.searchsorted(np.cumsum(gains), deficit, side="right"))
    return i+1 if i < len(gains) else None


def ranking(keys, labels, ref, challenger, coverage, score="log", fraction=1.):
    """Smallest budget reversing the comparison. Random columns are in expectation."""
    if not keys or score not in ("log","brier") or not 0 < fraction <= 1:
        raise ValueError("invalid score, dose or sample")
    y = np.array([labels[k] for k in keys])
    p = np.clip([ref[k] for k in keys], scoring.EPS, 1-scoring.EPS)
    loss = scoring.loss(p,y,score)
    diff = loss-scoring.loss([challenger[k] for k in keys],y,score)
    deficit = float(diff.sum())
    room = np.maximum(0., loss-scoring.loss(p+fraction*(y-p),y,score))
    onsets = room[y==1]
    order = np.argsort(-np.array([coverage[k[:2]] for k in keys]), kind="stable")
    # Randomly break ties in coverage in expectation, including within a dossier.
    c = np.array([coverage[k[:2]] for k in keys])[order]
    _, first, counts = np.unique(-c, return_index=True, return_counts=True)
    by_news = np.repeat(np.add.reduceat(room[order],first)/counts,counts)
    by_year = {}
    for year in sorted({k[1] for k in keys}):
        keep = np.array([k[1] != year for k in keys])
        by_year[year] = _cross(np.sort(room[keep])[::-1], float(diff[keep].sum()))
    return {"n": len(keys), "onsets": int(y.sum()), "score": score, "fraction": fraction,
            "deficit": deficit, "oracle": _cross(np.sort(room)[::-1],deficit),
            "uniform": _cross(np.full(len(keys), room.mean()),deficit),
            "events": _cross(np.full(len(onsets), onsets.mean()),deficit) if len(onsets) else None,
            "news": _cross(by_news,deficit), "drop_evaluation_year": by_year}


def stress(labels, macro, forecasts, keys):
    cov = {k: v["gdelt_coverage"] if v["gdelt_coverage"] is not None else -math.inf
           for k, v in macro.items()}
    ref = forecasts["country"]
    logit = forecasts["logit"]
    def case(sub=keys, **kwargs):
        return ranking(sub, labels, ref, logit, cov, **kwargs)
    result = {"Full": case(), "Half pull": case(fraction=.5), "Tenth pull": case(fraction=.1),
              "Brier": case(score="brier")}
    for name, group in (("Legacy","visiblehand"), ("Rule","rule")):
        result[name] = case([k for k in keys if BY_ISO2[k[0]].group == group])
    result["No currency"] = case([k for k in keys if k[2] != "currency"])
    complete = {c for c in BY_ISO2 if all((c,y,"currency") in labels for y in range(2000,2026))}
    result["Complete currency"] = case([k for k in keys if k[2]!="currency" or k[0] in complete])
    result["Boost vs logit"] = ranking(keys, labels, forecasts["boosting"], logit, cov)
    return result


def refits(labels, macro, stripped):
    """Rebuild histories, coefficient fits, reference and buffer without changing labels on disk."""
    scenarios = [
        ("Baseline", {}, 0, False, 2),
        ("Omit LB exception", {("LB",2020,"currency"): 0}, 0, False, 2),
        ("Move VE to 2017", {("VE",2016,"default"): 0, ("VE",2017,"default"): 1}, 0, False, 2),
        ("No WGI", {}, 0, True, 2),
        ("No WGI, one year", {}, 1, True, 2),
        ("No WGI, two years", {}, 2, True, 2),
        ("Two years, no buffer", {}, 2, True, 0),
    ]
    rows = []
    for name, updates, delay, drop, buffer in scenarios:
        if any(labels.get(k) != 1-y for k,y in updates.items()):
            raise ValueError("review the exception sensitivities after changing labels")
        study = {**labels, **updates}
        logit = baselines.expanding_logit(study, stripped if drop else macro, delay=delay)
        ref = scoring.references(study, delay=delay)["country"]
        logit = {k:p for k,p in logit.items() if k[1] >= 2005}
        target = scoring.targets(study, buffer)
        keys = sorted(set(target) & set(logit))
        y = [target[k] for k in keys]
        room = scoring.loss([ref[k] for k in keys],y) + math.log1p(-scoring.EPS)
        result = scoring.compare(logit,ref,study,buffer=buffer)
        rows.append({"name": name, "delay": delay, "buffer": buffer, "no_wgi": drop, "n": len(keys),
                     "events": sum(y), "gain": result["mean_gain"], "se": result["se_twoway"],
                     "oracle": _cross(np.sort(np.maximum(room,0.))[::-1], result["mean_gain"]*len(keys))})
    return rows

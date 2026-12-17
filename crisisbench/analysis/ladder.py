"""Audit exposure weights and break support in the historical release ladder.

Only annual sufficient statistics enter this calculation. A balanced set of
matched cases across rungs is essential. The imputation estimate is a separate
estimand with positive weights on discordant exposed cells. It extrapolates
a clean relative trend and can be very noisy.
"""
from __future__ import annotations

import numpy as np

from crisisbench.analysis import recall


def contrasts(years, counts, cutoffs, trends=True, window=6):
    """Return coefficient weights on the rung-by-year matrix of mean scores."""
    t, n, c = np.asarray(years), np.asarray(counts,float), np.asarray(cutoffs)
    if (t.ndim != 1 or t.shape != n.shape or c.ndim != 1 or len(c) < 2
            or not np.isfinite(n).all() or np.any(n < 0) or np.any(np.diff(t) <= 0)
            or not np.isfinite(c).all() or not np.isfinite(t).all()):
        raise ValueError("invalid year, weight or cutoff vectors")
    n = np.where(t > c.min()-window, n, 0.)
    exposed = (t[None,:] <= c[:,None]).astype(float)
    if not n.sum() or len(set(c)) < 2:
        return None
    centered = t.astype(float)-float(t[-1])
    # Within each matched case the rung weights are identical. Residualizing
    # first across releases leaves just a weighted time regression per release.
    x = exposed-exposed.mean(axis=0)
    x -= np.average(x, axis=1, weights=n)[:,None]
    if trends:
        z = centered-np.average(centered, weights=n)
        ss = n @ (z*z)
        if ss <= 1e-12:
            return None
        x -= ((x @ (n*z))/ss)[:,None]*z
    denom = float(np.sum(n*x*x))
    if denom < 1e-10:
        return None
    pooled = n*x/denom
    # For each ordered early/late pair, use years after both breaks to
    # extrapolate the honest release gap into the discordant years.
    acc = np.zeros_like(pooled)
    mass = 0.
    pairs = 0
    for j, later in enumerate(c):
        post = n*(t>later)
        if np.count_nonzero(post) < 3:
            continue
        z = centered-np.average(centered,weights=post)
        ss = post @ (z*z)
        for i, earlier in enumerate(c):
            if earlier >= later:
                continue
            mid = n*((t>earlier)&(t<=later))
            if not mid.sum():
                continue
            contrast = mid - post*(mid.sum()/post.sum())
            if trends:
                contrast -= post*z*((mid @ z)/ss)
            acc[j] += contrast
            acc[i] -= contrast
            mass += mid.sum()
            pairs += 1
    return {"pooled": pooled, "paired": acc/mass if mass else None,
            "exposed": exposed, "pairs": pairs, "pair_cells": float(mass)}


def describe(weights, scores=None):
    """Summarize weights, including sharp box sensitivity and a sign counterexample."""
    if weights is None:
        return {"available": False}
    exposed = weights["exposed"]
    out = {"pairs": weights["pairs"], "pair_cells": weights["pair_cells"], "available": True}
    for name in ("pooled","paired"):
        w = weights[name]
        if w is None:
            out[name] = {"available": False}
            continue
        effects = w*exposed
        if not np.isclose(effects.sum(),1.) or not np.allclose(w.sum(axis=0),0.):
            raise ArithmeticError("invalid exposure normalization")
        sensitivity = float(abs(w).sum())
        item = {"available": True, "negative_mass": float(-np.minimum(effects,0.).sum()),
                "sensitivity": sensitivity, "weight_sum": float(effects.sum()),
                "absolute_always_exposed_weight": float(abs(effects[:,exposed.min(axis=0)>0]).sum()),
                "weights": w.tolist()}
        if scores is not None:
            if np.shape(scores) != w.shape or not np.isfinite(scores).all():
                raise ValueError("expected complete matched annual means")
            item["estimate"] = float(np.sum(w*scores))
            item["break_even_departure"] = abs(item["estimate"])/sensitivity
        out[name] = item
    return out


def resample_breaks(scores, probes, labels, draws=1999, seed=18, strict=True, min_segment=3):
    """Re-estimate breaks and ladder slopes on matched country/year draws.

    scores[name] maps (country, year, type) to realized log score.
    probes[name] are recall.scored rows with a fixed blind prediction.
    All rungs must have a supported break (min_segment years on each side) in
    the full sample and again in a draw. Unavailable draws stay missing. This sensitivity conditions on the
    estimated blind benchmark. Break selection is nonregular, so no p-values
    or confidence claims are assigned to the resampled slopes.
    """
    names = sorted(scores)
    if len(names) < 2 or set(scores) != set(probes) or draws < 1:
        raise ValueError("need matching scores and probes on at least two releases")
    keys = sorted(set(labels).intersection(*(set(scores[k]) for k in names)))
    if not keys:
        return {"available": False, "reason": "no common forecast cells"}
    cs = {s:i for i,s in enumerate(sorted({k[0] for k in labels}))}
    ts = {t:i for i,t in enumerate(sorted({k[1] for k in labels}))}
    years = np.array(list(ts))
    C,T,J = len(cs),len(ts),len(names)
    count = np.zeros((C,T))
    total = np.zeros((J,C,T))
    # Keep probe availability separate from forecast availability.
    cells = np.zeros((J,2,C,T))
    lift = np.zeros_like(cells)
    for k in keys:
        c,t = cs[k[0]], ts[k[1]]
        count[c,t] += 1
        total[:,c,t] += [scores[name][k] for name in names]
    for j,name in enumerate(names):
        seen = set()
        for r in probes[name]:
            key = (r["iso2"],r["year"],r["type"])
            if key in seen or key not in labels or labels[key] != r["y"]:
                raise ValueError("duplicate or misaligned probe")
            seen.add(key)
            ix = (j,int(r["y"]),cs[key[0]],ts[key[1]])
            cells[ix] += 1
            lift[ix] += r["p"]-r["p0"]-r["q"]+r["q0"]
    if not np.isfinite(total).all() or not np.isfinite(lift).all():
        raise ValueError("nonfinite inputs")

    def fit(wc,wt):
        def weighted(arr):
            return np.einsum("...ct,c->...t",arr,wc)
        n = weighted(cells)
        gaps = np.diff(weighted(lift)/np.maximum(1,n),axis=1)[:,0,:]
        precision = wt*np.prod(n,axis=1)/np.maximum(1,n.sum(axis=1))
        fits = [recall.step_fit(years,gaps[j],precision[j],min_segment=min_segment) for j in range(J)]
        cuts = [f["cutoff"] if f["cutoff"] is not None and
                (not strict or f["scan_p_gaussian"] <= .05/J) else None for f in fits]
        if None in cuts or len(set(cuts)) < 2:
            return cuts, None
        counts = weighted(count)
        w = contrasts(years,counts*wt,cuts)
        if w is None:
            return cuts, None
        means = weighted(total)/np.maximum(counts,1.)
        return cuts, {k:float(np.sum(w[k]*means)) if w[k] is not None else None
                      for k in ("pooled","paired")}

    cuts, original = fit(np.ones(C), np.ones(T))
    out = {"models": names, "cutoffs": cuts, "available": original is not None,
           "matched_cells":len(keys), "strict":strict, "min_segment":min_segment, "seed":seed, "point":original,
           "conditional_on_blind":True}
    if original is None:
        return {**out, "reason":"unsupported breaks or insufficient variation"}
    rng = np.random.default_rng(seed)
    values = {"pooled":[], "paired":[]}
    unchanged = 0
    for _ in range(draws):
        sample, result = fit(rng.multinomial(C,np.ones(C)/C),rng.multinomial(T,np.ones(T)/T))
        unchanged += int(sample == cuts)
        if result is not None:
            for name in values:
                if result[name] is not None:
                    values[name].append(result[name])
    out.update(draws=draws, unchanged=unchanged)
    for name,x in values.items():
        keep = len(x) >= .95*draws and len(x) > 1 and original[name] is not None
        out[name] = {"valid":len(x), "diagnostic_sd":float(np.std(x,ddof=1)) if keep else None}
    return out


def stress(labels, simulations=1000, seed=2701, min_segment=3):
    """Known designs and synthetic probe noise, conditional on actual yearly counts.
    min_segment is the support rule: supported years required on each side of a break."""
    years = np.array(sorted({k[1] for k in labels}))
    n = np.array([sum(k[1]==t for k in labels) for t in years])
    y = np.array([sum(a for k,a in labels.items() if k[1]==t) for t in years])
    precision = y*(n-y)/n
    designs = {}
    for name, cuts in (("Interior", [2017,2019,2020,2021,2022]),
                       ("Close", [2020,2020,2021,2022,2022]),
                       ("Late", [2022,2023,2023,2024,2024])):
        w = contrasts(years,n,cuts)
        out = describe(w)
        out["cutoffs"] = cuts
        designs[name] = out
    # Simulate annual excess recall gaps. This is a reduced-form diagnostic,
    # not calibration to LLM outputs. Zero-event years have zero precision.
    rng = np.random.default_rng(seed)
    noise = rng.normal(size=(simulations,len(n))) * (.10/np.sqrt(np.maximum(precision,1e-12)))
    cases = []
    for cut in (None,2019,2021,2022,2023,2024):
        signal = np.zeros(len(n)) if cut is None else .10*(years<=cut)
        counts = {"exact":0,"other":0,"edge":0,"none":0,"strict_exact":0,"strict_other":0}
        for path in noise + signal:
            r = recall.step_fit(years,path,precision,min_segment=min_segment)
            if r["cutoff"] is None:
                counts["edge" if "unsupported_break" in r else "none"] += 1
            else:
                category = "exact" if cut == r["cutoff"] else "other"
                counts[category] += 1
                if r["scan_p_gaussian"] <= .05/5:
                    counts["strict_"+category] += 1
        cases.append({"cut":cut,**counts})
    return {"years":years.tolist(),"cells":n.tolist(),"events":y.tolist(),
            "seed":seed,"simulations":simulations,"min_segment":min_segment,"designs":designs,"probe":cases}

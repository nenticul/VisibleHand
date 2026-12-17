"""Pre-freeze diagnostics. Synthetic assignments and probes, no returned forecasts."""
from __future__ import annotations

import json
import math
import numpy as np

from crisisbench.analysis import identification, recall, scoring, implant
from crisisbench.implant import design


def primary(labels, trials=500, draws=1999):
    """The unadjusted contrast, as registered until 17 December (see `adjusted`).
    Fixed potential log scores under randomly permuted within-year assignment.
    Use the country reference to retain the observed rare-event tail. Compare
    the registered interval with the actual randomization dispersion.
    """
    refs = scoring.references(labels)["country"]
    cells = design.frame(labels, 2005, 2025)
    arms = design.assign(cells, 27)
    n = len(cells)
    index = {k:i for i,k in enumerate(cells)}
    units = np.zeros((n, 3))
    for k,v in labels.items():
        if k[:2] in index:
            u = np.clip(refs[k], .001, .999)
            units[index[k[:2]]] += [1, v, np.log(u if v else 1-u)]
    counts, events, score = units.T
    z = np.array([arms[k] == "outcome" for k in cells])
    rng = np.random.default_rng(20261217)
    cs, ys = zip(*cells)
    weights = np.array([[f(k) for k in cells] for f in identification.pigeonhole(cs, ys, draws, 18)], float)
    year = np.array(ys)
    random = np.zeros((n, trials))
    for y in sorted(set(ys)):
        same = year == y
        random[same] = rng.random((same.sum(),trials)).argsort(axis=0) < same.sum()//2

    def diff(w, a):
        cases = w @ (counts[:,None]*a)
        total = w @ (score[:,None]*a)
        return total/cases - ((w @ score)[:,None]-total)/((w @ counts)[:,None]-cases)

    point = diff(np.ones((1,n)), random)[0]
    sd = diff(weights, random).std(axis=0, ddof=1)
    actual = diff(np.ones((1,n)), z[:,None])[0,0]
    actual_sd = diff(weights, z[:,None]).std(ddof=1)
    result = {"trials":trials, "bootstrap":draws, "fixed_reference":float(actual),
              "fixed_se":float(actual_sd), "randomization_sd":float(point.std(ddof=1)),
              "mean_se":float(sd.mean()), "arms":{}}
    for arm, mask in (("outcome",z),("placebo",~z)):
        result["arms"][arm] = {"onsets":int(events[mask].sum()),"cells":int(counts[mask].sum())}
    # A shift proportional to available headroom keeps every synthetic
    # realized probability within the clipped score range.
    result["scenarios"] = []
    for fraction, survive in ((0.,0.),(.25,0.),(.5,0.),(.5,.4),(1.,1.)):
        def gap(w, a, share):
            mean = (w @ (score[:,None]*a))/(w @ (counts[:,None]*a))
            return share*(math.log(.999)-mean)
        if fraction:
            extra = gap(np.ones((1,n)), random, fraction)[0]
            x = point + extra
            g = point + survive*extra
            plain = diff(weights, random)
            change = gap(weights, random, fraction)
            sx = (plain+change).std(axis=0, ddof=1)
            sg = (plain+survive*change).std(axis=0, ddof=1)
        else:
            x = g = point
            sx = sg = sd
        passed = x > implant.Z95*sx
        reject = (np.abs(g) > implant.Z95*sg) & (sg > 0)
        result["scenarios"].append({"fraction":fraction,"survives":survive,
                                    "gated_in":int(passed.sum()),"reject_before_gate":int(reject.sum()),
                                    "reject_and_pass":int((reject & passed).sum())})
    return result


def adjusted(labels, trials=500, draws=1999, seed=20261218):
    """The registered primary, which subtracts the original model's score, beside the unadjusted
    contrast it replaced and a regression-adjusted one. Both models start from the country reference.
    On the logit scale every cell has a skill common to both models (SD 0.7), every reply its own
    noise, and training moves country-years unevenly. "own" forecasts keep 30% of the reference and
    add an independent component, so the original model says little about the adapter.
    Outcome cells move `fraction` of the way to log(.999), and `survives` of that under masking."""
    refs = scoring.references(labels)["country"]
    cells = design.frame(labels, 2005, 2025)
    index = {k:i for i,k in enumerate(cells)}
    keys = sorted(k for k in labels if k[:2] in index)
    unit = np.array([index[k[:2]] for k in keys])
    event = np.array([labels[k] for k in keys]) == 1
    p = np.clip([refs[k] for k in keys], .001, .999)
    logit = np.log(p/(1-p))
    n, m = len(cells), len(keys)
    cs, ys = zip(*cells)
    year = np.array(ys)
    weights = np.vstack([np.ones(n), [[f(k) for k in cells] for f in
                                      identification.pigeonhole(cs, ys, draws, 18)]])

    def score(x):
        q = np.clip(1/(1+np.exp(-x)), .001, .999)
        return np.log(np.where(event, q, 1-q))

    def contrast(sums, method):
        fit = []
        centre = (sums[0][2]+sums[1][2])/(sums[0][0]+sums[1][0])
        for total, a, b, bb, ab in sums:
            a, b, bb, ab = a/total, b/total, bb/total, ab/total
            slope = {"unadjusted":0., "subtracted":1.}.get(method)
            if slope is None:
                slope = (ab-a*b)/(bb-b*b)
            fit.append(a - slope*(b-centre))
        return fit[0]-fit[1]

    out = []
    for label, noise, uneven, own in (("close", .6, .5, 0.), ("noisy", 1., .5, 0.),
                                      ("uneven", .6, 1.5, 0.), ("unrelated", 1., 1.5, 1.5)):
        for fraction, survives in ((.5,0.), (.5,.2), (.5,.4)):
            rng = np.random.default_rng(seed)
            units = np.zeros((2, 2, 5, n, trials))        # condition, arm, moment
            for t in range(trials):
                arm = np.zeros(n)
                for y in sorted(set(ys)):
                    same = np.flatnonzero(year == y)
                    arm[rng.permutation(same)[:len(same)//2]] = 1
                z = arm[unit]
                common = logit + rng.normal(0, .7, m)
                level = (.3 if own else 1.)*common - .3 + rng.normal(0, uneven, n)[unit] + rng.normal(0, own, m)
                for c, move in enumerate((fraction, fraction*survives)):
                    b = score(common + rng.normal(0, noise, m))
                    a = score(level + rng.normal(0, noise, m))
                    a = a + z*move*(math.log(.999)-a)
                    for side, w in enumerate((z, 1-z)):
                        for j, v in enumerate((w, w*a, w*b, w*b*b, w*a*b)):
                            units[c,side,j,:,t] = np.bincount(unit, weights=v, minlength=n)
            sums = np.einsum("di,csjit->csjdt", weights, units)
            for method in ("unadjusted", "subtracted", "regression"):
                x, g = (contrast(s, method) for s in sums)
                sx, sg = x[1:].std(axis=0, ddof=1), g[1:].std(axis=0, ddof=1)
                gate = x[0] > implant.Z95*sx
                out.append({"forecasts":label, "noise":noise, "uneven":uneven, "own":own, "fraction":fraction,
                            "survives":survives, "method":method, "trials":trials, "gated_in":int(gate.sum()),
                            "reject_and_pass":int((gate & (np.abs(g[0]) > implant.Z95*sg)).sum()),
                            "mean_gain":float(g[0].mean()), "randomization_sd":float(g[0].std(ddof=1)),
                            "mean_se":float(sg.mean())})
    return out


def dating(labels, trials=1000):
    years = np.array(sorted({k[1] for k in labels}))
    n = np.array([sum(k[1]==t for k in labels) for t in years])
    y = np.array([sum(v for k,v in labels.items() if k[1]==t) for t in years])
    h = y*(n-y)/n
    rng = np.random.default_rng(27)
    out = []
    for serial in (0., .65):
        noise = rng.normal(size=(trials,5,len(years)))
        for j in range(1,len(years)):
            noise[:,:,j] = serial*noise[:,:,j-1] + math.sqrt(1-serial**2)*noise[:,:,j]
        for cut in (None,2023,2024):
            path = .10*noise/np.sqrt(np.maximum(h,1))
            if cut:
                path += .10*(years<=cut)
            for minimum in (2,3):
                kept = []
                for series in path.reshape(-1,len(years)):
                    r = recall.step_fit(years,series,h,minimum)
                    c = r["cutoff"]
                    kept.append((c or 0, bool(c and r["scan_p_gaussian"] <= .01)))
                dates, strict = np.array(kept).T
                dates = dates.reshape(trials,5)
                out.append({"ar":serial,"cut":cut,"minimum":minimum,"panels":trials,
                            "any_strict":int(strict.reshape(trials,5).any(axis=1).sum()),
                            "any_dated":int(dates.any(axis=1).sum()),
                            "spurious_stagger":sum(len(set(row)-{0})>=2 for row in dates),
                            "exact_rungs":int((dates==cut).sum()) if cut else None})
    return out


if __name__ == "__main__":
    labels = scoring.load_labels()
    print(json.dumps({"primary":primary(labels),"adjusted":adjusted(labels),"dating":dating(labels)}, indent=2, allow_nan=False))

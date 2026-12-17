"""Pre-freeze diagnostics. Synthetic assignments and probes, no returned forecasts."""
from __future__ import annotations

import json
import math
import numpy as np

from crisisbench.analysis import identification, recall, scoring, implant
from crisisbench.implant import design


def primary(labels, trials=500, draws=1999):
    """Fixed potential log scores under randomly permuted within-year assignment.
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
    print(json.dumps({"primary":primary(labels),"dating":dating(labels)}, indent=2, allow_nan=False))

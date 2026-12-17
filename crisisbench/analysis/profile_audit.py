"""Reproduce the standalone fingerprinting diagnostic. No production writes or inference.

From the repo root, use the isolated interpreter with a trusted workspace path as
in docs/research/numerical_fingerprinting.md. Output is aggregate JSON on stdout.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict

import numpy as np

from crisisbench.analysis import baselines, scoring
from crisisbench.labels.schema import CRISIS_TYPES
from crisisbench.transforms import profiles


def oracle(mapping, targets, grid=profiles.DEFAULT, odds=None):
    """Best *static* score achievable on this table even with every outcome in hand.

    For a stochastic channel, optimise expected log score over the output code.
    No realised noise, per-case keys or labels may reach the forecaster.
    """
    k = len(profiles.centres(grid))
    channel = profiles.channel_matrix(k, odds)
    groups = defaultdict(lambda: np.zeros((2, k)))
    for (country, year, kind), y in targets.items():
        code = mapping.get((country, year))
        if type(code) is not int or not 0 <= code < k or kind not in CRISIS_TYPES or y not in (0, 1):
            raise ValueError("invalid or unmatched profile or target")
        # A boolean index is a mask in NumPy, not a row number.
        groups[kind][int(y), code] += 1
    if not groups:
        raise ValueError("empty score sample")
    total = pooled = 0.
    for table in groups.values():
        no, yes = table @ channel
        n = no + yes
        rate = np.divide(yes, n, out=np.zeros_like(n), where=n > 0)
        p = np.clip(rate, scoring.EPS, 1-scoring.EPS)
        q = np.clip(yes.sum()/n.sum(), scoring.EPS, 1-scoring.EPS)
        total += float(yes @ np.log(p) + no @ np.log1p(-p))
        pooled += float(yes.sum()*math.log(q) + no.sum()*math.log1p(-q))
    return {"max_mean_log_score": total/len(targets),
            "gain_over_type_only_oracle": (total-pooled)/len(targets)}


def _fit(labels, points):
    features = {cell: {"macro": float(x[0]), "political": float(x[1])}
                for cell, x in points.items()}
    f = baselines.expanding_logit(labels, features, history=False)
    return {key: p for key, p in f.items() if key[1] >= baselines.FIRST_FIT}


def _compare(f, ref, labels):
    c = scoring.compare(f, ref, labels)
    return {k: c[k] for k in ("n", "mean_gain", "se_twoway")}


def evaluate(macro, labels, grids=((2, 2), profiles.DEFAULT, (4, 4))):
    targets = {key: v for key, v in scoring.targets(labels).items()
               if key[1] >= baselines.FIRST_FIT}
    null = _fit(labels, {cell: (0., 0.) for cell in macro})
    _, points = profiles.encode(macro)
    continuous = _fit(labels, points)
    report = {"version": 1, "unit": "nats per buffered cell",
              "scored": len(targets), "onsets": sum(targets.values()),
              "continuous_vs_type_only": _compare(continuous, null, labels), "grids": {}}
    for grid in grids:
        mapping, _ = profiles.encode(macro, grid)
        prompts = profiles.public_prompts(grid)
        if len(set(prompts)) != len(prompts):
            raise ValueError("profile captions collide")
        centres = profiles.centres(grid)
        coded = {cell: centres[j] for cell, j in mapping.items()}
        pred = _fit(labels, coded)
        mass = Counter((year, j) for (_, year), j in mapping.items())
        if len(set(mass.values())) != 1:
            raise ValueError("unbalanced assignment")
        # A known event type and buffer eligibility can change the prior.
        # The same public codebook applies in every evaluation.
        filtered, onset_only = {}, {}
        for kind in CRISIS_TYPES:
            subset = {(c, y): mapping[c, y] for c, y, t in targets if t == kind}
            if subset:
                filtered[kind] = profiles.audit(subset, grid)
                events = {cell: j for cell, j in subset.items() if targets[(*cell, kind)]}
                if events:
                    onset_only[kind] = profiles.audit(events, grid)
        report["grids"]["x".join(map(str, grid))] = {
            "profiles": len(prompts), "per_year_per_profile": min(mass.values()),
            "prompt_sha256": hashlib.sha256(json.dumps(prompts).encode()).hexdigest(),
            "full_panel": profiles.audit(mapping, grid), "buffered_by_type": filtered,
            "known_onset_by_type": onset_only,
            "rms_rank_distortion": float(np.sqrt(np.mean([
                (points[cell] - coded[cell])**2 for cell in mapping]))),
            "coded_vs_type_only": _compare(pred, null, labels),
            "coded_vs_continuous": _compare(pred, continuous, labels),
            "static_oracle": oracle(mapping, targets, grid),
            "odds_9": {"full_panel": profiles.audit(mapping, grid, odds=9),
                       "static_oracle": oracle(mapping, targets, grid, odds=9)}}
    return report


def main():
    report = evaluate(baselines.macro_features(), scoring.load_labels())
    print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

"""Analysis of the randomized memory implants (docs/research/implant.md).

For an adapter and a masking condition c, let s_c(k) be the clipped log score of cell k. Country-years
were randomized to an outcome arm and a placebo arm, so for each intervention j (a pair of consecutive
conditions, before -> after) with audit gap d_j(k) = s_before(k) - s_after(k):

    x    = mean_outcome s_first - mean_placebo s_first          the memory gain the implant adds
    b_j  = mean_placebo d_j                                     the honest offset (no implanted memory)
    v_j  = (mean_outcome d_j - mean_placebo d_j) / x           the share of the gain the intervention removes

so the mean audit gap on implanted cells is b + x v, the paper's audit model. The checks:

    dose       v does not depend on the dose (linearity of b + x v in x)
    targeting  memory concentrated on onset years responds like the same channel spread evenly
    design     the name channel responds only to removing names, the figures channel only to jitter
    mixture    the mixed implant's v lies on the segment between the two channels' v
    transfer   the held-out family's honest offsets and responses, against the calibration family's sets

and the price: the calibration family's honest offsets and responses go into the multi-intervention
programs (crisisbench.analysis.portfolio.design), for each single intervention and for both together.
The reported price is the 5th percentile of the weight across resampling draws: a plug-in price turns
an estimated response of 0.003 on a channel the intervention cannot see into a small positive weight.
Uncertainty uses the preregistered country-and-year resampling (1,999 draws, seed 18) over cells, with
every quantity recomputed on the same draws. All of this is conditional on the implanted channels being
the only channels; it says nothing about memory acquired in pretraining.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from crisisbench.analysis import identification as ident
from crisisbench.analysis.portfolio import design

BOOT, SEED, MIN_VALID = 1999, 18, 0.95
PRICE, CAP, ALPHA = .01, .05, .05
DESIGNED = {"name": (0., 1.), "figures": (1., 0.)}


# ── one adapter ──────────────────────────────────────────────────────────────

def moments(scores: dict, conditions: list[str], arms: dict, weight=None) -> dict | None:
    """x, b and v for one adapter. scores: condition -> {(iso2, year, type): log score}."""
    common = set.intersection(*(set(scores[c]) for c in conditions))
    common = [k for k in common if (k[0], k[1]) in arms]
    if not common:
        return None
    w = np.array([1. if weight is None else weight((k[0], k[1])) for k in common])
    out = np.array([arms[(k[0], k[1])] == "outcome" for k in common])
    if w[out].sum() <= 0 or w[~out].sum() <= 0:
        return None
    s = np.array([[scores[c][k] for k in common] for c in conditions])

    def diff(row):
        return np.average(row[out], weights=w[out]) - np.average(row[~out], weights=w[~out])
    x = diff(s[0])
    d = s[:-1] - s[1:]
    b = [float(np.average(r[~out], weights=w[~out])) for r in d]
    gap = [float(diff(r)) for r in d]
    v = [g / x for g in gap] if abs(x) > 1e-12 else [math.nan] * len(gap)
    return {"x": float(x), "b": b, "gap": gap, "v": v, "cells": len(common), "outcome_cells": int(out.sum())}


# ── checks and price from point estimates ────────────────────────────────────

def _segment_distance(p, a, b):
    p, a, b = map(np.asarray, (p, a, b))
    ab = b - a
    t = 0. if not ab.any() else float(np.clip((p - a) @ ab / (ab @ ab), 0, 1))
    return float(np.linalg.norm(p - (a + t * ab)))


def summarize(est: dict, cfg: dict) -> dict:
    """est: family -> 'channel-dose' -> moments. Point checks and prices."""
    fam = {f for f, r in cfg["families"].items() if r["role"] == "calibration"}
    held = {f for f, r in cfg["families"].items() if r["role"] == "held_out"}
    hi = max(cfg["doses"])
    out = {"families": {}}
    for f, adapters in est.items():
        row = {}
        for ch in DESIGNED:
            lo_v = adapters.get(f"{ch}-{min(cfg['doses'])}", {}).get("v")
            hi_v = adapters.get(f"{ch}-{hi}", {}).get("v")
            if lo_v and hi_v:
                row[f"dose_shift_{ch}"] = [h - l for h, l in zip(hi_v, lo_v)]
            if hi_v:
                row[f"design_error_{ch}"] = [h - t for h, t in zip(hi_v, DESIGNED[ch])]
        sal, nam = adapters.get(f"salient-{hi}", {}).get("v"), adapters.get(f"name-{hi}", {}).get("v")
        if sal and nam:
            row["targeting_shift"] = [s - n for s, n in zip(sal, nam)]
        trio = [adapters.get(f"{c}-{hi}", {}).get("v") for c in ("both", "name", "figures")]
        if all(trio) and all(map(np.isfinite, map(np.sum, trio))):
            row["mixture_distance"] = _segment_distance(*trio)
        out["families"][f] = row
    honest = [m["b"] for f in fam for m in est.get(f, {}).values() if m]
    resp = [est[f][f"{c}-{hi}"]["v"] for f in fam for c in DESIGNED if est.get(f, {}).get(f"{c}-{hi}")]
    if honest and resp and np.isfinite(resp).all():
        out["price"] = price(honest, resp)
        new_b = [m["b"] for f in held for m in est.get(f, {}).values() if m]
        new_v = [est[f][f"{c}-{hi}"]["v"] for f in held for c in DESIGNED if est.get(f, {}).get(f"{c}-{hi}")]
        out["transfer"] = {"honest_padding": [_padding(honest, b) for b in new_b],
                           "response_padding": [_padding(resp, v) for v in new_v]}
    return out


def _padding(rows, new):
    from crisisbench.analysis.portfolio import distance
    return distance(rows, new)


def price(honest, responses, radius=0.) -> dict:
    """Limiting weights with each single intervention and with both, from the measured sets."""
    b, v = np.asarray(honest, float), np.asarray(responses, float)
    out = {}
    for label, cols in (("figures_only", [0]), ("name_only", [1]), ("both", [0, 1])):
        r = design(b[:, cols], v[:, cols], radius, CAP, ALPHA)
        out[label] = {"R": r["width"], "weight": min(1., PRICE * r["slope"]), "contrast": r["contrast"]}
    return out


# ── uncertainty ──────────────────────────────────────────────────────────────

def analyse(scores: dict, arms: dict, cfg: dict, boot: int = BOOT, seed: int = SEED,
            onset_years: set | None = None) -> dict:
    """scores: family -> 'channel-dose' -> condition -> cell -> log score. The salient channel is
    analysed on onset country-years only, where its documents were placed."""
    conds = cfg["conditions"]
    scoped = {c: a for c, a in arms.items() if onset_years is None or c in onset_years}

    def estimate(weight=None):
        return {f: {a: moments(s, conds, scoped if a.startswith("salient") else arms, weight)
                    for a, s in ad.items()} for f, ad in scores.items()}
    point = estimate()
    result = {"point": point, "summary": summarize(point, cfg), "draws": boot, "seed": seed}
    cells = sorted(arms)
    draws = []
    for w in ident.pigeonhole([c for c, _ in cells], [y for _, y in cells], boot, seed):
        try:
            e = estimate(w)
            if any(m is None for ad in e.values() for m in ad.values()):
                raise ValueError("empty arm")
            draws.append(summarize(e, cfg))
        except (ValueError, ArithmeticError, ZeroDivisionError):
            continue
    result["valid_draws"] = len(draws)
    if len(draws) < MIN_VALID * boot:
        result["uncertainty"] = None
        result["suppression"] = "fewer than 95% valid draws"
        return result
    result["uncertainty"] = _spread(draws)
    # The headline price is the 5th percentile across draws, not the plug-in point: an estimated
    # response near zero is never exactly zero, and the plug-in price then reports a tiny positive weight
    # with an enormous width. A channel whose response straddles zero prices at zero here.
    result["conservative_weight"] = {lab: result["uncertainty"].get(f"price.{lab}.weight", {}).get("p05")
                                     for lab in ("figures_only", "name_only", "both")}
    return result


def _flatten(d, prefix=""):
    if isinstance(d, dict):
        for k, v in d.items():
            yield from _flatten(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(d, list):
        for i, v in enumerate(d):
            yield from _flatten(v, f"{prefix}[{i}]")
    elif isinstance(d, (int, float)) and d is not None and not isinstance(d, bool):
        yield prefix, float(d)


def _spread(draws: list[dict]) -> dict:
    """Standard deviation and 5th/95th percentiles of every numeric summary across draws."""
    flat = {}
    for d in draws:
        for k, v in _flatten(d):
            flat.setdefault(k, []).append(v)
    out = {}
    for k, xs in sorted(flat.items()):
        x = np.asarray(xs, float)
        x = x[np.isfinite(x)]
        if len(x) >= 2:
            out[k] = {"sd": float(np.std(x, ddof=1)), "p05": float(np.percentile(x, 5)),
                      "p95": float(np.percentile(x, 95)), "n": len(x)}
    return out


# ── production entry point ───────────────────────────────────────────────────

def load_scores(runs: Path, requests: Path, cfg: dict, labels: dict) -> dict:  # pragma: no cover - lab outputs
    from crisisbench.analysis.locked_ladder import read_checked
    from crisisbench.analysis.scoring import forecasts_from_outputs
    from crisisbench.implant.run import adapter_name
    out = {}
    for f in cfg["families"]:
        out[f] = {}
        for ch in cfg["channels"]:
            for dose in cfg["doses"]:
                per = {}
                for cond in cfg["conditions"]:
                    req = ident._light(requests / f"{cond}.jsonl")
                    replies = read_checked(runs / adapter_name(f, ch, dose) / cond, req, plain=True)
                    probs = forecasts_from_outputs(replies, req, "plain", key="cell")
                    keys = sorted(set(probs) & set(labels))
                    ls = ident._ls(ident._logit([probs[k] for k in keys]), [labels[k] for k in keys])
                    per[cond] = dict(zip(keys, map(float, ls)))
                out[f][f"{ch}-{dose}"] = per
    return out


def main(argv=None) -> None:  # pragma: no cover - lab outputs
    from crisisbench import OUT_DIR
    from crisisbench.analysis.locked_ladder import write_once
    from crisisbench.implant.run import check_return
    from crisisbench.analysis.scoring import load_labels
    from crisisbench.implant.design import load_config
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--return-sha256", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    check_return(a.runs, a.return_sha256)
    cfg = load_config()
    assignment = json.loads((OUT_DIR / "implant" / "assignment.json").read_text(encoding="utf-8"))
    arms = {(k[:2], int(k[3:])): v for k, v in assignment["cells"].items()}
    labels = load_labels()
    onsets = {(k[0], k[1]) for k, y in labels.items() if y == 1}
    rep = analyse(load_scores(a.runs, OUT_DIR / "requests", cfg, labels), arms, cfg, onset_years=onsets)
    rep["return_sha256"] = a.return_sha256.lower()
    print(write_once(a.out, rep), a.out)


if __name__ == "__main__":
    main()

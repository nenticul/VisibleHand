"""Analysis of the randomized memory implants (docs/research/implant.md).

For an adapter and a masking condition c, let s_c(k) be the clipped log score of cell k and r_c(k) the
score of the same family's original model, with no adapter, on the same request (from the main run).
Country-years were randomized to an outcome arm and a placebo arm. Arms are compared on the change the
adapter makes, D_c = mean_outcome (s_c - r_c) - mean_placebo (s_c - r_c). The original model never saw the
assignment, so subtracting its score leaves the target of the comparison unchanged and removes the
difficulty that both models share. For each intervention j (a pair of consecutive conditions, before ->
after) with audit gap d_j(k) = s_before(k) - s_after(k):

    x    = D_first                                  the memory gain the implant adds
    b_j  = mean_placebo d_j                         the honest offset (no implanted memory)
    v_j  = (D_before - D_after) / x                 the share of the gain the intervention removes

so the mean audit gap on implanted cells is b + x v, the paper's audit model, up to chance differences
between the arms. The same contrasts without the subtraction are reported beside them, without a test.
The checks:

    dose       v does not depend on the dose (linearity of b + x v in x)
    targeting  memory concentrated on onset years responds like the same channel spread evenly
    design     the name channel responds only to removing names, the figures channel only to jitter
    mixture    the mixed implant's v lies on the segment between the two channels' v
    transfer   the held-out family's honest offsets and responses, against the calibration family's sets

The registered primary test (docs/research/ec27/preregistration.md) uses the calibration family's
name-channel adapter at the highest dose. Its documents name the country and year and give no figures,
so the comparison measures survival under masking. Chance imbalance, spillovers within a shared
adapter and group-level patterns can also affect the contrast. The surviving gain

    g    = D_neutered    (= x (1 - v_1 - v_2))

is tested against zero, two-sided at 5%, with a normal interval from the standard deviation of valid
draws; g / x is the surviving share. Gate: if x's 95% interval does not lie above zero, the implant
failed and the test is reported unavailable. The held-out family's g is a replication, not a test.

And the price: the calibration family's honest offsets and responses go into the multi-intervention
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
Z95 = 1.959963984540054
PRIMARY_CHANNEL = "name"


# ── one adapter ──────────────────────────────────────────────────────────────

def _prepare(scores, conditions, arms, ix, restrict=None, *, base):
    """Cells scored in every condition by both the adapter and the original model (base)."""
    common = set.intersection(*(set(d[c]) for d in (scores, base) for c in conditions))
    keys = sorted(k for k in common if k[:2] in arms and (restrict is None or k[:2] in restrict))
    if not keys:
        return None
    s, r = (np.array([[d[c][k] for k in keys] for c in conditions], float) for d in (scores, base))
    if not (np.isfinite(s).all() and np.isfinite(r).all()):
        raise ValueError("nonfinite implant score")
    out = np.array([arms[k[:2]] == "outcome" for k in keys])
    return s, r, out, np.array([ix[k[:2]] for k in keys])


def _estimate(prepared, weights):
    if prepared is None:
        return None
    s, r, out, index = prepared
    w = weights[index]
    yes, no = w*out, w*(~out)
    if not yes.sum() or not no.sum():
        return None
    yes, no = yes/yes.sum(), no/no.sum()
    control = s @ no
    arm_gap = (s - r) @ yes - (s - r) @ no
    x = float(arm_gap[0])
    gap = -np.diff(arm_gap)
    return {"x": x, "b": (-np.diff(control)).tolist(), "gap": gap.tolist(),
            "v": (gap/x).tolist() if abs(x) > 1e-12 else None,
            "arm_gap": arm_gap.tolist(), "unadjusted_arm_gap": (s @ yes - control).tolist(), "cells": len(out), "outcome_cells": int(out.sum())}


def moments(scores: dict, conditions: list[str], arms: dict, weight=None, *, base: dict) -> dict | None:
    ix = {k:i for i,k in enumerate(sorted(arms))}
    w = np.array([weight(k) if weight else 1. for k in ix])
    return _estimate(_prepare(scores, conditions, arms, ix, base=base), w)


def missing_bounds(scores, conditions, arms, labels, *, base):
    """Extreme completion of both arm means on the prespecified common-case frame. A cell lacking
    either model in any condition counts as missing, with the change in score anywhere in its range."""
    from crisisbench.analysis.scoring import EPS
    frame = {k for k in labels if k[:2] in arms}
    common = frame.intersection(*(d[c] for d in (scores, base) for c in conditions))
    last, extreme = conditions[-1], math.log((1-EPS)/EPS)
    result = {}
    ranges = []
    for group in ("outcome", "placebo"):
        keys = {k for k in frame if arms[k[:2]] == group}
        seen = keys & common
        n = len(keys)
        missing = n - len(seen)
        result[group] = {"expected": n, "missing": missing}
        if n:
            total = math.fsum(scores[last][k] - base[last][k] for k in seen)
            ranges.append([(total+sign*missing*extreme)/n for sign in (-1, 1)])
    if len(ranges) == 2:
        result["surviving_gain_bounds"] = [ranges[0][0]-ranges[1][1], ranges[0][1]-ranges[1][0]]
    return result


# ── checks and price from point estimates ────────────────────────────────────

def _segment_distance(p, a, b):
    p, a, b = map(np.asarray, (p, a, b))
    ab = b - a
    t = 0. if not ab.any() else float(np.clip((p - a) @ ab / (ab @ ab), 0, 1))
    return float(np.linalg.norm(p - (a + t * ab)))


def summarize(est: dict, cfg: dict, *, prices=True) -> dict:
    """est: family -> 'channel-dose' -> moments. Point checks and prices."""
    fam = {f for f, r in cfg["families"].items() if r["role"] == "calibration"}
    held = {f for f, r in cfg["families"].items() if r["role"] == "held_out"}
    hi = max(cfg["doses"])
    out = {"families": {}}
    for f, adapters in est.items():
        adapters = {a:m or {} for a,m in adapters.items()}
        row = {"raw_gains":{a:m["x"] for a,m in adapters.items() if m}}
        for ch in (*DESIGNED, 'both', 'salient'):
            lo_v = adapters.get(f"{ch}-{min(cfg['doses'])}", {}).get("v")
            hi_v = adapters.get(f"{ch}-{hi}", {}).get("v")
            if lo_v and hi_v:
                row[f"dose_shift_{ch}"] = [h - l for h, l in zip(hi_v, lo_v)]
            if hi_v and ch in DESIGNED:
                row[f"design_error_{ch}"] = [h - t for h, t in zip(hi_v, DESIGNED[ch])]
        sal, nam = adapters.get(f"salient-{hi}", {}).get("v"), adapters.get(f"name-{hi}", {}).get("v")
        if "name_onsets" in adapters:
            sal, nam = adapters["salient_onsets"].get("v"), adapters["name_onsets"].get("v")
        if sal and nam:
            row["targeting_shift"] = [s - n for s, n in zip(sal, nam)]
        trio = [adapters.get(f"{c}-{hi}", {}).get("v") for c in ("both", "name", "figures")]
        if all(trio) and all(map(np.isfinite, map(np.sum, trio))):
            row["mixture_distance"] = _segment_distance(*trio)
        top = adapters.get(f"{PRIMARY_CHANNEL}-{hi}")
        if top:
            g = top["arm_gap"][-1]
            row["implant_gain"] = top["x"]
            row["surviving_gain"] = g
            row["surviving_share"] = g / top["x"] if abs(top["x"]) > 1e-12 else None
            row["unadjusted_implant_gain"] = top["unadjusted_arm_gap"][0]
            row["unadjusted_surviving_gain"] = top["unadjusted_arm_gap"][-1]
        out["families"][f] = row
    # Salient training uses a different population and is never part of the six offsets.
    offsets = [f"{c}-{d}" for c in ("name", "figures", "both") for d in cfg["doses"]]

    def vectors(family, names, key):
        return [(est.get(f, {}).get(a) or {}).get(key) for f in sorted(family) for a in names]

    honest = vectors(fam, offsets, "b")
    channels = [f"{c}-{hi}" for c in DESIGNED]
    resp = vectors(fam, channels, "v")
    if honest and resp and all(honest+resp):
        try:
            if prices:
                out["price"] = price(honest, resp)
            new_b = vectors(held, offsets, "b")
            new_v = vectors(held, channels, "v")
            if new_b and all(new_b+new_v):
                out["transfer"] = {"honest_padding": [_padding(honest, b) for b in new_b],
                                   "response_padding": [_padding(resp, v) for v in new_v]}
        except (ValueError, ArithmeticError) as err:
            out["price_error"] = str(err)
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
            onset_years: set | None = None, labels: dict | None = None, *, base: dict) -> dict:
    """scores: family -> 'channel-dose' -> condition -> cell -> log score. base: family -> condition ->
    cell -> log score of the original model. The salient channel is analysed on onset country-years
    only, where its documents were placed."""
    conds = cfg["conditions"]
    if boot < 2 or conds != ["raw_nowiki", "tables_named", "neutered"]:
        raise ValueError("invalid bootstrap size or masking conditions")
    if set(arms.values()) - {"outcome", "placebo"}:
        raise ValueError("unknown implant arm")
    if missing := sorted(set(scores) - set(base)):
        raise ValueError(f"no original-model scores for {', '.join(missing)}")
    ix = {k:i for i,k in enumerate(sorted(arms))}
    hi = max(cfg["doses"])
    cal, = (f for f,r in cfg["families"].items() if r["role"] == "calibration")
    prepared = {}
    for family, adapters in scores.items():
        prepared[family] = {a: _prepare(s, conds, arms, ix, onset_years if a.startswith("salient") else None,
                                        base=base[family])
                            for a,s in adapters.items()}
        if onset_years is not None and f"name-{hi}" in adapters and f"salient-{hi}" in adapters:
            # H5 compares the same matched onset country-years in both fits.
            s, t = adapters[f"name-{hi}"], adapters[f"salient-{hi}"]
            shared = set.intersection(*(set(d[c]) for d in (s,t) for c in conds))
            for key, source in (("name_onsets", s), ("salient_onsets", t)):
                matched = {c:{k:source[c][k] for k in shared} for c in conds}
                prepared[family][key] = _prepare(matched, conds, arms, ix, onset_years, base=base[family])

    def estimate(w):
        return {f:{a:_estimate(p, w) for a,p in items.items()} for f,items in prepared.items()}

    point = estimate(np.ones(len(ix)))
    draws = []
    for wf in ident.pigeonhole([c for c,_ in ix], [y for _,y in ix], boot, seed):
        weights = np.fromiter((wf(k) for k in ix), float)
        draws.append(estimate(weights))
    gates = {}
    for ch in DESIGNED:
        key = f"{ch}-{hi}"
        m = point.get(cal, {}).get(key)
        values = [d[cal][key]["x"] for d in draws if d.get(cal, {}).get(key)]
        interval = _normal(m["x"], values) if m and len(values) >= MIN_VALID*boot else None
        gates[ch] = {"valid_draws":len(values), "gain":interval,
                     "passed":bool(interval and interval["ci95"][0] > 0)}
    # All three intervention menus use both response channels.
    price_ok = all(r["passed"] for r in gates.values())
    summary = summarize(point, cfg, prices=price_ok)
    summaries = [summarize(d, cfg, prices=price_ok) for d in draws]
    result = {"point":point, "summary":summary, "draws":boot, "seed":seed, "gates":gates,
              "primary":primary(point, summaries, cfg)}
    if labels is not None:
        result["missing"] = {f:missing_bounds(a[f"name-{hi}"], conds, arms, labels, base=base[f])
                             for f,a in scores.items() if f"name-{hi}" in a}
    valid = result["primary"]["test"].get("valid_draws", 0)
    result["valid_draws"] = valid
    result["failed_draws"] = boot-valid
    if valid < MIN_VALID*boot:
        result["suppression"] = "fewer than 95% valid draws"
    result["uncertainty"] = _spread(summaries)
    result["conservative_weight"] = {lab:result["uncertainty"].get(f"price.{lab}.weight", {}).get("p05")
                                     if "price" in summary else None
                                     for lab in ("figures_only", "name_only", "both")}
    if "transfer" in summary:
        trans = summary["transfer"]
        result["transfer_passed"] = (max(trans["honest_padding"]) < .02
                                     and max(trans["response_padding"]) < .2)
    return result


def _normal(point: float, draws: list[float], *, test=False) -> dict | None:
    x = np.asarray(draws, float)
    x = x[np.isfinite(x)]
    if len(x) < 2 or not math.isfinite(point):
        return None
    se = float(np.std(x, ddof=1))
    if se <= 0 or np.ptp(x) == 0:
        return None
    interval = {"point": float(point), "se": se, "ci95": [point - Z95 * se, point + Z95 * se]}
    if test:
        z = point / se
        interval.update(z=z, p_two_sided=float(math.erfc(abs(z) / math.sqrt(2))))
    return interval


def primary(point: dict, draws: list[dict], cfg: dict) -> dict:
    """The registered primary test, for the calibration family, and its replication in the
    held-out family. point: family -> adapter -> moments; draws: summaries of valid draws."""
    hi = max(cfg["doses"])
    adapter = f"{PRIMARY_CHANNEL}-{hi}"
    out = {"adapter": adapter, "alpha": .05, "draws": len(draws)}
    for role, label in (("calibration", "test"), ("held_out", "replication")):
        for f in (f for f, r in cfg["families"].items() if r["role"] == role):
            m = point.get(f, {}).get(adapter)
            if not m:
                out[label] = {"family": f, "available": False, "reason": "no estimate for this adapter"}
                continue
            fams = [d["families"].get(f, {}) for d in draws]
            valid = [d for d in fams if "implant_gain" in d and "surviving_gain" in d
                     and math.isfinite(d["implant_gain"]) and math.isfinite(d["surviving_gain"])]
            row = {"family":f, "valid_draws":len(valid), "failed_draws":len(draws)-len(valid),
                   "point":m["arm_gap"][-1], "implant_point":m["x"],
                   "surviving_share":m["arm_gap"][-1]/m["x"] if abs(m["x"]) > 1e-12 else None}
            if len(valid) < MIN_VALID*len(draws):
                row.update(available=False, reason="fewer than 95% valid draws")
                out[label] = row
                continue
            gain = _normal(m["x"], [d["implant_gain"] for d in valid])
            passed = gain is not None and gain["ci95"][0] > 0
            test = _normal(row["point"], [d["surviving_gain"] for d in valid], test=passed and label == "test")
            row["x"] = gain
            if not passed:
                row["descriptive_gain"] = test
                row.update(available=False, reason="implant failed: the gain's 95% interval does not lie above zero")
            elif test is None:
                row.update(available=False, reason="no valid spread for the surviving gain")
            else:
                row.update(available=True, surviving_gain=test)
                if label == "test":
                    row["rejects_zero"] = test["p_two_sided"] < .05
            before = [d["unadjusted_surviving_gain"] for d in valid if "unadjusted_surviving_gain" in d]
            if "unadjusted_arm_gap" in m and len(before) == len(valid):
                row["unadjusted_surviving_gain"] = _normal(m["unadjusted_arm_gap"][-1], before)
            out[label] = row
    return out


def table(rep: dict) -> str:
    """The primary test and its replication as a LaTeX table (nats per cell)."""
    def num(x, fmt="{:.3f}"):
        return "--" if x is None or not math.isfinite(x) else fmt.format(x)

    def interval(t):
        return f"{num(t['point'])} [{num(t['ci95'][0])}, {num(t['ci95'][1])}]" if t else "--"
    p = rep.get("primary") or {}
    rows = [r"\begin{tabular}{llrrrr}\toprule",
            r"Role & Family & Implant gain & Surviving gain & Share & $p$ \\\midrule"]
    for label, role in (("test", "Primary test"), ("replication", "Replication")):
        r = p.get(label)
        if r is None:
            continue
        fam = r["family"].replace("_", r"\_")
        if not r.get("available"):
            gain = interval(r.get("x")) if r.get("x") else "--"
            reason = r["reason"].replace("%", r"\%")
            desc = interval(r.get("descriptive_gain")) if r.get("descriptive_gain") else num(r.get("point"))
            share = num(r.get("surviving_share"), "{:.2f}")
            rows.append(f"{role} & {fam} & {gain} & {desc} & {share} & --" + r" \\")
            rows.append(r"\multicolumn{6}{l}{\footnotesize Unavailable (" + role + "): " + reason + r"} \\")
            continue
        g = r["surviving_gain"]
        pval = g.get("p_two_sided")
        display = "$<0.001$" if pval is not None and pval < .001 else num(pval)
        rows.append(f"{role} & {fam} & {interval(r['x'])} & {interval(g)} & {num(r['surviving_share'], '{:.2f}')}"
                    f" & {display}" + r" \\")
        if r.get("unadjusted_surviving_gain"):
            rows.append(r"\multicolumn{6}{l}{\footnotesize Without subtracting the original model's score: "
                        "surviving gain " + interval(r["unadjusted_surviving_gain"]) + r"} \\")
    if len(rows) == 2:
        why = (rep.get("suppression") or "no estimate").replace("%", r"\%")
        rows.append(r"\multicolumn{6}{l}{unavailable: " + why + r"} \\")
    return "\n".join(rows + [r"\bottomrule\end{tabular}"]) + "\n"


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
        if len(x) >= max(2, MIN_VALID*len(draws)):
            out[k] = {"sd": float(np.std(x, ddof=1)), "p05": float(np.percentile(x, 5)),
                      "p95": float(np.percentile(x, 95)), "n": len(x)}
    return out


# ── production entry point ───────────────────────────────────────────────────

def model_scores(folder: Path, requests: Path, cfg: dict, labels: dict) -> dict:
    """condition -> cell -> clipped log score of one model's plain-arm replies."""
    from crisisbench.analysis.locked_ladder import read_checked
    from crisisbench.analysis.scoring import forecasts_from_outputs
    per = {}
    for cond in cfg["conditions"]:
        req = ident._light(requests / f"{cond}.jsonl")
        probs = forecasts_from_outputs(read_checked(folder / cond, req, plain=True), req, "plain", key="cell")
        keys = sorted(set(probs) & set(labels))
        ls = ident._ls(ident._logit([probs[k] for k in keys]), [labels[k] for k in keys])
        per[cond] = dict(zip(keys, map(float, ls)))
    return per


def load_scores(runs: Path, main_runs: Path, requests: Path, cfg: dict, labels: dict) -> tuple[dict, dict]:
    """Every adapter's scores, and the original models' scores from the main run."""
    from crisisbench.implant.run import adapter_name
    scores = {f: {f"{ch}-{dose}": model_scores(runs / adapter_name(f, ch, dose), requests, cfg, labels)
                  for ch in cfg["channels"] for dose in cfg["doses"]} for f in cfg["families"]}
    return scores, {f: model_scores(main_runs / f, requests, cfg, labels) for f in cfg["families"]}


def main(argv=None) -> None:  # pragma: no cover - lab outputs
    from crisisbench import OUT_DIR
    from crisisbench.analysis.locked_ladder import write_once
    from crisisbench.analysis.production import check_locks
    from crisisbench.implant.run import check_return
    from crisisbench.analysis.scoring import load_labels
    from crisisbench.implant.design import load_config
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--return-sha256", required=True)
    ap.add_argument("--main-runs", type=Path, required=True, help="main return, for the original models' scores")
    ap.add_argument("--main-return-sha256", required=True)
    ap.add_argument("--dates", type=Path, required=True)
    ap.add_argument("--dates-sha256", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    check_return(a.runs, a.return_sha256)
    # The original models' forecasts belong to the main return: read them only after both its locks.
    check_locks(a.main_runs, a.main_return_sha256, a.dates, a.dates_sha256)
    cfg = load_config()
    assignment = json.loads((OUT_DIR / "implant" / "assignment.json").read_text(encoding="utf-8"))
    arms = {(k[:2], int(k[3:])): v for k, v in assignment["cells"].items()}
    labels = load_labels()
    onsets = {(k[0], k[1]) for k, y in labels.items() if y == 1}
    scores, base = load_scores(a.runs, a.main_runs, OUT_DIR / "requests", cfg, labels)
    rep = analyse(scores, arms, cfg, onset_years=onsets, labels=labels, base=base)
    rep.update(return_sha256=a.return_sha256.lower(), main_return_sha256=a.main_return_sha256.lower(),
               dates_sha256=a.dates_sha256.lower())
    print(write_once(a.out, rep), a.out)
    with (a.out.parent / "implant_primary.tex").open("x", encoding="utf-8", newline="\n") as f:
        f.write(table(rep))


if __name__ == "__main__":
    main()

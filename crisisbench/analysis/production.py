"""Production analysis of the lab return: language-model scores and memory premiums for the paper.

Runs only after both locks of `crisisbench.analysis.locked_ladder`:
1. the returned run folders match the digest the author recorded (`--return-sha256`);
2. the cutoff file from its `dates` stage matches the digest recorded before any forecast was read
   (`--dates-sha256`). It now dates every main model as well as the ladder rungs.

Then, for every main model, it scores the plain-arm forecasts against the baselines over 2005-2025, and
separately on the years after the model's locked cutoff, conditional on that proxy. It also scores a fixed
pool of the model with the logit and runs every identification estimator (item 18). The ladder premium, a
secondary comparison, is estimated once for the ladder family under the registered two-year dating rule and
again under the three-year sensitivity. Results and tables are written once into a new folder; nothing is
overwritten, so a rerun cannot silently replace numbers already looked at.

The study comes in parts (crisisbench.run.plan.PARTS), each run by itself into its own folder. The core
scores its main models and has no ladder. The optional "deepseek" part scores one more family the same
way. The optional "ladder" part estimates only the ladder, taking its two newest rungs from the locked core.

    python -m crisisbench.analysis.production --runs data/crisisbench/runs --return-sha256 <H> \
        --dates data/crisisbench/paper/dates.json --dates-sha256 <D> --out data/crisisbench/paper/production
"""
from __future__ import annotations

import argparse
import dataclasses
import math
from pathlib import Path

import yaml

from crisisbench import OUT_DIR
from crisisbench.analysis import baselines, diagnostic, identification as ident, scoring
from crisisbench.run import freeze, plan, runner

FIRST_SCORED = 2005
LAST_YEAR = 2025
BOOT = 1999          # preregistered: 1,999 country-and-year resamples with product weights, seed 18,
SEED = 18            # the same draws for every estimator
MIN_VALID = 0.95     # below this share of valid draws, no standard error or interval is reported


# ── the analysis (pure: tested on the synthetic rehearsal) ───────────────────

def model_forecasts(m: ident.ModelData) -> dict:
    """(iso2, year, type) -> probability from the plain-arm as-is forecasts."""
    return {(*ident._cell(ev), t): p for ev, row in m.raw.items() for t, p in row.items()}


def _window(f: dict, lo: int = FIRST_SCORED, hi: int = LAST_YEAR) -> dict:
    return {k: p for k, p in f.items() if lo <= k[1] <= hi}


def score_model(f: dict, base: dict, labels: dict, cutoff: int | None) -> dict:
    """Scores, the gain over the country history and the logit, the pooled forecast, and the gain after
    the cutoff (the clean comparison). Only cells every compared forecaster covers enter each test."""
    eligible = scoring.targets(labels)
    f = {k: p for k, p in _window(f).items() if k in eligible}
    if not f:
        return {"available": False, "reason": "no forecasts in the evaluation window"}
    if any(f.keys().isdisjoint(base[n]) for n in ("country", "logit")):
        return {"available": False, "reason": "no common scored cells with a baseline"}
    pool = scoring.pool([f, base["logit"]])
    out = {"available": True, "cells": len(f),
           "groups": scoring.evaluate(f, labels, corp_bands=0)["groups"],
           "vs_country": scoring.compare(f, base["country"], labels),
           "vs_logit": scoring.compare(f, base["logit"], labels),
           "pool_vs_logit": scoring.compare(pool, base["logit"], labels)}
    for key, name in (("vs_country","country"), ("vs_logit","logit"), ("pool_vs_logit","logit")):
        n = len(_window(eligible))
        effect = out[key]
        missing = n - effect["n"]
        effect["missing"] = missing
        effect["gain_bounds"] = [(effect["mean_gain"]*effect["n"] + s*math.log(999)*missing)/n
                                 for s in (-1, 1)]
    post = {k: p for k, p in f.items() if cutoff is not None and k[1] > cutoff and k in base["logit"]}
    if cutoff is None:
        out["post_cutoff"] = {"available": False, "reason": "no locked cutoff"}
    elif len({k[1] for k in post}) < 2:
        out["post_cutoff"] = {"available": False, "reason": f"fewer than two scored years after {cutoff}"}
    else:
        out["post_cutoff"] = {"available": True, "years": sorted({k[1] for k in post}),
                              "vs_logit": scoring.compare(post, base["logit"], labels)}
    return out


def formal(est: dict, boot: int) -> dict:
    """Apply the preregistered inference rule to identify()'s estimates: a normal 95% interval from the
    standard deviation of valid draws, suppressed below 95% valid draws."""
    out = {}
    for k, e in est.items():
        e = dict(e)
        e.pop("ci", None)  # identify() also supplies an unregistered percentile interval
        e.pop("ci95", None)
        if e.get("point") is not None and not math.isfinite(e["point"]):
            e["point"] = None
        ok = (e.get("valid_draws", 0) >= MIN_VALID * boot and e.get("se") is not None
              and math.isfinite(e["se"]) and e.get("point") is not None)
        e["suppressed"] = not ok
        if ok:
            e["ci95"] = [e["point"] - 1.959964 * e["se"], e["point"] + 1.959964 * e["se"]]
        else:
            e["se"] = None
        out[k] = e
    return out


def analyse(mains: dict[str, ident.ModelData], ladder: list[ident.ModelData] | None, labels: dict, macro: dict,
            v: dict, boot: int = BOOT, seed: int = SEED, ladder_three_year: list | None = None) -> dict:
    """ladder=None: the five releases are not all in this part, so no ladder is estimated."""
    forecasts = baselines.all_baselines(labels, macro)
    base = {n: _window(f) for n, f in forecasts.items()}
    out = {"baselines": {n: scoring.compare(f, base["country"], labels) for n, f in base.items() if n != "country"},
           "models": {}}
    for name, m in sorted(mains.items()):
        out["models"][name] = {"cutoff": m.cutoff,
                               "diagnostic_inputs": diagnostic.inputs(m, labels, v, boot, seed),
                               "scores": score_model(model_forecasts(m), base, labels, m.cutoff),
                               "identification": (_formal_rep(ident.identify(m, labels, v, None, B=boot, seed=seed), boot)
                                                  if m.cutoff is not None else
                                                  {"available":False, "reason":"no locked cutoff for pre-break estimates"})}
        if m.sample_counts:
            from collections import Counter
            counts = Counter(m.sample_counts.values())
            complete = {(*ident._cell(ev),t):p for ev,row in m.raw.items() if m.sample_counts.get(ev)==3
                        for t,p in row.items()}
            out["models"][name]["valid_samples"] = {str(i):counts[i] for i in range(4)}
            out["models"][name]["complete_triplicates"] = score_model(complete,base,labels,m.cutoff)
    # The ladder is secondary: the registered primary is the implant survival test
    # (crisisbench.analysis.implant). Dates use the two-year support rule; the three-year rule is
    # reported beside it as a sensitivity when its dates are supplied.
    if ladder is not None:
        out["ladder"] = ladder_comparison(ladder, labels, v, boot, seed)
    if ladder_three_year is not None:
        out["ladder_three_year"] = ladder_comparison(ladder_three_year, labels, v, boot, seed)
    out["diagnostic"] = diagnostic.diagnose(out)
    return out


def ladder_comparison(ladder: list[ident.ModelData], labels: dict, v: dict, boot: int, seed: int) -> dict:
    rungs = [r for r in ladder if r.cutoff is not None and r.raw]
    if len(rungs) < 2 or len({r.cutoff for r in rungs}) < 2:
        return {"available": False, "reason": "needs two rungs with distinct locked cutoffs",
                "rungs": {r.name: r.cutoff for r in ladder}}
    # Collapse the complete matched panel exactly. Re-fitting unrelated
    # interventions on one arbitrarily selected rung changes the draw frame.
    from crisisbench.analysis import ladder as method
    import numpy as np
    estimate = ident.ladder_estimate(rungs, labels)
    report = {"rungs": {r.name:r.cutoff for r in ladder}, "estimate": estimate,
              "primary":False, "draws":boot, "seed":seed, "available":estimate["available"]}
    if not estimate["available"]:
        return {**report, "reason":estimate["reason"]}
    forecasts = [model_forecasts(m) for m in rungs]
    keys = sorted(set(labels).intersection(*forecasts))
    countries = {c:i for i,c in enumerate(sorted({k[0] for k in labels}))}
    times = {y:i for i,y in enumerate(sorted({k[1] for k in labels}))}
    counts = np.zeros((len(countries),len(times)))
    scores = np.zeros((len(rungs), *counts.shape))
    for k in keys:
        i,j = countries[k[0]], times[k[1]]
        counts[i,j] += 1
        scores[:,i,j] += ident._ls(ident._logit([f[k] for f in forecasts]), labels[k])
    cuts = estimate["cutoffs"]
    def fit(wc, wt, dates=cuts):
        n = wc @ counts
        weights = method.contrasts(list(times), n*wt, dates)
        if weights is None or n @ wt <= 0:
            return None
        means = np.einsum("c,jct->jt",wc,scores)/np.maximum(1,n)
        return float(np.sum(weights["pooled"]*means))
    ones = (np.ones(len(countries)),np.ones(len(times)))
    point = fit(*ones)
    if point is None or not np.isclose(point, estimate["premium_per_remembered_cell"], atol=1e-8):
        raise ArithmeticError("annual and full estimates disagree")
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(boot):
        val = fit(*(rng.multinomial(len(a), a/len(a)) for a in ones))
        if val is not None:
            values.append(val)
    result = {"point":point, "valid_draws":len(values),
              "se":float(np.std(values, ddof=1)) if len(values)>1 else None}
    report["bootstrap"] = formal({"ladder":result}, boot)["ladder"]
    report["shift_all"] = {str(d):fit(*ones, [c+d for c in cuts]) for d in (-1,1)}
    report["omit"] = {m.name:ident.ladder_estimate([r for r in rungs if r is not m], labels).get(
        "premium_per_remembered_cell") for m in rungs}
    return report


def _formal_rep(rep: dict, boot: int) -> dict:
    rep = dict(rep)
    rep["estimates"] = formal(rep.get("estimates") or {}, boot)
    for test in rep.get("overidentification", {}).values():
        if test["valid_draws"] < MIN_VALID * boot or not math.isfinite(test["se"]):
            test.update(se=None, z=None, suppressed=True)
    return rep


# ── tables ────────────────────────────────────────────────────────────────────

def _num(x, fmt="{:.4f}"):
    return "--" if x is None else fmt.format(x)


def _gain(c):
    return f"{_num(c['mean_gain'], '{:+.4f}')} ({_num(c['se_twoway'])})"


def tables(rep: dict) -> dict[str, str]:
    rows = []
    for name, r in rep["models"].items():
        s = r["scores"]
        if not s.get("available"):
            rows.append(rf"{name.replace('_', ' ')} & \multicolumn{{5}}{{l}}{{{s['reason']}}} \\")
            continue
        overall = s["groups"]["all"]
        post = _gain(s["post_cutoff"]["vs_logit"]) if s["post_cutoff"]["available"] else "--"
        rows.append(f"{name.replace('_', ' ')} & {_num(r['cutoff'], '{}')} & "
                    f"{_num(overall.get('auc_within_type'), '{:.3f}')} & {_gain(s['vs_logit'])} & {post} & "
                    f"{_gain(s['pool_vs_logit'])}" + r" \\")
    scores = "\n".join([r"\begin{tabular}{lrrrrr}\toprule",
                        r"Model & Cutoff & AUC & Gain over logit & After cutoff & Pool over logit \\ \midrule",
                        *rows, r"\bottomrule\end{tabular}"])
    est = ("transplant", "recall_propensity", "neutering_upper", "neutering_across_cutoff")
    rows = []
    for name, r in rep["models"].items():
        e = r["identification"].get("estimates", {})
        cells = [f"{_num(e[k]['point'])} ({_num(e[k]['se'])})" if k in e else "--" for k in est]
        rows.append(f"{name.replace('_', ' ')} & " + " & ".join(cells) + r" \\")
    out = {}
    if rep["models"]:
        premiums = "\n".join([r"\begin{tabular}{lrrrr}\toprule",
                              r"Model & Transplant & Recall proxy & Neutering (upper) & Across cutoff \\ \midrule",
                              *rows, r"\bottomrule\end{tabular}"])
        out = {"llm_scores.tex": scores + "\n", "llm_premiums.tex": premiums + "\n"}
    rows = []
    for key, label in (("ladder", "Two years per side"), ("ladder_three_year", "Three years per side")):
        if key not in rep:
            continue
        lad = rep[key].get("bootstrap")
        if lad:
            interval = "[" + ", ".join(map(_num, lad["ci95"])) + "]" if "ci95" in lad else "withheld"
            rows.append(f"{label} & {_num(lad['point'])} ({_num(lad['se'])}) & {interval} & "
                        f"{lad['valid_draws']}/{rep[key]['draws']}" + r" \\")
        else:
            rows.append(rf"{label} & \multicolumn{{3}}{{l}}{{unavailable}} \\")
    if rows:
        out["llm_ladder.tex"] = "\n".join([r"\begin{tabular}{lrrr}\toprule",
                                           r"Dating rule & Exposure coefficient & 95\% interval & Valid draws \\ \midrule",
                                           *rows, r"\bottomrule\end{tabular}"]) + "\n"
    return out


# ── the locked production run ────────────────────────────────────────────────

def check_locks(runs: Path, return_sha256: str, dates: Path, dates_sha256: str, part: str = "core") -> dict:
    from crisisbench.analysis import locked_ladder
    if freeze.sha(dates) != dates_sha256.lower():
        raise ValueError("the cutoff file does not match its recorded digest")
    locked = freeze.read(dates)
    if locked.get("return_sha256") != return_sha256.lower():
        raise ValueError("the cutoff file was made from a different return")
    if "main" not in locked:
        raise ValueError("the cutoff file dates no main model: rerun the dates stage with this version")
    if locked.get("part") != part:
        raise ValueError(f"the cutoff file belongs to the {locked.get('part')} part, not {part}")
    locked_ladder.check_return(runs, return_sha256, part)
    return locked


def cutoff_of(release: dict, rule: str = "step") -> int | None:
    """The locked date under the registered two-year rule ("step") or the three-year
    sensitivity ("step3"); see crisisbench.analysis.locked_ladder.RULES."""
    return release[rule]["cutoff"]


def response_accounting(runs: Path, requests: Path, conditions: dict) -> dict:
    """Count first replies by actual origin year, even when the prompt shifted the date.

    Use only on verified returns after the dating lock. Keep model text out of the report.
    """
    from crisisbench.run.dryrun import status_of
    report = {}
    for cond, models in sorted(conditions.items()):
        index = {r["id"]:r for r in ident._light(requests / f"{cond}.jsonl")}
        for model in models:
            years = report.setdefault(model, {}).setdefault(cond, {})
            for row in runner.read_outputs(runs / model / cond):
                req = index[runner.base_id(row["id"])]
                counts = years.setdefault(req["true_date"][:4], {})
                status = status_of(cond, row, req)
                counts[status] = counts.get(status, 0) + 1
    return report


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--return-sha256", required=True)
    ap.add_argument("--dates", type=Path, required=True)
    ap.add_argument("--dates-sha256", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--part", choices=plan.PARTS, default="core", help="which return --runs holds")
    ap.add_argument("--boot", type=int, default=BOOT)
    from crisisbench.analysis import locked_ladder, recall
    locked_ladder.add_core_arguments(ap)
    a = ap.parse_args(argv)
    if a.out.exists():
        ap.error(f"{a.out} exists: production results are written once")
    if a.part == "ladder":
        locked_ladder.require_core(ap, a)
    locked = check_locks(a.runs, a.return_sha256, a.dates, a.dates_sha256, a.part)
    sources = {a.part: (a.runs, locked)}
    digests = {"part": a.part, "return_sha256": a.return_sha256.lower(), "dates_sha256": a.dates_sha256.lower()}
    if a.part == "ladder":
        sources["core"] = (a.core_runs, check_locks(a.core_runs, a.core_return_sha256, a.core_dates,
                                                    a.core_dates_sha256))
        digests.update(core_return_sha256=a.core_return_sha256.lower(), core_dates_sha256=a.core_dates_sha256.lower())
    cfg = yaml.safe_load(runner.MODELS_FILE.read_text(encoding="utf-8"))["models"]
    labels = scoring.load_labels()
    req = OUT_DIR / "requests"
    mains = {k: ident.load_model(k, a.runs / k, req, cutoff_of(locked["main"][k]), labels,
                                 raw_only=cutoff_of(locked["main"][k]) is None)
             for k in plan.part_models(a.part, cfg, "main")}
    ladder = ladder3 = None
    if a.part == "ladder":
        # models.yaml order, oldest release first
        rungs = [(k, *sources[plan.part_of(k)]) for k, m in cfg.items() if m["role"] == "ladder"]
        if any("step3" not in lock["releases"][k] for k, _, lock in rungs):
            raise ValueError("the cutoff file lacks the three-year sensitivity: rerun the dates stage with this version")
        ladder = [ident.load_model(k, runs / k, req, cutoff_of(lock["releases"][k]), labels, raw_only=True)
                  for k, runs, lock in rungs]
        ladder3 = [dataclasses.replace(r, cutoff=cutoff_of(lock["releases"][k], "step3"))
                   for r, (k, _, lock) in zip(ladder, rungs, strict=True)]
    v = ident.coverage_scale(recall.coverage_from_gdelt())
    rep = analyse(mains, ladder, labels, baselines.macro_features(), v, a.boot, ladder_three_year=ladder3)
    rep.update({**digests, "labels_sha256": freeze.sha(OUT_DIR / "labels.csv"), "synthetic": False})
    conditions = {}
    for key in plan.part_models(a.part, cfg):
        for step in plan.steps_for(runner.load_config(key)):
            conditions.setdefault(step.condition, []).append(key)
    rep["responses"] = response_accounting(a.runs, req, conditions)
    a.out.mkdir(parents=True)
    digest = locked_ladder.write_once(a.out / "results.json", rep)
    for name, text in tables(rep).items():
        with (a.out / name).open("x", encoding="utf-8", newline="\n") as f:
            f.write(text)
    print(digest, a.out / "results.json")


if __name__ == "__main__":
    main()

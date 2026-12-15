"""Production analysis of the lab return: language-model scores and memory premiums for the paper.

Runs only after both locks of `crisisbench.analysis.locked_ladder`:
1. the returned run folders match the digest the author recorded (`--return-sha256`);
2. the cutoff file from its `dates` stage matches the digest recorded before any forecast was read
   (`--dates-sha256`). It now dates every main model as well as the ladder rungs.

Then, for every main model, it scores the plain-arm forecasts against the baselines over 2005-2025, and
separately on the years after the model's locked cutoff, conditional on that proxy. It also scores a fixed
pool of the model with the logit and runs every identification estimator (item 18). The ladder premium is
estimated once for the ladder family. Results and tables are written once into a new folder; nothing is
overwritten, so a rerun cannot silently replace numbers already looked at.

    python -m crisisbench.analysis.production --runs data/crisisbench/runs --return-sha256 <H> \
        --dates data/crisisbench/paper/dates.json --dates-sha256 <D> --out data/crisisbench/paper/production
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import yaml

from crisisbench import OUT_DIR
from crisisbench.analysis import baselines, diagnostic, identification as ident, scoring
from crisisbench.run import freeze, runner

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


def analyse(mains: dict[str, ident.ModelData], ladder: list[ident.ModelData], labels: dict, macro: dict,
            v: dict, boot: int = BOOT, seed: int = SEED) -> dict:
    forecasts = baselines.all_baselines(labels, macro)
    base = {n: _window(f) for n, f in forecasts.items()}
    out = {"baselines": {n: scoring.compare(f, base["country"], labels) for n, f in base.items() if n != "country"},
           "models": {}}
    for name, m in sorted(mains.items()):
        out["models"][name] = {"cutoff": m.cutoff,
                               "diagnostic_inputs": diagnostic.inputs(m, labels, v, boot, seed),
                               "scores": score_model(model_forecasts(m), base, labels, m.cutoff),
                               "identification": _formal_rep(ident.identify(m, labels, v, None, B=boot, seed=seed), boot)}
    rungs = [r for r in ladder if r.cutoff is not None and r.raw]
    if len(rungs) >= 2 and len({r.cutoff for r in rungs}) >= 2:
        top = max(rungs, key=lambda r: r.cutoff)
        rep = ident.identify(top, labels, v, rungs, B=boot, seed=seed)
        est = formal(rep.get("estimates") or {}, boot)
        out["ladder"] = {"rungs": {r.name: r.cutoff for r in rungs}, "estimate": rep.get("ladder"),
                         "bootstrap": est.get("ladder"), "primary": True,
                         "draws": boot, "seed": seed}
    else:
        out["ladder"] = {"available": False, "reason": "needs two rungs with distinct locked cutoffs"}
    out["diagnostic"] = diagnostic.diagnose(out)
    return out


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
    lad = rep["ladder"].get("bootstrap")
    if lad:
        interval = ("95\\% interval [" + ", ".join(map(_num, lad["ci95"])) + "]"
                    if "ci95" in lad else "interval withheld")
        valid = f"{lad['valid_draws']}/{rep['ladder']['draws']} valid"
        detail = f"{_num(lad['point'])} ({_num(lad['se'])}), {interval}, {valid}"
    else:
        detail = "unavailable"
    rows.append(rf"\midrule Ladder (family) & \multicolumn{{4}}{{l}}{{{detail}}} \\")
    premiums = "\n".join([r"\begin{tabular}{lrrrr}\toprule",
                          r"Model & Transplant & Recall (lower) & Neutering (upper) & Across cutoff \\ \midrule",
                          *rows, r"\bottomrule\end{tabular}"])
    return {"llm_scores.tex": scores + "\n", "llm_premiums.tex": premiums + "\n"}


# ── the locked production run ────────────────────────────────────────────────

def check_locks(runs: Path, return_sha256: str, dates: Path, dates_sha256: str) -> dict:
    from crisisbench.analysis import locked_ladder
    if freeze.sha(dates) != dates_sha256.lower():
        raise ValueError("the cutoff file does not match its recorded digest")
    locked = freeze.read(dates)
    if locked.get("return_sha256") != return_sha256.lower():
        raise ValueError("the cutoff file was made from a different return")
    if "main" not in locked:
        raise ValueError("the cutoff file dates no main model: rerun the dates stage with this version")
    locked_ladder.check_return(runs, return_sha256)
    return locked


def cutoff_of(release: dict) -> int | None:
    return release["step"]["cutoff"]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--return-sha256", required=True)
    ap.add_argument("--dates", type=Path, required=True)
    ap.add_argument("--dates-sha256", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--boot", type=int, default=BOOT)
    a = ap.parse_args(argv)
    if a.out.exists():
        ap.error(f"{a.out} exists: production results are written once")
    locked = check_locks(a.runs, a.return_sha256, a.dates, a.dates_sha256)
    from crisisbench.analysis import recall
    cfg = yaml.safe_load(runner.MODELS_FILE.read_text(encoding="utf-8"))["models"]
    labels = scoring.load_labels()
    req = OUT_DIR / "requests"
    mains = {k: ident.load_model(k, a.runs / k, req, cutoff_of(locked["main"][k]), labels)
             for k, m in cfg.items() if m["role"] == "main"}
    ladder = [ident.load_model(k, a.runs / k, req, cutoff_of(locked["releases"][k]), labels)
              for k, m in cfg.items() if m["role"] == "ladder"]
    v = ident.coverage_scale(recall.coverage_from_gdelt())
    rep = analyse(mains, ladder, labels, baselines.macro_features(), v, a.boot)
    rep.update({"return_sha256": a.return_sha256.lower(), "dates_sha256": a.dates_sha256.lower(),
                "labels_sha256": freeze.sha(OUT_DIR / "labels.csv"), "synthetic": False})
    a.out.mkdir(parents=True)
    from crisisbench.analysis.locked_ladder import write_once
    digest = write_once(a.out / "results.json", rep)
    for name, text in tables(rep).items():
        with (a.out / name).open("x", encoding="utf-8", newline="\n") as f:
            f.write(text)
    print(digest, a.out / "results.json")


if __name__ == "__main__":
    main()

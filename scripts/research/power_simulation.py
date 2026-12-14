"""
Power simulation for the sovereign crisis forecasting benchmark.

Answers, before any data is scored: with the number of crises this panel can
hold, what is the smallest effect each preregistered test can detect?

Three analyses, all on simulated country-year panels with country clustering:

  rq1        Paired comparison of two forecasters' mean log score (RQ1).
  did        Lookahead premium as a difference-in-differences across a
             frontier model's training cutoff, against a memory-free floor (RQ2).
  neutering  Within-event test: the same frontier model with and without entity
             neutering, on pre-cutoff events only (RQ2, second identification).

Inference matches the design doc: per-country mean differences, then a t-test
across countries, so crises in one country are not treated as independent.

Run:  python -m scripts.research.power_simulation            (full, ~2-4 min)
      python -m scripts.research.power_simulation --sims 100 (quick)
Writes docs/research/power_simulation.md and power_simulation.json.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np
from scipy import stats

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "docs" / "research"

YEARS_PRE = 24          # 2000-2023
BETA = 2.2              # strength of latent risk on crisis odds
SD_COUNTRY = 0.8        # between-country spread of latent risk (clustering)
SHARED_ERR = 0.5        # correlation of two forecasters' errors (same public info)
ALPHAS = {"nominal": 0.05, "holm_worst": 0.05 / 6}


# ── helpers ──────────────────────────────────────────────────────────────────
def logistic(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def auc(score: np.ndarray, y: np.ndarray) -> float:
    pos, neg = score[y == 1], score[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = stats.rankdata(np.concatenate([pos, neg]))
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def calibrate(s: np.ndarray, y: np.ndarray, iters: int = 30) -> np.ndarray:
    """Logistic recalibration p = sigma(a + b s), fitted by Newton's method."""
    x = np.column_stack([np.ones_like(s), s])
    w = np.zeros(2)
    for _ in range(iters):
        p = logistic(x @ w)
        h = (x * (p * (1 - p) + 1e-9)[:, None]).T @ x + 1e-6 * np.eye(2)
        step = np.linalg.solve(h, x.T @ (y - p))
        w += step
        if np.abs(step).max() < 1e-8:
            break
    return np.clip(logistic(x @ w), 1e-6, 1 - 1e-6)


def log_score(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-observation log score (higher is better)."""
    return y * np.log(p) + (1 - y) * np.log(1 - p)


def cluster_test(diff: np.ndarray, country: np.ndarray, n_countries: int) -> float:
    """Two-sided p-value of a t-test on per-country mean differences."""
    per_c = np.bincount(country, weights=diff, minlength=n_countries) / np.maximum(
        np.bincount(country, minlength=n_countries), 1)
    return float(stats.ttest_1samp(per_c, 0.0).pvalue)


# ── world and forecasters ────────────────────────────────────────────────────
def intercept_for_rate(rate: float, rng: np.random.Generator) -> float:
    z = rng.normal(0, SD_COUNTRY, 4000)[:, None] + rng.normal(0, 1, (4000, 50))
    lo, hi = -15.0, 5.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if logistic(mid + BETA * z).mean() < rate else (lo, mid)
    return (lo + hi) / 2


def world(n_countries: int, n_years: int, alpha: float, rng: np.random.Generator):
    z = (rng.normal(0, SD_COUNTRY, n_countries)[:, None]
         + rng.normal(0, 1, (n_countries, n_years))).ravel()
    y = (rng.random(z.size) < logistic(alpha + BETA * z)).astype(float)
    country = np.repeat(np.arange(n_countries), n_years)
    return z, y, country


def noise_for_auc(target: float, alpha: float, rng: np.random.Generator) -> float:
    """Forecaster noise sd that yields the target AUC (bisection on a large sample)."""
    z, y, _ = world(3000, 40, alpha, rng)
    e = rng.normal(0, 1, z.size)
    lo, hi = 0.0, 20.0
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if auc(z + mid * e, y) > target else (lo, mid)
    return (lo + hi) / 2


def correlated_errors(n: int, rng: np.random.Generator, k: int = 2) -> list[np.ndarray]:
    shared = rng.normal(0, 1, n)
    return [SHARED_ERR * shared + np.sqrt(1 - SHARED_ERR**2) * rng.normal(0, 1, n) for _ in range(k)]


# ── analyses ─────────────────────────────────────────────────────────────────
def run_rq1(sims: int, rng: np.random.Generator) -> list[dict]:
    base_auc = 0.78  # VisibleHand's reported live AUC is about 0.79
    rows = []
    for rate in (0.05, 0.08):
        alpha = intercept_for_rate(rate, rng)
        sd_a = noise_for_auc(base_auc, alpha, rng)
        for n_c in (44, 80, 120):
            for delta in (0.02, 0.04, 0.06, 0.08, 0.10, 0.12):
                sd_b = noise_for_auc(base_auc + delta, alpha, rng)
                pvals, positives = [], []
                for _ in range(sims):
                    z, y, c = world(n_c, YEARS_PRE + 2, alpha, rng)
                    ea, eb = correlated_errors(z.size, rng)
                    pa, pb = calibrate(z + sd_a * ea, y), calibrate(z + sd_b * eb, y)
                    pvals.append(cluster_test(log_score(pb, y) - log_score(pa, y), c, n_c))
                    positives.append(y.sum())
                pvals = np.array(pvals)
                rows.append({
                    "rate": rate, "countries": n_c, "delta_auc": delta,
                    "mean_positives": float(np.mean(positives)),
                    **{f"power_{k}": float((pvals < a).mean()) for k, a in ALPHAS.items()},
                })
    return rows


def run_did(sims: int, rng: np.random.Generator) -> list[dict]:
    rate = 0.06
    alpha = intercept_for_rate(rate, rng)
    sd_f, sd_0 = noise_for_auc(0.80, alpha, rng), noise_for_auc(0.70, alpha, rng)
    rows = []
    for n_c in (44, 80):
        for years_post in (3, 5, 8):
            for recall in (0.1, 0.2, 0.3, 0.5):
                pvals, premium_auc, post_pos = [], [], []
                n_years = YEARS_PRE + years_post
                for _ in range(sims):
                    z, y, c = world(n_c, n_years, alpha, rng)
                    post = np.tile(np.arange(n_years) >= YEARS_PRE, n_c)
                    ef, e0 = correlated_errors(z.size, rng)
                    remembered = (~post) & (rng.random(z.size) < recall)
                    s_f = z + sd_f * ef + remembered * 3.0 * (2 * y - 1)
                    p_f, p_0 = calibrate(s_f, y), calibrate(z + sd_0 * e0, y)
                    d = log_score(p_f, y) - log_score(p_0, y)
                    per_pre = np.bincount(c[~post], weights=d[~post], minlength=n_c) / YEARS_PRE
                    per_post = np.bincount(c[post], weights=d[post], minlength=n_c) / years_post
                    pvals.append(float(stats.ttest_1samp(per_pre - per_post, 0.0).pvalue))
                    premium_auc.append(auc(s_f[~post], y[~post]) - 0.80)
                    post_pos.append(y[post].sum())
                pvals = np.array(pvals)
                rows.append({
                    "countries": n_c, "post_years": years_post, "recall_share": recall,
                    "memory_auc_gain": float(np.nanmean(premium_auc)),
                    "mean_post_positives": float(np.mean(post_pos)),
                    **{f"power_{k}": float((pvals < a).mean()) for k, a in ALPHAS.items()},
                })
    return rows


def run_neutering(sims: int, rng: np.random.Generator) -> list[dict]:
    rate = 0.06
    alpha = intercept_for_rate(rate, rng)
    sd_f = noise_for_auc(0.80, alpha, rng)
    sd_n = noise_for_auc(0.78, alpha, rng)  # neutering also removes some honest information
    rows = []
    for n_c in (44, 80):
        for recall in (0.05, 0.1, 0.2, 0.3):
            pvals, gains = [], []
            for _ in range(sims):
                z, y, c = world(n_c, YEARS_PRE, alpha, rng)
                ef, en = correlated_errors(z.size, rng)
                remembered = rng.random(z.size) < recall
                s_f = z + sd_f * ef + remembered * 3.0 * (2 * y - 1)
                p_f, p_n = calibrate(s_f, y), calibrate(z + sd_n * en, y)
                pvals.append(cluster_test(log_score(p_f, y) - log_score(p_n, y), c, n_c))
                gains.append(auc(s_f, y) - 0.80)
            pvals = np.array(pvals)
            rows.append({
                "countries": n_c, "recall_share": recall,
                "memory_auc_gain": float(np.nanmean(gains)),
                **{f"power_{k}": float((pvals < a).mean()) for k, a in ALPHAS.items()},
            })
    return rows


# ── report ───────────────────────────────────────────────────────────────────
def mde(rows: list[dict], key: str = "power_nominal") -> dict:
    out = {}
    for r in rows:
        k = (r["rate"], r["countries"])
        if r[key] >= 0.8 and k not in out:
            out[k] = r["delta_auc"]
    return out


def to_markdown(res: dict) -> str:
    def pct(x: float) -> str:
        return f"{100 * x:.0f}%"

    rq1 = res["rq1"]
    lines = [
        "# Power simulation",
        "",
        f"Generated by `scripts/research/power_simulation.py` ({res['sims']} simulations per cell, seed {res['seed']}).",
        "Simulated country-year panels with country clustering; per-country mean differences tested across countries.",
        "Power is shown at the nominal 5% level and at the strictest Holm level for six hypotheses (0.83%).",
        "",
        "## RQ1: two forecasters, paired log score",
        "",
        "Baseline forecaster AUC 0.78. The second forecaster's AUC is higher by the stated amount. Errors correlate at 0.5.",
        "",
        "| Crisis rate | Countries | Mean crises | AUC gain | Power, 5% | Power, Holm |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rq1:
        lines.append(f"| {pct(r['rate'])} | {r['countries']} | {r['mean_positives']:.0f} | +{r['delta_auc']:.2f} "
                     f"| {pct(r['power_nominal'])} | {pct(r['power_holm_worst'])} |")
    lines += ["", "Smallest AUC gain detected with 80% power at 5%:", ""]
    for (rate, n_c), d in sorted(mde(rq1).items()):
        lines.append(f"- {pct(rate)} crisis rate, {n_c} countries: +{d:.2f}")
    lines += [
        "",
        "## RQ2a: lookahead premium by difference-in-differences",
        "",
        "Frontier AUC 0.80 without memory, memory-free floor 0.70. Before the cutoff, the frontier model recalls a share",
        "of outcomes. The test compares its lead over the floor before and after its training cutoff.",
        "",
        "| Countries | Years after cutoff | Mean crises after cutoff | Recalled share | AUC gain from memory | Power, 5% | Power, Holm |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in res["did"]:
        lines.append(f"| {r['countries']} | {r['post_years']} | {r['mean_post_positives']:.0f} | {pct(r['recall_share'])} "
                     f"| +{r['memory_auc_gain']:.2f} | {pct(r['power_nominal'])} | {pct(r['power_holm_worst'])} |")
    lines += [
        "",
        "## RQ2b: entity neutering, within event",
        "",
        "The same frontier model with and without neutering, on pre-cutoff events. Neutering removes memory and also",
        "costs 0.02 AUC of honest information.",
        "",
        "| Countries | Recalled share | AUC gain from memory | Power, 5% | Power, Holm |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in res["neutering"]:
        lines.append(f"| {r['countries']} | {pct(r['recall_share'])} | +{r['memory_auc_gain']:.2f} "
                     f"| {pct(r['power_nominal'])} | {pct(r['power_holm_worst'])} |")
    lines += [
        "",
        "## Assumptions",
        "",
        f"- Latent crisis risk = country effect (sd {SD_COUNTRY}) + yearly shock (sd 1); crisis odds slope {BETA}.",
        f"- Two forecasters share {SHARED_ERR:.0%} of their error, because they read the same public information.",
        "- Forecasts are recalibrated in-sample, which flatters both forecasters equally.",
        "- A recalled outcome moves the frontier model's signal 3 noise-free units towards the truth.",
        "- Years are independent within a country apart from the shared country effect.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sims", type=int, default=400)
    ap.add_argument("--seed", type=int, default=20261214)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    res = {"sims": args.sims, "seed": args.seed,
           "rq1": run_rq1(args.sims, rng), "did": run_did(args.sims, rng),
           "neutering": run_neutering(args.sims, rng)}
    res["seconds"] = round(time.time() - t0, 1)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "power_simulation.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (OUT_DIR / "power_simulation.md").write_text(to_markdown(res), encoding="utf-8")
    print(f"done in {res['seconds']}s -> {OUT_DIR / 'power_simulation.md'}")


if __name__ == "__main__":
    main()

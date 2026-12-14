"""
Simulation check for identity transplants (crisisbench/analysis/transplant.py).

A simulated forecaster has legitimate skill, a country prior, and a memory of
pre-cutoff outcomes that pulls its forecast towards what happened, more strongly for
well-covered crises. It recognises the true country from anonymised evidence with a
probability that rises with coverage. Anonymising further hides more but also
destroys signal. The true memory premium is known, so each estimator can be checked:

  naive        raw backtest score, read as skill (premium assumed zero)
  neutered     raw minus deeply anonymised score (the current item-18 estimator b)
  transplant   raw minus the transplant-cleaned score, at gamma = 1, with the
               bound over gamma in [0, 2]

Scenarios vary memory strength, gamma (how strongly memory acts when recognition
comes from the evidence rather than the name), and the number of transplanted labels
per evidence unit. A placebo checks that lambda is zero after the training cutoff.

Run:  python -m scripts.research.transplant_simulation [--sims 200]
Writes docs/research/transplant_simulation.md.
"""

from __future__ import annotations

import argparse
import pathlib

import numpy as np

from crisisbench.analysis import transplant as tp

ROOT = pathlib.Path(__file__).resolve().parents[2]
N, T, CUTOFF = 80, 26, 22          # years 0..21 before the cutoff (2000-2021), 22..25 after
PROBES = 10                        # self-identification samples per dossier


def world(rng, kappa: float):
    u = rng.normal(0, 0.8, N)[:, None]
    w = rng.normal(0, 0.5, T)[None, :]
    z = u + w + rng.normal(0, 1, (N, T))
    y = (rng.random((N, T)) < tp.logistic(-3.2 + z)).astype(int)
    v = np.exp(rng.normal(0, 0.5, (N, T))) * (1 + 1.5 * y)               # coverage, higher for crises
    pre = np.arange(T)[None, :] < CUTOFF
    k = np.where(pre, kappa * v ** 0.8 * np.exp(rng.normal(0, 0.15, (N, T))), 0.0)  # proxy is imperfect
    mem = k * (2 * y - 1)
    s = z + rng.normal(0, 1.0, (N, T))                                   # signal in the dossier
    rho = tp.logistic(-0.8 + 1.2 * np.log(v))                            # recognition from evidence
    return dict(u=u.ravel(), y=y, v=v, mem=mem, s=s, rho=rho, pre=pre)


def legit(s, h_country):
    return -3.0 + 0.7 * s + h_country


def simulate(rng, kappa=1.0, gamma=1.0, K=4, noise=0.3, keep=0.15, loss=0.7):
    W = world(rng, kappa)
    y, v, mem, s, rho = (W[k].ravel() for k in ("y", "v", "mem", "s", "rho"))
    country = np.repeat(np.arange(N), T)
    year = np.tile(np.arange(T), N)
    h = 0.5 * W["u"]                                                     # what the name alone tells
    clean = legit(s, h[country])
    eps = rng.normal(0, noise, N * T)
    raw = clean + mem + eps
    # deep anonymisation: names gone (no country prior), numbers perturbed (loss),
    # recognition from the evidence cut to a share `keep` of what it was
    deep = legit(s + rng.normal(0, loss, N * T), 0) + gamma * keep * rho * mem + eps
    # transplants: same evidence (names swapped), K other countries, same year
    ev = np.repeat(np.arange(N * T), K)
    lab = np.concatenate([rng.choice(np.delete(np.arange(N), c), K, replace=False) for c in country])
    lab_cell = lab * T + year[ev]
    r = rho[ev]
    f = (legit(s[ev], h[lab]) + gamma * r * mem[ev] + (1 - r) * mem[lab_cell]
         + rng.normal(0, noise, len(ev)))
    rho_a = rng.binomial(PROBES // 2, rho) / (PROBES // 2)      # two halves of the probes
    rho_b = rng.binomial(PROBES // 2, rho) / (PROBES // 2)
    rho_hat = (rho_a + rho_b) / 2
    pre_u = np.broadcast_to(W["pre"], (N, T)).ravel()
    fit_ = tp.fit(f, ev, lab, rho_hat, y[lab_cell], v[lab_cell], country[ev])
    b = tp.premium_bounds(raw, fit_, country, rho_hat, y, v, gamma_max=3.0, cluster=country, pre=pre_u)
    true = tp.log_score(raw, y).mean() - tp.log_score(raw - mem, y).mean()   # same noise, memory removed
    g_hat = tp.estimate_gamma(fit_, raw, country, rho_a, rho_b, y, v, pre_u)
    est = tp.log_score(raw, y).mean() - tp.log_score(
        tp.clean_logits(fit_, country, rho_hat, y, v, g_hat, pre_u), y).mean()
    neut = tp.log_score(raw, y).mean() - tp.log_score(deep, y).mean()
    # placebo: transplanted rows whose label year is after the cutoff
    post = ~W["pre"].ravel()[year[ev]]
    ev_p = np.unique(ev[post], return_inverse=True)[1]
    pl = tp.fit(f[post], ev_p, lab[post], rho_hat[np.unique(ev[post])], y[lab_cell[post]],
                v[lab_cell[post]], country[ev[post]])
    return dict(true=true, naive=0.0, neutered=neut, point=b["point"], estimated=est, gamma_hat=g_hat, low=b["low_ci"], high=b["high_ci"],
                lam0=fit_.lam[0], placebo_t=pl.lam[0] / pl.se[0])


def run(sims, scenarios, seed=7):
    rng = np.random.default_rng(seed)
    out = []
    for sc in scenarios:
        rows = [simulate(rng, **sc) for _ in range(sims)]
        R = {k: np.array([r[k] for r in rows]) for k in rows[0]}
        res = {"scenario": sc, "true": R["true"].mean()}
        res["gamma_hat"] = R["gamma_hat"].mean()
        for est in ("naive", "neutered", "point", "estimated"):
            err = R[est] - R["true"]
            res[est] = (err.mean(), np.sqrt((err ** 2).mean()))
        res["covered"] = np.mean((R["low"] <= R["true"]) & (R["true"] <= R["high"]))
        res["width"] = (R["high"] - R["low"]).mean()
        res["placebo_reject"] = np.mean(np.abs(R["placebo_t"]) > 1.96)
        out.append(res)
    return out


def to_markdown(res, sims):
    lines = ["# Identity transplants: simulation check", "",
             f"{sims} simulated panels per row: 80 countries x 26 years, one crisis type at about 6%, "
             "training cutoff after year 22. Premium and errors are in mean log score per country-year "
             "(nats; higher score is better). Bias and RMSE are the estimate minus the true premium.", "",
             "| Memory | gamma | Labels | Anonymising: recognition kept, signal noise | True premium | Naive bias | Neutered bias | Transplant bias (gamma = 1) "
             "| Transplant bias (gamma estimated) | RMSE (gamma estimated) | Mean gamma estimate | Bound covers truth | Bound width | Placebo false alarms |",
             "|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in res:
        sc = r["scenario"]
        lines.append(f"| {sc['kappa']} | {sc['gamma']} | {sc['K']} | {sc.get('keep', 0.15):.0%}, {sc.get('loss', 0.7)} | {r['true']:.4f} | {r['naive'][0]:+.4f} "
                     f"| {r['neutered'][0]:+.4f} | {r['point'][0]:+.4f} | {r['estimated'][0]:+.4f} | {r['estimated'][1]:.4f} | {r['gamma_hat']:.2f} "
                     f"| {r['covered']:.0%} | {r['width']:.4f} | {r['placebo_reject']:.0%} |")
    lines += ["", "Bound: the premium over gamma in [0, 3], widened by 1.96 country-clustered standard errors. Placebo: share of panels in which lambda, "
              "estimated on years after the cutoff only, is significant at 5% (should be about 5%)."]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=200)
    a = ap.parse_args()
    scenarios = ([dict(kappa=k, gamma=1.0, K=4) for k in (0.0, 0.5, 1.0, 2.0)]
                 + [dict(kappa=1.0, gamma=g, K=4) for g in (0.0, 0.5, 2.0)]
                 + [dict(kappa=1.0, gamma=1.0, K=k) for k in (2, 8)]
                 + [dict(kappa=1.0, gamma=1.0, K=4, keep=kp, loss=ls)
                    for kp, ls in ((0.6, 0.7), (0.9, 0.7), (0.15, 1.5), (0.6, 1.5))])
    res = run(a.sims, scenarios)
    md = to_markdown(res, a.sims)
    (ROOT / "docs" / "research" / "transplant_simulation.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()

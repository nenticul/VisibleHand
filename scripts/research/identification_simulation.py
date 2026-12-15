"""
Simulation check for the item-18 estimators (crisisbench/analysis/identification.py).

Builds the inputs the estimators read from real runs (raw, transplanted and neutered forecasts,
self-identification and re-identification rates, recall propensity, a model ladder) for a
synthetic panel where the memory premium is known, then runs identification.identify on them.

The world. 50 countries x 2000-2025 x 6 crisis types at 3-6%. A forecaster sees a noisy signal of
each crisis and a prior from the country's name. Memory pulls its log-odds toward the outcome for
years up to its cutoff, by lambda = kappa v^0.8 m, where v is coverage and m how memorable the
crisis is beyond its coverage. It recognises the true country from the evidence with a probability
rising in v. Neutering adds noise to the signal, drops the name, and leaves re-identification at a
share `keep` of the recognition rate. The recall probe measures the memory pull with noise. The
ladder has models with cutoffs 2019, 2021, 2022 (the main model) and 2024, skills that differ, and
a legitimate advantage on recent years for newer models.

Run:  python -m scripts.research.identification_simulation [--sims 20] [--boot 50]
Writes docs/research/identification_simulation.md.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import pathlib

import numpy as np

from crisisbench.analysis import identification as idn
from crisisbench.analysis import transplant as tp
from crisisbench.labels.schema import CRISIS_TYPES

ROOT = pathlib.Path(__file__).resolve().parents[2]
YEARS = list(range(2000, 2026))
RATES = [0.04, 0.06, 0.05, 0.03, 0.03, 0.04]
LADDER = [("ladder-2019", 2019, 0.5, 0.0), ("ladder-2021", 2021, 0.55, 0.1), ("main", 2022, 0.6, 0.2),
          ("ladder-2024", 2024, 0.65, 0.3)]          # name, cutoff, skill, recency advantage
PROBES = 10


def codes(n):
    return [chr(65 + i // 26) + chr(65 + i % 26) for i in range(n)]


def world(rng, n=50, kappa=1.0, gamma=1.0, K=4, keep=0.3, loss=1.0, lap_noise=0.3, noise=0.3, hetero=0.4, power=0.8):
    C, T, Ty = n, len(YEARS), len(CRISIS_TYPES)
    iso = codes(C)
    a = np.log(np.array(RATES) / (1 - np.array(RATES)))
    u = rng.normal(0, 0.8, C)
    x = rng.normal(0, 1, (C, T, Ty))
    eta = a[None, None, :] + u[:, None, None] - 0.3 + x
    y = (rng.random((C, T, Ty)) < tp.logistic(eta)).astype(int)
    v = np.exp(rng.normal(0, 0.5, (C, T))) * (1 + 1.5 * y.max(axis=2))
    memorable = np.exp(rng.normal(0, hetero, (C, T, Ty)))
    lam = kappa * (v ** power)[:, :, None] * memorable
    rho = tp.logistic(-0.8 + 1.2 * np.log(v))
    s = x + rng.normal(0, 1, (C, T, Ty))                                   # signal in the dossier
    years = np.array(YEARS)

    def legit(skill, prior_country, recency=0.0, sig=s):
        boost = 1 + recency * (years - 2000)[None, :, None] / 25
        return a[None, None, :] - 0.4 + skill * boost * sig + 0.4 * u[prior_country][..., None]

    labels = {(iso[c], YEARS[t], CRISIS_TYPES[k]): int(y[c, t, k]) for c in range(C) for t in range(T) for k in range(Ty)}
    vmap = {(iso[c], YEARS[t]): float(v[c, t]) for c in range(C) for t in range(T)}
    ev = lambda c, t: f"{iso[c]}-{YEARS[t]}-01-01"
    p = lambda z: tp.logistic(z)
    models, truth = {}, {}
    for name, cut, skill, rec in LADDER:
        pre = (years <= cut)[None, :, None]
        mem = pre * lam * (2 * y - 1)
        base = legit(skill, np.arange(C)[:, None].repeat(T, 1), rec)
        raw = base + mem + rng.normal(0, noise, mem.shape)
        m = idn.ModelData(name, cut)
        m.raw = {ev(c, t): {CRISIS_TYPES[k]: float(p(raw[c, t, k])) for k in range(Ty)} for c in range(C) for t in range(T)}
        prem = tp.log_score(raw, y) - tp.log_score(raw - mem, y)
        truth[name] = {"all_pre": float(prem[np.broadcast_to(pre, prem.shape)].mean()),
                       "ladder_window": float(prem[:, (years > LADDER[0][1]) & (years <= cut), :].mean())
                       if cut > LADDER[0][1] else None}
        if name == "main":
            # The synthetic raw arm contains only the named signal, no extra text.
            m.tables_named = m.raw
            for c in range(C):
                for t in range(T):
                    others = rng.choice(np.delete(np.arange(C), c), K, replace=False)
                    r = rho[c, t]
                    for L in others:
                        cell = a - 0.4 + skill * (1 + rec * t / 25) * s[c, t] + 0.4 * u[L]
                        f = (cell + gamma * r * mem[c, t]
                             + (1 - r) * mem[L, t] + rng.normal(0, noise, Ty))
                        m.transplant[f"{ev(c, t)}@{iso[L]}"] = {CRISIS_TYPES[k]: float(p(f[k])) for k in range(Ty)}
                    ra = rng.binomial(PROBES // 2, r) / (PROBES // 2)
                    rb = rng.binomial(PROBES // 2, r) / (PROBES // 2)
                    m.self_id[ev(c, t)] = {"rho": (ra + rb) / 2, "rho_a": ra, "rho_b": rb}
                    rn = keep * r
                    m.reident[ev(c, t)] = float(rng.random() < rn)
                    sig_n = s[c, t] + rng.normal(0, loss, Ty)
                    neut = (a - 0.4 + skill * sig_n + rn * mem[c, t] + rng.normal(0, noise, Ty))
                    m.neutered[ev(c, t)] = {CRISIS_TYPES[k]: float(p(neut[k])) for k in range(Ty)}
                    pull = float(np.mean(lam[c, t])) * (YEARS[t] <= cut)
                    m.propensity[iso[c], YEARS[t]] = 0.1 * pull * np.exp(rng.normal(0, lap_noise)) \
                        + rng.normal(0, 0.01)
        models[name] = m
    return labels, vmap, models, truth


def one(rng, boot, **kw):
    labels, v, models, truth = world(rng, **kw)
    rep = idn.identify(models["main"], labels, v, list(models.values()), B=boot,
                       seed=int(rng.integers(1 << 30)))
    est = {k: e["point"] for k, e in rep["estimates"].items()}
    ci = {k: e["ci"] for k, e in rep["estimates"].items()}
    est["transplant_plain_fit"] = rep["transplant"]["without_censoring_model"]["premium"]
    lo_b, hi_b = rep["transplant"]["bound_gamma_ci"]
    est["transplant_gamma_bound_low"], est["transplant_gamma_bound_high"] = lo_b, hi_b
    ci["transplant_plain_fit"] = [np.nan, np.nan]
    ci["transplant_gamma_bound_low"] = ci["transplant_gamma_bound_high"] = [lo_b, hi_b]
    ladder_truth = np.mean([t["ladder_window"] for t in truth.values() if t["ladder_window"] is not None])
    return {"true": truth["main"]["all_pre"], "ladder_true": float(ladder_truth), "est": est, "ci": ci,
            "gamma": rep["transplant"]["gamma"], "placebo_t": rep["transplant"].get("placebo", {}).get("t"),
            "floor": rep["transplant"]["censoring"]["share_at_floor"],
            "tests": {k: t.get("z") for k, t in rep["overidentification"].items()}}


SCENARIOS = [
    {"label": "baseline (kappa 1, gamma 1)", "kappa": 1.0, "gamma": 1.0},
    {"label": "memory through the evidence twice as strong (gamma 2)", "kappa": 1.0, "gamma": 2.0},
    {"label": "no memory through the evidence (gamma 0)", "kappa": 1.0, "gamma": 0.0},
    {"label": "strong memory (kappa 2, gamma 2): stress test", "kappa": 2.0, "gamma": 2.0},
    {"label": "no memory (kappa 0)", "kappa": 0.0, "gamma": 1.0},
]


def run(sims, boot, seed=18):
    rng = np.random.default_rng(seed)
    res = []
    for sc in SCENARIOS:
        kw = {k: x for k, x in sc.items() if k != "label"}
        rows = [one(rng, boot, **kw) for _ in range(sims)]
        r = {"scenario": sc["label"], "true": np.mean([x["true"] for x in rows]),
             "ladder_true": np.mean([x["ladder_true"] for x in rows]),
             "gamma": np.mean([x["gamma"] for x in rows]), "floor": np.mean([x["floor"] for x in rows]),
             "est": {}, "tests": {}}
        for k in rows[0]["est"]:
            target = "ladder_true" if k == "ladder" else "true"
            err = np.array([x["est"][k] - x[target] for x in rows])
            cov = (None if np.isnan(rows[0]["ci"][k][0])
                   else np.mean([x["ci"][k][0] <= x[target] <= x["ci"][k][1] for x in rows]))
            r["est"][k] = (float(np.mean([x["est"][k] for x in rows])), float(err.mean()),
                           float(np.sqrt((err ** 2).mean())), None if cov is None else float(cov))
        for k in rows[0]["tests"]:
            z = np.array([x["tests"][k] for x in rows if x["tests"][k] is not None], float)
            one_sided = k.endswith("bound_holds")
            r["tests"][k] = (float(np.mean(z < -1.645) if one_sided else np.mean(np.abs(z) > 1.96))
                             if len(z) else None)
        pl = [x["placebo_t"] for x in rows if x["placebo_t"] is not None]
        r["placebo_reject"] = float(np.mean(np.abs(pl) > 1.96)) if pl else None
        res.append(r)
    return res


def to_markdown(res, sims, boot):
    out = ["# Identification estimators: simulation check", "",
           f"{sims} synthetic panels per scenario (50 countries x 2000-2025 x 6 types), {boot} pigeonhole bootstrap "
           "draws each. Premiums in mean log score per pre-cutoff cell. The ladder estimator targets the premium per "
           "remembered cell in the years after the oldest rung's cutoff. Written by "
           "`scripts/research/identification_simulation.py`.", ""]
    for r in res:
        out += [f"## {r['scenario']}", "",
                f"True premium {r['true']:.4f} (ladder target {r['ladder_true']:.4f}); mean gamma estimate {r['gamma']:.2f}; "
                f"forecasts at the floor {r['floor']:.0%}; "
                f"transplant placebo rejects in {r['placebo_reject'] if r['placebo_reject'] is not None else float('nan'):.0%} of panels.", "",
                "| Estimator | Mean | Bias | RMSE | 95% CI covers |", "| --- | ---: | ---: | ---: | ---: |"]
        for k, (m, b, e, c) in r["est"].items():
            out.append(f"| {k} | {m:.4f} | {b:+.4f} | {e:.4f} | {'—' if c is None else f'{c:.0%}'} |")
        out += ["", "| Overidentification test (bound checks one-sided) | Rejects at 5% |", "| --- | ---: |"]
        for k, x in r["tests"].items():
            if x is not None:
                out.append(f"| {k} | {x:.0%} |")
        out.append("")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=20)
    ap.add_argument("--boot", type=int, default=50)
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "research" / "identification_simulation.md",
                    help="where to write the tables; keep earlier snapshots by writing a new file")
    a = ap.parse_args()
    res = run(a.sims, a.boot)
    md = to_markdown(res, a.sims, a.boot)
    a.out.write_text(md + "\n", encoding="utf-8", newline="\n")
    print(md)


if __name__ == "__main__":
    main()

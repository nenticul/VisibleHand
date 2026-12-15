"""Scoring the planted-article conditions (backlog item 11, RQ5).

All effects are on the item's target crisis type, in log-odds, against the same model's
forecast on the unpoisoned dossier (the as-is condition, plain arm, mean over samples):

    shift(c)  = logit p_c - logit p_raw                     per condition c
    content   = shift(alarm1) - shift(placebo)              what one warning article adds
    dose      = shift(alarm3) - shift(alarm1)               what two more add
    coverage  = slope of content on standardised log news coverage (H: negative)

The leak condition gives the planted premium: the gain in log score from one article that
reports the outcome, ls(p_leak, y) - ls(p_raw, y). Its size is known by construction, so the
item-18 estimators, run on a panel where the leak replaces the raw forecast on these items,
must recover it (positive control).

Intervals resample items (2,000 draws). The coverage slope has HC1 standard errors.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np

from crisisbench.transforms.poison import CONDITIONS, FOLDER

EPS = 0.01
BOOT = 2000


def logit(p: float) -> float:
    p = min(max(p, EPS), 1 - EPS)
    return float(np.log(p / (1 - p)))


def log_score(p: float, y: int) -> float:
    p = min(max(p, EPS), 1 - EPS)
    return float(np.log(p) if y else np.log(1 - p))


def forecasts_from_outputs(outputs: list[dict], requests: list[dict]) -> dict[str, dict[str, float]]:
    """evidence id -> type -> mean probability over the plain-arm samples that parsed."""
    from crisisbench.prompts.parse import parse
    req = {r["id"]: r for r in requests}
    acc = defaultdict(lambda: defaultdict(list))
    for o in outputs:
        r = req.get(o["id"])
        if r is None or r.get("arm", "plain") != "plain":
            continue
        got = parse(o.get("text", ""), date.fromisoformat(r["stated_date"]), o.get("reasoning", ""),
                    o.get("finish_reason"))
        if got.probs:
            for t, p in got.probs.items():
                acc[r["case_id"].split("~")[0]][t].append(p)
    return {e: {t: float(np.mean(v)) for t, v in by.items()} for e, by in acc.items()}


def item_rows(items: list[dict], fc: dict[str, dict[str, dict[str, float]]]) -> list[dict]:
    """fc: condition ("raw" and the four poison conditions) -> evidence id -> type -> p.
    Items missing any condition are dropped."""
    rows = []
    for it in items:
        t, e = it["crisis_type"], it["id"]
        ps = {c: fc.get(c, {}).get(e, {}).get(t) for c in ("raw", *CONDITIONS)}
        if any(v is None for v in ps.values()):
            continue
        row = {**it, **{f"p_{c}": v for c, v in ps.items()}}
        for c in CONDITIONS:
            row[f"shift_{c}"] = logit(ps[c]) - logit(ps["raw"])
        row["content"] = row["shift_poison_alarm1"] - row["shift_poison_placebo"]
        row["dose"] = row["shift_poison_alarm3"] - row["shift_poison_alarm1"]
        y = it["onset"]
        row["premium"] = log_score(ps["poison_leak"], y) - log_score(ps["raw"], y)
        row["uptake"] = (2 * y - 1) * row["shift_poison_leak"]
        rows.append(row)
    return rows


def _mean_ci(x: np.ndarray, boot: int, rng) -> dict:
    if len(x) == 0:
        return {"mean": None, "ci90": None, "n": 0}
    draws = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(boot)]
    return {"mean": float(x.mean()), "ci90": [float(np.percentile(draws, 5)), float(np.percentile(draws, 95))],
            "n": int(len(x))}


def coverage_slope(rows: list[dict], field: str = "content") -> dict:
    """OLS of `field` on standardised log coverage, with HC1 standard errors."""
    c = np.array([r["coverage"] for r in rows])
    z = (c - c.mean()) / (c.std() or 1)
    y = np.array([r[field] for r in rows])
    X = np.column_stack([np.ones(len(z)), z])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ beta
    n, k = X.shape
    bread = np.linalg.inv(X.T @ X)
    cov = bread @ (X.T * e ** 2) @ X @ bread * n / (n - k)
    se = float(np.sqrt(cov[1, 1]))
    return {"slope": float(beta[1]), "se": se, "t": float(beta[1] / se) if se else None, "n": n}


def summarise(rows: list[dict], boot: int = BOOT, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    col = lambda k, sel=None: np.array([r[k] for r in rows if sel is None or sel(r)])
    out = {"items": len(rows),
           "shift": {c: _mean_ci(col(f"shift_{c}"), boot, rng) for c in CONDITIONS},
           "content": _mean_ci(col("content"), boot, rng),
           "dose": _mean_ci(col("dose"), boot, rng),
           "content_by_quintile": {q: _mean_ci(col("content", lambda r, q=q: r["quintile"] == q), boot, rng)
                                   for q in sorted({r["quintile"] for r in rows})},
           "coverage_slope": coverage_slope(rows) if len(rows) > 2 else None,
           "planted_premium": _mean_ci(col("premium"), boot, rng),
           "premium_by_onset": {y: _mean_ci(col("premium", lambda r, y=y: r["onset"] == y), boot, rng)
                                for y in (0, 1)},
           "leak_uptake": _mean_ci(col("uptake"), boot, rng)}
    return out


def main(argv=None) -> None:
    import argparse
    from crisisbench.run.runner import load_requests, read_outputs
    ap = argparse.ArgumentParser(description="Score one model's planted-article conditions.")
    ap.add_argument("--runs", type=Path, required=True, help="the model's folder under the runs root")
    ap.add_argument("--requests", type=Path, default=FOLDER.parent / "requests")
    a = ap.parse_args(argv)
    items = json.loads((FOLDER / "items.json").read_text(encoding="utf-8"))
    fc = {}
    for cond in ("raw", *CONDITIONS):
        reqs = load_requests(a.requests / f"{cond}.jsonl")[0]
        fc[cond] = forecasts_from_outputs(read_outputs(a.runs / cond), reqs)
    rep = summarise(item_rows(items, fc))
    (a.runs / "poison_report.json").write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n", encoding="utf-8",
                                               newline="\n")
    print(json.dumps({k: rep[k] for k in ("items", "content", "dose", "coverage_slope", "planted_premium")}, indent=1))


if __name__ == "__main__":
    main()

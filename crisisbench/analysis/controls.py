"""Offline item 5 diagnostics on a verified return. Only aggregates leave this process."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import yaml

from crisisbench import OUT_DIR
from crisisbench.analysis import identification, locked_ladder, poison, production, scoring
from crisisbench.prompts.identify import parse_identity
from crisisbench.run import freeze, plan, runner


def date_fit(forecasts, labels, shift):
    """OLS on the two realized indicators with an intercept, on joint support only."""
    if shift not in (-2, 2):
        raise ValueError("use one direction at a time")
    rows = [(labels[c,t,h], labels[c,t+shift,h], forecasts[c,t,h])
            for c,t,h in sorted(forecasts) if (c,t,h) in labels and (c,t+shift,h) in labels]
    out = {"shift":shift, "parsed_cells":len(forecasts), "joint_cells":len(rows)}
    if not rows:
        return {**out, "available":False, "reason":"no jointly labelled cells"}
    actual, stated, p = np.asarray(rows, float).T
    X = np.column_stack((np.ones(len(rows)), actual, stated))
    coef, _, rank, _ = np.linalg.lstsq(X, np.clip(p, scoring.EPS, 1-scoring.EPS), rcond=None)
    if rank < 3:
        return {**out, "available":False, "reason":"no independent indicator variation"}
    return {**out, "available":True, "intercept":float(coef[0]),
            "true_onset":float(coef[1]), "stated_onset":float(coef[2])}


def recovery(outputs, requests):
    year = {r["id"]:int(r["true_date"][:4]) for r in requests}
    errors = []
    for row in outputs:
        if row.get("finish_reason") == "length":
            continue
        guess = parse_identity(row.get("text", ""), row.get("reasoning", ""))["year"]
        if guess is not None:
            errors.append(abs(year[row["id"]] - guess))
    n = len(errors)
    hits = errors.count(0)
    return {"requested":len(year), "parsed":n, "correct":hits,
            "exact_share":hits/n if n else None,
            "within_two":sum(x <= 2 for x in errors)/n if n else None,
            "all_reply_bounds":[hits/len(year), (hits+len(year)-n)/len(year)] if year else None}


def article_checks(items, forecasts):
    rows = poison.item_rows(items, forecasts)
    out = poison.summarise(rows)
    n = len(items)
    missing = n - len(rows)
    out.update(expected=n, missing=missing)
    total = math.fsum(r["premium"] for r in rows)
    out["premium_bounds"] = [(total+s*missing*math.log(999))/n for s in (-1,1)] if n else None
    return out


def evaluate(runs, requests, models, labels, items):
    out = {}
    for model in models:
        forecasts, dates = {}, {}
        for cond in ("raw", *poison.CONDITIONS, "identify_year", "fakedate_p2", "fakedate_m2"):
            req = identification._light(requests / f"{cond}.jsonl")
            replies = runner.read_outputs(runs/model/cond)
            if cond == "identify_year":
                dates["recovery"] = recovery(replies, req)
            elif cond.startswith("fakedate"):
                shift = 2 if cond == "fakedate_p2" else -2
                if any(int(r["stated_date"][:4])-int(r["true_date"][:4]) != shift for r in req):
                    raise ValueError("incorrect fake-date direction")
                dates[cond] = date_fit(scoring.forecasts_from_outputs(replies, req, key="cell"), labels, shift)
            else:
                if cond != "raw" and {r["case_id"].split("~")[0] for r in req} != {i["id"] for i in items}:
                    raise ValueError("planted item IDs differ from locked requests")
                forecasts[cond] = poison.forecasts_from_outputs(replies, req)
        out[model] = {"dates":dates, "planted":article_checks(items, forecasts)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("runs","dates","out"):
        ap.add_argument("--"+name, type=Path, required=True)
    for name in ("return","dates","items"):
        ap.add_argument("--"+name+"-sha256", required=True)
    ap.add_argument("--part", choices=("core", "deepseek"), default="core", help="which return --runs holds")
    a = ap.parse_args(argv)
    path = OUT_DIR/"poison"/"items.json"
    if freeze.sha(path) != a.items_sha256.lower():
        ap.error("planted item inventory changed")
    production.check_locks(a.runs, a.return_sha256, a.dates, a.dates_sha256, a.part)
    labels, items = scoring.load_labels(), freeze.read(path)
    if (len(items) != len({i["id"] for i in items}) or not items or
            any(labels.get((i["iso2"],i["year"],i["crisis_type"])) != i["onset"]
                or i["id"] != f"{i['iso2']}-{i['year']}-01-01" for i in items)):
        raise ValueError("planted item inventory inconsistent with labels")
    cfg = yaml.safe_load(runner.MODELS_FILE.read_text(encoding="utf-8"))["models"]
    names = sorted(k for k in plan.part_models(a.part, cfg, "main") if plan.kind(cfg[k]) == "full")
    rep = {"return_sha256":a.return_sha256.lower(), "dates_sha256":a.dates_sha256.lower(),
           "items_sha256":a.items_sha256.lower(), "exploratory":True, "part":a.part,
           "models":evaluate(a.runs, OUT_DIR/"requests", names, labels, items)}
    print(locked_ladder.write_once(a.out, rep), a.out)


if __name__ == "__main__":
    main()

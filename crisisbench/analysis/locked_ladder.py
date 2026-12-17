"""Two-stage, offline ladder sensitivity after the production return is locked.

Stage one reads only recall replies for analysis. Stage two checks a separately
supplied digest for that decision file before accessing forecast scores. Both
stages require the exact verified return inventory. No publishing or network.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml

from crisisbench import OUT_DIR
from crisisbench.analysis import identification, ladder, recall, scoring
from crisisbench.run import freeze, runner


def write_once(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    data = json.dumps(obj, sort_keys=True, indent=2, allow_nan=False)+"\n"
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(data)
    return freeze.sha(path)


def check_return(runs, digest):
    inventory = freeze.inventory(runs=runs)
    data = (json.dumps(inventory, sort_keys=True, indent=2)+"\n").encode()
    if not inventory["returned"] or hashlib.sha256(data).hexdigest() != digest.lower():
        raise ValueError("does not match the recorded return digest")
    return inventory


def read_checked(folder, requests, plain=False):
    expected = {r["id"] for r in requests if not plain or r["arm"] == "plain"}
    rows = runner.read_outputs(folder)
    if not expected or len(rows) != len(expected) or {r["id"] for r in rows} != expected:
        raise ValueError(f"{folder}: missing, duplicated or unexpected reply IDs")
    return rows


# Supported years required on each side of a break. The registered rule is two: with outcomes
# ending in 2025, three would leave a break after 2022 undatable, and every 2024 ladder release is
# expected to break near 2023 (docs/research/ec27/ladder.tex). Three is kept as a sensitivity.
# "step" and "strict" use the registered rule; "step3" and "strict3" the sensitivity.
RULES = {"step": ("strict", 2), "step3": ("strict3", 3)}


def date_probes(probes, digest):
    result = {"return_sha256":digest.lower(), "releases":{}}
    for model, rows in sorted(probes.items()):
        annual = recall.by_year(rows)
        entry = {"n":len(rows), "annual":{str(t):s for t,s in annual.items()}}
        for step, (strict, segment) in RULES.items():
            f = recall.cutoff(rows, boot=0, field="excess_gap", min_segment=segment)
            f.update(recall.country_breaks(rows, min_segment=segment))
            entry[step] = f
            entry[strict] = (f["cutoff"] if f["cutoff"] is not None
                             and f["scan_p_gaussian"] <= .05/len(probes) else None)
        result["releases"][model] = entry
    return result


def compare_locked(probes, labels, expected, read_scores, draws):
    output = {}
    scores = None
    analyses = [(name, step, strict_name, segment, name == strict_name)
                for step, (strict_name, segment) in RULES.items() for name in (step, strict_name)]
    for name, step, strict_name, segment, strict in analyses:
        wanted = {k:(r[strict_name] if strict else r[step]["cutoff"]) for k,r in expected["releases"].items()}
        if set(wanted) != set(probes):
            raise ValueError("release set changed")
        if None in wanted.values() or len(set(wanted.values())) < 2:
            output[name] = {"available":False, "reason":"all declared breaks must exist and vary"}
            continue
        if scores is None:
            scores = read_scores()
        diag = ladder.resample_breaks(scores,probes,labels,draws=draws,strict=strict,min_segment=segment)
        if "cutoffs" in diag and diag["cutoffs"] != [wanted[k] for k in diag["models"]]:
            raise ValueError("re-estimated breaks disagree with locked dates")
        output[name] = diag
    return output


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=("dates","sensitivity"))
    ap.add_argument("--runs",type=Path,required=True)
    ap.add_argument("--return-sha256",required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--dates",type=Path)
    ap.add_argument("--dates-sha256")
    ap.add_argument("--draws",type=int,default=1999)
    a = ap.parse_args(argv)
    if a.stage == "sensitivity":
        if a.dates is None or not a.dates_sha256 or freeze.sha(a.dates) != a.dates_sha256.lower():
            ap.error("sensitivity requires the locked date file and its original SHA-256")
    check_return(a.runs,a.return_sha256)
    cfg = yaml.safe_load(runner.MODELS_FILE.read_text(encoding="utf-8"))["models"]
    names = sorted(k for k,m in cfg.items() if m["role"] == "ladder")
    if len(names) != 5:
        raise ValueError("review the declared five-rung plan")
    labels = scoring.load_labels()
    blind = recall.blind_baseline(labels)
    pred = recall.blind_predictor(labels,recall.coverage_from_gdelt())
    probes = {}
    req = identification._light(OUT_DIR/"requests"/"recall_retro.jsonl")
    for model in names:
        responses = read_checked(a.runs/model/"recall_retro",req)
        probes[model] = recall.scored(recall.retro_rows(responses,req),labels,blind,pred)
    dates = date_probes(probes,a.return_sha256)
    # Main models are dated in the same locked stage, before any forecast is read, for the production
    # analysis (crisisbench.analysis.production); the ladder comparison below uses only the rungs.
    mains = sorted(k for k,m in cfg.items() if m["role"] == "main")
    main_probes = {model: recall.scored(recall.retro_rows(read_checked(a.runs/model/"recall_retro",req),req),
                                        labels,blind,pred) for model in mains}
    dates["main"] = date_probes(main_probes,a.return_sha256)["releases"]
    # These are descriptive checks and never supply a missing date.
    for cond in ("recall_likelihood", "recall_vintage"):
        reqs = identification._light(OUT_DIR/"requests"/f"{cond}.jsonl")
        if cond == "recall_vintage":
            key = freeze.read(OUT_DIR/"requests"/"recall_vintage.key.json")
            dates["vintage_key_sha256"] = freeze.sha(OUT_DIR/"requests"/"recall_vintage.key.json")
        for model in names + mains:
            if cond == "recall_likelihood" and not runner.answers_directly(runner.load_config(model)):
                continue
            replies = read_checked(a.runs/model/cond, reqs)
            entry = dates["releases" if model in names else "main"][model]
            if cond == "recall_vintage":
                rows = recall.vintage_rows(replies,reqs,key)
                stats = recall.vintage_by_year(rows)
            else:
                rows = recall.scored(recall.likelihood_rows(replies,reqs),labels,blind,pred)
                stats = recall.by_year(rows)
            entry[cond] = {"n":len(rows), "annual":{str(t):s for t,s in stats.items()}}
    if a.stage == "dates":
        print(write_once(a.out,dates),a.out)
        return
    if dates != freeze.read(a.dates):
        raise ValueError("date calculations changed since lock")

    def read_scores():
        raw = identification._light(OUT_DIR/"requests"/"raw.jsonl")
        scores = {}
        for model in names:
            replies = read_checked(a.runs/model/"raw",raw,plain=True)
            probs = scoring.forecasts_from_outputs(replies,raw,key="cell")
            keys = sorted(set(probs)&set(labels))
            ls = -scoring.loss([probs[k] for k in keys],[labels[k] for k in keys])
            scores[model] = dict(zip(keys,ls.tolist(),strict=True))
        return scores

    result = compare_locked(probes,labels,dates,read_scores,a.draws)
    print(write_once(a.out,{"dates_sha256":a.dates_sha256, "analyses":result}),a.out)


if __name__ == "__main__":
    main()

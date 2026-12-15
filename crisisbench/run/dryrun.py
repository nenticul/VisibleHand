"""The dry run (backlog item 16): every condition on six countries with small models.

Six countries, one per region, each with several crisis onsets, planted-article items and
vintage cases: Argentina, Ukraine, Ghana, Sri Lanka, Egypt, Greece. `subset` writes every
request file cut to their requests (about 7.5% of each) into data/crisisbench/dryrun/requests,
with a manifest of hashes. The dry-run models (role dryrun in models.yaml) then run their
plans on it (crisisbench.run.plan), and `check` reads the outputs back.

The gate, per model and condition: every request answered, under 1% unparseable or
truncated replies (with each condition's own parser), and the token counts and speed that
replace the compute estimate's assumptions. The report also gives leakage statuses and
probe rates, for reading, not gating.

Run:
  python -m crisisbench.run.dryrun subset
  python -m crisisbench.run.plan --models qwen3-1.7b-think qwen3-1.7b-nothink --requests data/crisisbench/dryrun/requests --out data/crisisbench/dryrun/runs
  python -m crisisbench.run.dryrun check
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import numpy as np

from crisisbench import OUT_DIR

COUNTRIES = ("AR", "UA", "GH", "LK", "EG", "GR")
FOLDER = OUT_DIR / "dryrun"
REQUESTS = OUT_DIR / "requests"
MAX_FAILURE = 0.01
FORECAST_LIKE = ("raw", "neutered", "tables_named", "neutered_speeches", "raw_nowiki", "fakedate_p2", "fakedate_m2",
                 "transplant", "poison_placebo", "poison_alarm1", "poison_alarm3", "poison_leak")


def request_country(r: dict) -> str | None:
    return (r.get("evidence_iso2") or (r.get("probe") or {}).get("iso2")
            or (r.get("probe") or {}).get("true_iso2") or r.get("case_id", "")[:2] or None)


def subset(requests_dir: Path = REQUESTS, folder: Path = FOLDER, countries=COUNTRIES) -> dict:
    out = folder / "requests"
    out.mkdir(parents=True, exist_ok=True)
    keep = set(countries)
    manifest = {"countries": list(countries), "files": {}}
    for path in sorted(Path(requests_dir).glob("*.jsonl")):
        lines = [line for line in path.read_text(encoding="utf-8").splitlines()
                 if line.strip() and request_country(json.loads(line)) in keep]
        body = "\n".join(lines) + "\n"
        (out / path.name).write_text(body, encoding="utf-8", newline="\n")
        manifest["files"][path.stem] = {"requests": len(lines),
                                        "sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
                                        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    for key in Path(requests_dir).glob("*.key.json"):          # scoring keys (the vintage probe's)
        (out / key.name).write_bytes(key.read_bytes())
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8",
                                          newline="\n")
    return manifest


# ── checks ────────────────────────────────────────────────────────────────────

def status_of(condition: str, out: dict, req: dict) -> str:
    """ok, a leakage status, or a failure (unparseable, truncated), with the condition's parser."""
    text, reasoning = out.get("text", ""), out.get("reasoning", "")
    if condition in FORECAST_LIKE:
        from crisisbench.prompts.parse import parse
        return parse(text, date.fromisoformat(req["stated_date"]), reasoning, out.get("finish_reason")).status
    if condition.startswith("identify_"):
        from crisisbench.prompts.identify import parse_identity
        return parse_identity(text, reasoning)["status"]
    from crisisbench.prompts import recall as pr
    got = {"self_identify": lambda: pr.parse_self_id(text, reasoning),
           "recall_retro": lambda: pr.parse_retro(text, reasoning),
           "recall_vintage": lambda: pr.parse_value(text, reasoning),
           "recall_likelihood": lambda: pr.parse_likelihood(out.get("logprobs"))}[condition]()
    if got is not None:
        return "ok"
    return "truncated" if out.get("finish_reason") == "length" else "unparseable"


def check_run(run_dir: Path, requests_dir: Path) -> dict:
    from crisisbench.run.runner import base_id, load_requests, read_outputs
    cond = run_dir.name
    reqs = {r["id"]: r for r in load_requests(Path(requests_dir) / f"{cond}.jsonl")[0]}
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    outs = read_outputs(run_dir)
    statuses = Counter(status_of(cond, o, reqs[base_id(o["id"])]) for o in outs)
    n = len(outs)
    fail = statuses["unparseable"] + statuses["truncated"]
    gen = np.array([o.get("gen_tokens", 0) for o in outs]) if outs else np.zeros(1)
    prompt = np.array([o.get("prompt_tokens", 0) for o in outs]) if outs else np.zeros(1)
    return {"replies": n, "expected": manifest["identity"]["n_requests"], "complete": manifest["complete"],
            "statuses": dict(statuses), "failure_share": fail / n if n else None,
            "hit_length_limit": sum(o.get("finish_reason") == "length" for o in outs) / n if n else None,
            "prompt_tokens_mean": float(prompt.mean()), "gen_tokens_mean": float(gen.mean()),
            "gen_tokens_p95": float(np.percentile(gen, 95)),
            "gen_tokens_per_second": manifest.get("gen_tokens_per_second"),
            "passes": bool(manifest["complete"] and n and fail / n < MAX_FAILURE)}


def check(runs_root: Path = FOLDER / "runs", requests_dir: Path = FOLDER / "requests") -> dict:
    report = defaultdict(dict)
    for model_dir in sorted(p for p in Path(runs_root).iterdir() if p.is_dir()):
        for run_dir in sorted(p for p in model_dir.iterdir() if (p / "manifest.json").exists()):
            report[model_dir.name][run_dir.name] = check_run(run_dir, requests_dir)
    report = dict(report)
    summary = {"models": report,
               "failing": sorted(f"{m}/{c}" for m, cs in report.items() for c, s in cs.items() if not s["passes"]),
               "passes": all(s["passes"] for cs in report.values() for s in cs.values()) and bool(report)}
    (Path(runs_root) / "dryrun_report.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n",
                                                        encoding="utf-8", newline="\n")
    return summary


def table(summary: dict) -> str:
    lines = ["| Model | Condition | Replies | Failures | Hit length limit | Prompt tokens | Reply tokens (mean, p95) | Tokens/s | Pass |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for m, cs in summary["models"].items():
        for c, s in cs.items():
            lines.append(f"| {m} | {c} | {s['replies']}/{s['expected']} | {s['failure_share']:.1%} | "
                         f"{s['hit_length_limit']:.1%} | {s['prompt_tokens_mean']:,.0f} | "
                         f"{s['gen_tokens_mean']:,.0f}, {s['gen_tokens_p95']:,.0f} | "
                         f"{s['gen_tokens_per_second'] or 0:,.0f} | {'yes' if s['passes'] else 'NO'} |")
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("subset", "check"))
    ap.add_argument("--runs", type=Path, default=FOLDER / "runs")
    a = ap.parse_args()
    if a.step == "subset":
        m = subset()
        for k, v in m["files"].items():
            print(f"{k}: {v['requests']}")
    else:
        s = check(a.runs)
        print(table(s))
        print("PASS" if s["passes"] else f"FAIL: {', '.join(s['failing'])}")

"""Offline preflight and returned-shard verification. Never scores or publishes."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml

from crisisbench import OUT_DIR
from crisisbench.run import plan, runner


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_output(folder, cfg, step, digest, count, ids=None):
    m = read(folder / "manifest.json")
    i = m["identity"]
    sel = i.get("selection", {})
    valid = (m["complete"] and i["mode"] == "full" and i["model"] == cfg["name"]
             and i["config_sha256"] == runner.config_digest(cfg)
             and i["runner_version"] == runner.RUNNER_VERSION and count > 0 and i["shard_size"] > 0
             and i["requests_sha256"] == digest and i["n_requests"] == count
             and i["requests"] == step.condition + ".jsonl" and i["backend"] == m["backend"]
             and m["backend"]["backend"] == "vllm" and sel.get("samples", 1) == step.samples
             and sorted(sel.get("sample_arms") or []) == sorted(step.sample_arms or [])
             and sorted(sel.get("arms") or []) == sorted(step.arms or []))
    if not valid:
        raise ValueError(f"{folder}: incomplete or mismatched run")
    shards = {p.stem: sha(p) for p in (folder / "shards").glob("*.jsonl")}
    expected = (count + i["shard_size"] - 1) // i["shard_size"]
    if (shards != m["shards"] or set(shards) != {f"{j:05d}" for j in range(expected)}
            or m["sha256_shards"] != runner.sha256_bytes(runner.canonical(shards).encode())):
        raise ValueError(f"{folder}: missing or changed shards")
    for k, digest in shards.items():
        mark = read(folder / "shards" / (k + ".done.json"))
        start = int(k)*i["shard_size"]
        if mark["sha256"] != digest or (ids is not None and mark["ids"] != ids[start:start+i["shard_size"]]):
            raise ValueError(f"{folder}: changed completion record")
        if ids is not None:
            with (folder / "shards" / (k + ".jsonl")).open(encoding="utf-8") as file:
                seen = []
                for row in map(json.loads, file):
                    if row["model"] != cfg["name"] or row["condition"] != step.condition:
                        raise ValueError(f"{folder}: unexpected reply source")
                    seen.append(row["id"])
            if seen != mark["ids"]:
                raise ValueError(f"{folder}: unexpected reply identity or order")
    return sha(folder / "manifest.json")


def inventory(root=OUT_DIR, runs=None, part="core"):
    """Hashes of every input and, given runs, of one part's returned outputs (plan.PARTS)."""
    req = root / "requests"
    doc = root / "dossiers" / "manifest.json"
    dm = read(doc)
    if dm["count"] != 2080 or sha(doc.with_name("dossiers.jsonl")) != dm["sha256_jsonl"]:
        raise ValueError("dossier inventory mismatch")
    result = {"dossier_manifest": sha(doc), "labels": sha(root/"labels.csv"),
              "models": sha(runner.MODELS_FILE), "dossier_jsonl": dm["sha256_jsonl"],
              "requests": {}, "returned": {}}
    models = yaml.safe_load(runner.MODELS_FILE.read_text(encoding="utf-8"))["models"]
    cache = {}
    wanted = set(plan.part_models(part, models))
    if runs is not None:
        result["part"] = part
    for model, config in models.items():
        if config["role"] == "dryrun":
            continue
        cfg = runner.load_config(model)
        if cfg.get("trust_remote_code"):
            raise ValueError("model requires remote code")
        for step in plan.steps_for(cfg):
            cond = step.condition
            if cond not in cache:
                meta = read(req / f"{cond}.manifest.json")
                path = req / f"{cond}.jsonl"
                digest = sha(path)
                with path.open(encoding="utf-8") as f:
                    rows = [{k: r[k] for k in ("id","arm")} for r in map(json.loads,f)]
                if (meta["sha256"] != digest or meta["requests"] != len(rows)
                        or len({r["id"] for r in rows}) != len(rows) or not rows):
                    raise ValueError(f"{cond}: invalid request file")
                result["requests"][cond] = digest
                cache[cond] = rows
            if runs is not None and model in wanted:
                ids = [r["id"] for r in runner.select(cache[cond], **step.kwargs())]
                folder = runs/model/cond
                result["returned"][f"{model}/{cond}"] = verify_output(
                    folder, cfg, step, result["requests"][cond], len(ids), ids)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path)
    p.add_argument("--part",choices=plan.PARTS,default="core",help="which return --runs holds")
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    data = inventory(runs=args.runs, part=args.part)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(data,sort_keys=True,indent=2)+"\n",encoding="utf-8",newline="\n")
    print(sha(args.out),args.out)

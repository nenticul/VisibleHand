"""Sharded, resumable batch runner (backlog item 14).

A run is one model on one request file. Requests are split into fixed shards in id
order. Each finished shard is written to a temporary file and renamed, then a `.done`
file records its SHA-256. On restart, a shard whose `.done` matches its file is skipped,
so a killed run resumes without redoing finished shards; a shard without a valid `.done`
(killed mid-write, or edited) is run again.

A run directory belongs to one identity: model config, request file hash, shard size
and mode. Resuming with a different identity is refused, so a run never mixes prompts,
models or settings. `manifest.json` lists every shard's hash, token counts and speed.

Smoke mode runs a spread of N requests with short replies into its own directory, to
check the model loads, the chat template works and replies parse.

Options for repeated sampling and arms: `samples` runs each request of the chosen arms k
times, as copies with ids ending "#s0", "#s1", ... (the per-request seed comes from the id,
so the copies differ; vLLM's prefix cache shares the prompt). `arms` keeps only those arms.
Both are part of the run's identity. A model's whole plan of conditions runs with one load
of its weights through crisisbench.run.plan.

Run:
  python -m crisisbench.run.runner --model qwen3.8-27b --requests data/crisisbench/requests/raw.jsonl
  python -m crisisbench.run.runner --model qwen3.8-27b --requests ... --smoke 20
  python -m crisisbench.run.runner --model fake --backend fake --requests ...      (no GPU)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

from crisisbench import OUT_DIR

RUNNER_VERSION = "1"
RUNS = OUT_DIR / "runs"
MODELS_FILE = Path(__file__).with_name("models.yaml")
DEFAULT_SHARD = 1024  # see docs/research/runner.md, Shard size
SMOKE_MAX_TOKENS = 1024


class RunMismatch(RuntimeError):
    """The run directory was started with a different model, request file or settings."""


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def config_digest(config: dict) -> str:
    # Linux serving paths differ from the analyst's Windows paths. The
    # adapter bytes and training provenance, not a local path, bind the run.
    if "lora" in config:
        config = {**config, "lora": {k:v for k,v in config["lora"].items() if k != "path"}}
    return sha256_bytes(canonical(config).encode())


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def load_config(name: str, models_file: Path = MODELS_FILE, allow_unpinned: bool = False) -> dict:
    if name == "fake":
        return {"name": "fake", "hf_repo": "fake", "revision": "0" * 40, "max_model_len": 32768,
                "sampling": {"temperature": 0.0, "max_tokens": 64, "seed": 0}}
    models = yaml.safe_load(models_file.read_text(encoding="utf-8"))["models"]
    if name not in models:
        raise KeyError(f"{name} is not in {models_file}")
    cfg = {"name": name, **models[name]}
    if not allow_unpinned and not re.fullmatch(r"[0-9a-f]{40}", str(cfg.get("revision", ""))):
        raise ValueError(f"{name}: revision must be a 40-character commit hash, got {cfg.get('revision')!r}")
    return cfg


def answers_directly(config: dict) -> bool:
    """Whether the first generated token is the answer (the likelihood probe reads its
    log-probabilities): non-thinking variants, unless the config says otherwise (gpt-oss
    reasons at every effort level)."""
    return bool(config.get("direct_answer", not config.get("thinking", False)))


def load_requests(path: Path) -> tuple[list[dict], str]:
    # Split on LF only. Unicode line separators inside legal JSON strings
    # are data. Avoid three large copies of the 500 MB self-ID input.
    digest = hashlib.sha256()
    reqs = []
    with Path(path).open("rb") as f:
        for line in f:
            digest.update(line)
            if line.strip():
                reqs.append(json.loads(line))
    ids = [r["id"] for r in reqs]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate request ids")
    return sorted(reqs, key=lambda r: r["id"]), digest.hexdigest()


SAMPLE_SUFFIX = re.compile(r"#s\d+$")


def base_id(request_id: str) -> str:
    """The request id without the sample suffix, for joining outputs to request files."""
    return SAMPLE_SUFFIX.sub("", request_id)


def select(reqs: list[dict], samples: int = 1, sample_arms: tuple[str, ...] | None = None,
           arms: tuple[str, ...] | None = None) -> list[dict]:
    """Keep the given arms, then copy the requests of sample_arms (all, if None) `samples` times."""
    out = []
    for r in reqs:
        if arms and r.get("arm") not in arms:
            continue
        if samples > 1 and (sample_arms is None or r.get("arm") in sample_arms):
            out += [{**r, "id": f"{r['id']}#s{k}", "sample": k} for k in range(samples)]
        else:
            out.append(r)
    return sorted(out, key=lambda r: r["id"])


def smoke_subset(reqs: list[dict], n: int) -> list[dict]:
    """n requests: the longest prompt (so a too-small max_model_len fails in the smoke run,
    not hours into the real one), then the rest spread evenly through the file."""
    if n >= len(reqs):
        return list(reqs)
    longest = max(reqs, key=lambda r: sum(len(m["content"]) for m in r["messages"]))
    step = len(reqs) / n
    spread = [reqs[int(i * step)] for i in range(n)]
    picked = [longest] + [r for r in spread if r is not longest][:n - 1]
    return sorted(picked, key=lambda r: r["id"])


def run(requests_path: Path, config: dict, backend, out_root: Path = RUNS, shard_size: int = DEFAULT_SHARD,
        smoke: int | None = None, log=print, samples: int = 1, sample_arms: tuple[str, ...] | None = None,
        arms: tuple[str, ...] | None = None) -> dict:
    reqs, req_sha = load_requests(requests_path)
    reqs = select(reqs, samples, sample_arms, arms)
    if not reqs or shard_size <= 0 or samples <= 0 or (smoke is not None and smoke <= 0):
        raise ValueError("empty selection or invalid run size")
    if len({r["id"] for r in reqs}) != len(reqs):
        raise ValueError("duplicate sampled ids")
    if any(r.get("direct_answer") for r in reqs) and not answers_directly(config):
        raise ValueError(f"{Path(requests_path).name} needs the answer as the first token; "
                         f"{config['name']} reasons first. Use a non-thinking variant")
    mode = "full"
    if smoke:
        reqs = smoke_subset(reqs, smoke)
        config = {**config, "sampling": {**config["sampling"],
                                          "max_tokens": min(int(config["sampling"]["max_tokens"]), SMOKE_MAX_TOKENS)}}
        mode = f"smoke{smoke}"
    run_dir = Path(out_root) / config["name"] / (Path(requests_path).stem + ("" if mode == "full" else f"-{mode}"))
    shard_dir = run_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)

    identity = {"model": config["name"], "backend": backend.info(),
                "config_sha256": config_digest(config),
                "requests": Path(requests_path).name, "requests_sha256": req_sha, "shard_size": shard_size,
                "mode": mode, "n_requests": len(reqs), "runner_version": RUNNER_VERSION}
    if samples > 1 or arms:
        identity["selection"] = {"samples": samples, "sample_arms": sorted(sample_arms) if sample_arms else None,
                                 "arms": sorted(arms) if arms else None}
    run_file = run_dir / "run.json"
    if run_file.exists():
        old = json.loads(run_file.read_text(encoding="utf-8"))
        if old["identity"] != identity:
            diff = sorted(k for k in identity if old["identity"].get(k) != identity[k])
            raise RunMismatch(f"{run_dir} was started with different {', '.join(diff)}; use a new output folder")
    else:
        _write_atomic(run_file, json.dumps({"identity": identity, "config": config,
                                            "started": datetime.now(timezone.utc).isoformat()},
                                           indent=1, sort_keys=True) + "\n")

    n_shards = math.ceil(len(reqs) / shard_size)
    done = skipped = 0
    for i in range(n_shards):
        batch = reqs[i * shard_size:(i + 1) * shard_size]
        path, mark = shard_dir / f"{i:05d}.jsonl", shard_dir / f"{i:05d}.done.json"
        if shard_ok(path, mark, [r["id"] for r in batch]):
            skipped += 1
            continue
        t0 = time.time()
        outs = backend.generate(batch, config)
        secs = time.time() - t0
        by_id = {o["id"]: o for o in outs}
        if len(outs) != len(batch) or set(by_id) != {r["id"] for r in batch}:
            raise RuntimeError(f"shard {i}: backend returned {len(by_id)} outputs for {len(batch)} requests")
        lines = []
        for r in batch:
            o = by_id[r["id"]]
            lines.append(canonical({**o, "model": config["name"], "case_id": r["case_id"],
                                    "condition": r["condition"], "arm": r["arm"],
                                    "stated_date": r["stated_date"], "request_sha256": r["sha256"]}))
        body = "\n".join(lines) + "\n"
        _write_atomic(path, body)
        _write_atomic(mark, canonical({"sha256": sha256_bytes(body.encode("utf-8")), "ids": [r["id"] for r in batch],
                                       "seconds": round(secs, 3),
                                       "prompt_tokens": sum(o.get("prompt_tokens", 0) for o in outs),
                                       "gen_tokens": sum(o.get("gen_tokens", 0) for o in outs)}) + "\n")
        done += 1
        log(f"{config['name']} {mode}: shard {i + 1}/{n_shards} in {secs:.1f}s")
    manifest = write_manifest(run_dir, identity, n_shards, backend)
    log(f"{config['name']} {mode}: {done} shards run, {skipped} already done; complete={manifest['complete']}")
    return manifest


def shard_ok(path: Path, mark: Path, ids: list[str]) -> bool:
    if not (path.exists() and mark.exists()):
        return False
    try:
        m = json.loads(mark.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    return m.get("ids") == ids and m.get("sha256") == sha256_bytes(path.read_bytes())


def write_manifest(run_dir: Path, identity: dict, n_shards: int, backend) -> dict:
    shards, pt, gt, secs = {}, 0, 0, 0.0
    for i in range(n_shards):
        mark = run_dir / "shards" / f"{i:05d}.done.json"
        if mark.exists():
            m = json.loads(mark.read_text(encoding="utf-8"))
            shards[f"{i:05d}"] = m["sha256"]
            pt, gt, secs = pt + m["prompt_tokens"], gt + m["gen_tokens"], secs + m["seconds"]
    manifest = {"identity": identity, "backend": backend.info(), "n_shards": n_shards,
                "shards_done": len(shards), "complete": len(shards) == n_shards, "shards": shards,
                "sha256_shards": sha256_bytes(canonical(shards).encode()),
                "prompt_tokens": pt, "gen_tokens": gt, "generation_seconds": round(secs, 1),
                "gen_tokens_per_second": round(gt / secs, 1) if secs else None,
                "updated": datetime.now(timezone.utc).isoformat()}
    _write_atomic(run_dir / "manifest.json", json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return manifest


def read_outputs(run_dir: Path) -> list[dict]:
    """Every output of a run, in id order (finished shards only)."""
    out = []
    for p in sorted((Path(run_dir) / "shards").glob("*.jsonl")):
        mark = p.with_name(p.stem + ".done.json")
        if not mark.exists():
            continue
        if json.loads(mark.read_text(encoding="utf-8")).get("sha256") != sha256_bytes(p.read_bytes()):
            raise RuntimeError(f"{p} does not match its .done hash; rerun the runner to redo it")
        with p.open(encoding="utf-8") as f:
            out.extend(json.loads(line) for line in f if line.strip())
    return sorted(out, key=lambda o: o["id"])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--requests", type=Path, required=True)
    ap.add_argument("--models-file", type=Path, default=MODELS_FILE)
    ap.add_argument("--out", type=Path, default=RUNS)
    ap.add_argument("--shard-size", type=int, default=DEFAULT_SHARD)
    ap.add_argument("--smoke", type=int, default=None, help="run only N requests, short replies")
    ap.add_argument("--backend", choices=("vllm", "fake"), default="vllm")
    ap.add_argument("--allow-unpinned", action="store_true", help="smoke tests only: allow a branch name")
    ap.add_argument("--samples", type=int, default=1, help="run each request of --sample-arms this many times")
    ap.add_argument("--sample-arms", nargs="*", default=None, help="arms to repeat (default: all)")
    ap.add_argument("--arms", nargs="*", default=None, help="keep only these arms")
    a = ap.parse_args(argv)
    if a.allow_unpinned and not a.smoke:
        ap.error("--allow-unpinned is for smoke runs only")
    cfg = load_config(a.model, a.models_file, a.allow_unpinned)
    if a.backend == "fake":
        from crisisbench.run.backends import FakeBackend
        backend = FakeBackend()
    else:
        from crisisbench.run.backends import VLLMBackend
        backend = VLLMBackend(cfg)
    run(a.requests, cfg, backend, a.out, a.shard_size, a.smoke, samples=a.samples,
        sample_arms=tuple(a.sample_arms) if a.sample_arms else None, arms=tuple(a.arms) if a.arms else None)


if __name__ == "__main__":
    main()

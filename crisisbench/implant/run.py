"""Run the masking conditions on every implant adapter of one family, through the ordinary runner.

Each adapter becomes a derived model config named "<family>+implant-<channel>-<dose>" that carries the
adapter's path and SHA-256, so its runs get their own folders and the hash enters the run identity.
Every adapter file is checked against its manifest before serving. One vLLM engine serves all of a
family's adapters. The conditions run on the plain arm, one sample, like the main run's neutered set.

    python -I -m crisisbench.implant.run --family qwen3.8-27b-nothink
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from crisisbench import OUT_DIR
from crisisbench.implant.design import load_config
from crisisbench.implant.train import sha256_file
from crisisbench.run.runner import RUNS, load_config as model_config, run

ADAPTERS = OUT_DIR / "implant" / "adapters"


def adapter_name(family: str, channel: str, dose: int) -> str:
    return f"{family}+implant-{channel}-{dose}"


def verified(folder: Path) -> dict:
    """The adapter's manifest, after checking every listed file's hash and the manifest's own digest."""
    manifest = manifest_only(folder)
    for name, digest in manifest["files"].items():
        if sha256_file(folder / name) != digest:
            raise ValueError(f"{folder / name} does not match its manifest")
    return manifest


def manifest_only(folder: Path) -> dict:
    """The adapter manifest with its own digest checked; for the analyst, who receives manifests, not weights."""
    import hashlib
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if set(manifest["files"]) != {"adapter_config.json", "adapter_model.safetensors"}:
        raise ValueError(f"{folder} unexpected adapter file list")
    if hashlib.sha256(json.dumps(manifest["files"], sort_keys=True).encode()).hexdigest() != manifest["sha256"]:
        raise ValueError(f"{folder} manifest digest mismatch")
    return manifest


def derived_configs(family: str, cfg: dict, base: dict, adapters: Path = ADAPTERS, files: bool = True) -> list[dict]:
    out = []
    inventory = json.loads((adapters.parent / "manifest.json").read_text(encoding="utf-8"))
    if sha256_file(adapters.parent / "assignment.json") != inventory["assignment_sha256"]:
        raise ValueError("implant assignment changed")
    for channel in cfg["channels"]:
        for dose in cfg["doses"]:
            folder = adapters / family / f"{channel}-{dose}"
            m = verified(folder) if files else manifest_only(folder)
            if m["revision"] != base["revision"] or m["hf_repo"] != base["hf_repo"]:
                raise ValueError(f"{folder} was trained on a different base")
            corpus = inventory["corpora"][folder.name]
            if (m.get("family") != family or m.get("smoke") is not None or m.get("lora") != cfg["lora"]
                    or m.get("corpus") != folder.name + ".jsonl" or m.get("corpus_sha256") != corpus["sha256"]
                    or m.get("documents") != corpus["documents"] or m.get("steps", 0) <= 0):
                raise ValueError(f"{folder} invalid training provenance")
            out.append({**base, "name": adapter_name(family, channel, dose), "max_lora_rank": cfg["lora"]["rank"],
                        "implant": {"channel": channel, "dose": dose,
                                    "manifest": sha256_file(folder / "manifest.json"),
                                    "assignment": inventory["assignment_sha256"]},
                        "lora": {"path": folder.as_posix(), "sha256": m["sha256"]}})
    return out


def run_family(family: str, backend=None, requests: Path = OUT_DIR / "requests", out_root: Path = RUNS,
               adapters: Path = ADAPTERS, log=print) -> list[dict]:
    cfg = load_config()
    if family not in cfg["families"]:
        raise ValueError(f"{family} is not an implant family")
    base = {**model_config(family), "max_lora_rank": cfg["lora"]["rank"]}
    configs = derived_configs(family, cfg, base, adapters)
    if backend is None:  # pragma: no cover - GPU only
        from crisisbench.run.backends import VLLMBackend
        backend = VLLMBackend(base)
    manifests = []
    for c in configs:
        for cond in cfg["conditions"]:
            manifests.append(run(requests / f"{cond}.jsonl", c, backend, out_root, arms=("plain",), log=log))
    return manifests


def inventory(runs: Path, adapters: Path = ADAPTERS, requests: Path = OUT_DIR / "requests") -> dict:
    """The implant return, verified like the main return (crisisbench.run.freeze.verify_output): every
    adapter's run of every condition complete, on vLLM, with the derived config (and so the adapter hash),
    request file and request count expected. Its digest is the implant return hash."""
    from crisisbench.run import freeze
    from crisisbench.run.plan import Step
    from crisisbench.run.runner import MODELS_FILE, load_requests, select
    from crisisbench.implant.design import CONFIG
    cfg = load_config()
    out = {"implant_config": freeze.sha(CONFIG), "assignment": freeze.sha(adapters.parent / "assignment.json"),
           "corpora": freeze.sha(adapters.parent / "manifest.json"),
           "labels": freeze.sha(OUT_DIR / "labels.csv"), "models": freeze.sha(MODELS_FILE),
           "requests": {}, "returned": {}}
    for family in cfg["families"]:
        base = {**model_config(family), "max_lora_rank": cfg["lora"]["rank"]}
        for c in derived_configs(family, cfg, base, adapters, files=False):
            for cond in cfg["conditions"]:
                path = requests / f"{cond}.jsonl"
                rows, digest = load_requests(path)
                out["requests"][cond] = digest
                step = Step(cond, arms=("plain",))
                ids = [r["id"] for r in select(rows, **step.kwargs())]
                out["returned"][f"{c['name']}/{cond}"] = freeze.verify_output(
                    runs / c["name"] / cond, c, step, digest, len(ids), ids)
    return out


def check_return(runs: Path, digest: str, adapters: Path = ADAPTERS, requests: Path = OUT_DIR / "requests") -> dict:
    import hashlib
    inv = inventory(runs, adapters, requests)
    data = (json.dumps(inv, sort_keys=True, indent=2) + "\n").encode()
    if hashlib.sha256(data).hexdigest() != digest.lower():
        raise ValueError("does not match the recorded implant return digest")
    return inv


def smoke(family: str, folder: Path, n: int, backend=None, requests: Path = OUT_DIR / "requests",
          out_root: Path = RUNS, log=print) -> dict:
    """Serve one adapter on a few requests of one condition: the lab-node check before production."""
    rank = load_config()["lora"]["rank"]
    base = {**model_config(family), "max_lora_rank": rank}
    m = verified(folder)
    if m["revision"] != base["revision"]:
        raise ValueError(f"{folder} was trained on a different base")
    cfg = {**base, "name": f"{family}+implant-smoke", "lora": {"path": folder.as_posix(), "sha256": m["sha256"]}}
    if backend is None:  # pragma: no cover - GPU only
        from crisisbench.run.backends import VLLMBackend
        backend = VLLMBackend(base)
    return run(requests / "tables_named.jsonl", cfg, backend, out_root, smoke=n, arms=("plain",), log=log)


def main(argv=None) -> None:  # pragma: no cover - GPU only
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--family")
    ap.add_argument("--smoke-adapter", type=Path, help="serve this one adapter on a few requests and stop")
    ap.add_argument("--smoke", type=int, default=8)
    ap.add_argument("--inventory", type=Path, help="analyst: write the implant return inventory to this file")
    ap.add_argument("--runs", type=Path, default=RUNS)
    a = ap.parse_args(argv)
    if a.inventory:
        import hashlib
        data = (json.dumps(inventory(a.runs), sort_keys=True, indent=2) + "\n").encode()
        with a.inventory.open("xb") as file:
            file.write(data)
        print(hashlib.sha256(data).hexdigest(), a.inventory)
        return
    if not a.family:
        ap.error("--family is required")
    if a.smoke_adapter:
        result = smoke(a.family, a.smoke_adapter, a.smoke, out_root=a.runs)
        if not result["complete"]:
            ap.error("incomplete smoke run")
        print(json.dumps(True))
        return
    done = run_family(a.family, out_root=a.runs)
    print(f"{sum(m['complete'] for m in done)}/{len(done)} runs complete")


if __name__ == "__main__":
    main()

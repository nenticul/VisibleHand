"""The run plan: which conditions each model runs, run with one load of its weights.

Every model in models.yaml has a kind, from its role and whether it reasons:

    full    main models that think: every condition
    twin    their non-thinking variants: forecasts, neutered set, transplants, recall probes
    ladder  older releases of one family: one as-is sample, transplants, recall probes

(The dry-run pair takes the kinds of the variants it stands in for.) The as-is condition is
sampled 3 times on the plain arm for full and twin models; the base-rate arm once.

run_plan loads each model's weights once and runs its conditions in order; consecutive
models with the same engine settings (a thinking and non-thinking variant of one
repository) share one load. Each condition is an ordinary resumable run, so a killed plan
restarts where it stopped. The likelihood probe is skipped for variants that reason before
answering (runner.answers_directly).

Run:
  python -m crisisbench.run.plan --models qwen3-1.7b-think qwen3-1.7b-nothink --requests data/crisisbench/dryrun/requests
  python -m crisisbench.run.plan --all --requests data/crisisbench/requests            (the lab run)
  python -m crisisbench.run.plan --models ... --backend fake                            (no GPU)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from crisisbench.run.runner import MODELS_FILE, RUNS, answers_directly, load_config, run

AS_IS_SAMPLES = 3
NEUTERED_SET = ("neutered", "tables_named", "neutered_speeches", "raw_nowiki")
RECALL = ("recall_retro", "recall_likelihood", "recall_vintage")
POISON = ("poison_placebo", "poison_alarm1", "poison_alarm3", "poison_leak")
IDENTIFY = ("identify_year", "identify_neutered", "identify_neutered_speeches")


@dataclass(frozen=True)
class Step:
    condition: str
    samples: int = 1
    sample_arms: tuple[str, ...] | None = None
    arms: tuple[str, ...] | None = None

    def kwargs(self) -> dict:
        return {"samples": self.samples, "sample_arms": self.sample_arms, "arms": self.arms}


AS_IS = Step("raw", AS_IS_SAMPLES, ("plain",))
PLANS = {
    "full": (AS_IS, *map(Step, NEUTERED_SET), Step("fakedate_p2"), Step("fakedate_m2"), Step("transplant"),
             Step("self_identify"), *map(Step, IDENTIFY), *map(Step, RECALL), *map(Step, POISON)),
    "twin": (AS_IS, *map(Step, NEUTERED_SET), Step("transplant"), Step("self_identify"),
             Step("identify_neutered"), *map(Step, RECALL)),
    "ladder": (Step("raw", arms=("plain",)), Step("transplant"), Step("self_identify"), *map(Step, RECALL)),
}


# The study is returned, locked and reported in parts. The core fits a 2 x H100 node and is complete
# on its own: the primary test, its replication and every result for four model families. The other
# two parts need 4 or 8 GPUs and are optional, separately from each other. "ladder" adds the older
# rungs, without which there is no release ladder; "deepseek" adds one more model family. Each part has
# its own digests and output folder, so an optional part cannot change a core number.
OPTIONAL = {"ladder": ("qwen1.5-72b", "qwen2-72b", "qwen2.5-72b"),
            "deepseek": ("dsv4-flash-think", "dsv4-flash-chat")}
PARTS = ("core", *OPTIONAL)


def part_of(model: str) -> str:
    return next((p for p, keys in OPTIONAL.items() if model in keys), "core")


def part_models(part: str, models: dict, role: str | None = None) -> list[str]:
    """Keys of one part, in models.yaml order, without the dry-run pair."""
    if part not in PARTS:
        raise ValueError(f"unknown part {part}")
    if missing := sorted({k for keys in OPTIONAL.values() for k in keys} - set(models)):
        raise ValueError(f"optional models missing from models.yaml: {', '.join(missing)}")
    return [k for k, m in models.items()
            if m["role"] != "dryrun" and part_of(k) == part and role in (None, m["role"])]


def kind(config: dict) -> str:
    if config.get("role") == "ladder":
        return "ladder"
    return "full" if config.get("thinking") else "twin"


def steps_for(config: dict) -> list[Step]:
    """The model's plan, without the likelihood probe if it reasons before answering."""
    return [s for s in PLANS[kind(config)] if s.condition != "recall_likelihood" or answers_directly(config)]


ENGINE_KEYS = ("hf_repo", "revision", "tensor_parallel_size", "dtype", "download_dir", "trust_remote_code",
               "gpu_memory_utilization")


def engine_key(config: dict) -> tuple:
    """Settings fixed when the weights load; configs that agree on them share one load, at
    the largest max_model_len among them (a thinking variant needs a longer context)."""
    return tuple(config.get(k) for k in ENGINE_KEYS) + (config["sampling"].get("seed", 0),)


def run_plan(model_keys: list[str], requests_dir: Path, make_backend, out_root: Path = RUNS,
             models_file: Path = MODELS_FILE, only: list[str] | None = None, log=print,
             allow_unpinned: bool = False) -> dict:
    """Run each model's plan. make_backend(config) loads weights; it is called once per run
    of consecutive models with the same engine key. Missing request files are reported and
    skipped. Returns {model: {condition: manifest or reason}}."""
    results, backend, loaded = {}, None, None
    configs = [load_config(k, models_file, allow_unpinned) for k in model_keys]
    for i, (key, cfg) in enumerate(zip(model_keys, configs)):
        if engine_key(cfg) != loaded:
            group = [c for c in configs[i:]]
            j = next((n for n, c in enumerate(group) if engine_key(c) != engine_key(cfg)), len(group))
            longest = max(int(c["max_model_len"]) for c in group[:j])
            backend, loaded = make_backend({**cfg, "max_model_len": longest}), engine_key(cfg)
            log(f"loaded {cfg['hf_repo']} for {', '.join(model_keys[i:i + j])} (max_model_len {longest})")
        results[key] = {}
        for step in steps_for(cfg):
            if only and step.condition not in only:
                continue
            path = Path(requests_dir) / f"{step.condition}.jsonl"
            if not path.exists():
                results[key][step.condition] = "no request file"
                log(f"{key}: {step.condition} skipped, {path} missing")
                continue
            results[key][step.condition] = run(path, cfg, backend, out_root, log=log, **step.kwargs())
    return results


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--models", nargs="+")
    g.add_argument("--all", action="store_true", help="every main and ladder model, in models.yaml order")
    ap.add_argument("--requests", type=Path, required=True, help="folder of request files")
    ap.add_argument("--out", type=Path, default=RUNS)
    ap.add_argument("--only", nargs="+", help="run only these conditions")
    ap.add_argument("--models-file", type=Path, default=MODELS_FILE)
    ap.add_argument("--backend", choices=("vllm", "fake"), default="vllm")
    a = ap.parse_args(argv)
    if a.all:
        import yaml
        models = yaml.safe_load(a.models_file.read_text(encoding="utf-8"))["models"]
        keys = [k for k, v in models.items() if v.get("role") != "dryrun"]
    else:
        keys = a.models
    if a.only:
        known = {s.condition for steps in PLANS.values() for s in steps}
        if set(a.only) - known:
            ap.error("unknown condition in --only")
        supported = {s.condition for key in keys for s in steps_for(load_config(key, a.models_file))}
        if not supported.intersection(a.only):
            ap.error("none of the requested conditions apply to the selected models")
    if a.backend == "fake":
        from crisisbench.run.backends import FakeBackend
        make = lambda cfg: FakeBackend()
    else:
        from crisisbench.run.backends import VLLMBackend
        make = VLLMBackend
    res = run_plan(keys, a.requests, make, a.out, a.models_file, a.only)
    for k, conds in res.items():
        done = sum(isinstance(v, dict) and v.get("complete") for v in conds.values())
        print(f"{k}: {done}/{len(conds)} conditions complete")
        if done != len(conds):
            raise SystemExit(f"{k}: missing or incomplete conditions")


if __name__ == "__main__":
    main()

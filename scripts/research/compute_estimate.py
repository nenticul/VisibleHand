"""
GPU-time estimate for a one-off run of the benchmark on a university lab node.

No paid APIs: every model is open-weight and runs once, batched with vLLM, on
one 8-GPU node (H100 80 GB assumed). Throughput figures are order-of-magnitude
assumptions; replace them with numbers measured in the dry run.

The models are the ladder in crisisbench/run/models.yaml (backlog item 15).

Run:  python -m scripts.research.compute_estimate [--countries 80] [--think 3000]
Writes docs/research/compute_estimate.md.
"""

from __future__ import annotations

import argparse
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "research" / "compute_estimate.md"

YEARS = 26                 # 2000-2025
DOSSIER_TOKENS = 12_000    # prompt per country-year forecast
SAMPLES = 3                # as-is samples per country-year (vLLM n=3 shares the prompt)
BASE_RATE_SHARE = 23 / 26  # the base-rate arm starts in 2003
TRANSPLANTS = 4            # false identities per country-year (item 10b)
ANSWER_TOKENS = 700        # a reply without reasoning

# Neutered conditions (item 8), as fractions of a full dossier's prompt: the tables-only
# neutered dossier and its named twin (about 0.13 each), the version with masked speeches and
# its comparison without Wikipedia (about 0.5 each).
NEUTERED = (0.13 + 0.13 + 0.5 + 0.5, 4)
# Identification prompts (items 8-9): year on the year-masked dossier, country and year on
# both neutered versions.
IDENTIFY = (1 + 0.13 + 0.5, 3)

# Self-identification on the transplanted dossier (item 10): one prompt (the 10 samples share
# it through the prefix cache), 10 generations. Every model that runs the transplants needs it.
SELF_ID = (1, 10)
# Recall probes (item 10), per country-year, with 2 placebo years per 26: the six-type
# retrospective question (about 500 prompt tokens, one reply), the Yes/No likelihood probe
# (6 prompts of about 120 tokens, one token each, non-thinking variants only) and the vintage
# probe (596 prompts of about 100 tokens, about 0.3 per country-year).
RECALL_PREFILL = 28 / 26 * (500 + 6 * 120) + 0.3 * 100
RECALL_REPLIES = 28 / 26 + 0.3

# Conditions each kind of model runs: (prompts, generations) per country-year, in dossiers.
CONDITIONS = {
    # as-is (n samples share one prompt), base-rate arm, neutered set, 2 fake dates, transplants, identification
    "full": (1 + BASE_RATE_SHARE + NEUTERED[0] + 2 + TRANSPLANTS + IDENTIFY[0] + SELF_ID[0],
             SAMPLES + BASE_RATE_SHARE + NEUTERED[1] + 2 + TRANSPLANTS + IDENTIFY[1] + SELF_ID[1]),
    # the non-thinking twin: as-is, base-rate arm, neutered set, transplants
    "twin": (1 + BASE_RATE_SHARE + NEUTERED[0] + TRANSPLANTS + SELF_ID[0] + .13,
             SAMPLES + BASE_RATE_SHARE + NEUTERED[1] + TRANSPLANTS + SELF_ID[1] + 1),
    # ladder rungs: one as-is sample and the transplants
    "ladder": (1 + TRANSPLANTS + SELF_ID[0], 1 + TRANSPLANTS + SELF_ID[1]),
}

# name: (parameters in billions, weights in GB as served, decode tokens/s per node,
#        prefill tokens/s per node, conditions, thinks, role)
MODELS = {
    "DeepSeek-V4-Flash-0731, thinking": (284, 167, 6_000, 50_000, "full", True, "Largest model that fits one node"),
    "DeepSeek-V4-Flash-0731, chat": (284, 167, 6_000, 50_000, "twin", False, "Its non-thinking twin"),
    "gpt-oss-120b, high effort": (117, 65, 25_000, 150_000, "full", True, "Mid-size, widely used"),
    "gpt-oss-120b, low effort": (117, 65, 25_000, 150_000, "twin", False, "Its low-effort twin"),
    "Qwen3.8-27B, thinking": (28, 56, 20_000, 150_000, "full", True, "Focal main model"),
    "Qwen3.8-27B, no thinking": (28, 56, 20_000, 150_000, "twin", False, "Calibration family for the implant"),
    "Gemma 4 31B, thinking": (31, 62, 18_000, 140_000, "full", True, "Dense, different lab"),
    "Gemma 4 31B, no thinking": (31, 62, 18_000, 140_000, "twin", False, "Its twin"),
    "Olmo 3.1 32B Think": (32, 64, 18_000, 140_000, "full", True, "Training data public: exact membership checks"),
    "Olmo 3.1 32B Instruct": (32, 64, 18_000, 140_000, "twin", False, "Same base, no reasoning"),
    "Qwen ladder: 1.5, 2, 2.5 (72B)": (72, 145, 15_000, 120_000, "ladder", False, "3 rungs, January-September 2024"),
    "Qwen ladder: 3 (32B), 3.6 (27B)": (30, 60, 19_000, 145_000, "ladder", False, "2 rungs, April 2025 and April 2026"),
}
RUNGS = {"Qwen ladder: 1.5, 2, 2.5 (72B)": 3, "Qwen ladder: 3 (32B), 3.6 (27B)": 2}


def tokens(countries: int, conditions: str, out_tokens: int) -> tuple[float, float]:
    """Prefill and decode tokens (millions) for one model."""
    cy = countries * YEARS
    prompts, gens = CONDITIONS[conditions]
    prefill = cy * DOSSIER_TOKENS * prompts + cy * RECALL_PREFILL         # dossier prompts, recall probes
    decode = cy * out_tokens * (gens + RECALL_REPLIES)
    if conditions == "full":                                              # poisoning, forward snapshot
        prefill += 800 * DOSSIER_TOKENS + countries * 15_000
        decode += (800 + countries) * out_tokens
    return prefill / 1e6, decode / 1e6


def main() -> None:
    ap = argparse.ArgumentParser(description="GPU-time estimate for the one-off lab run")
    ap.add_argument("--countries", type=int, default=80)
    ap.add_argument("--think", type=int, default=3_000, help="output tokens per forecast, incl. reasoning")
    a = ap.parse_args()
    lines = [
        "# Compute estimate for the one-off lab run",
        "",
        f"Generated by `scripts/research/compute_estimate.py` for {a.countries} countries, 2000-2025, "
        f"{a.think:,} output tokens per forecast with reasoning and {ANSWER_TOKENS} without.",
        "Models: the ladder in `crisisbench/run/models.yaml` (`docs/research/models.md`). No API costs.",
        "Throughputs are planning assumptions for vLLM on one 8 x H100 node. Measure each architecture on site.",
        "The optional forward and agentic allowances are outside the retrospective CLI. Budget implants separately.",
        "",
        "Conditions per country-year. Thinking models: as-is (3 samples), base-rate arm, the neutered set (tables",
        "only and its named twin, masked speeches and its comparison without Wikipedia), 2 fake dates,",
        f"{TRANSPLANTS} identity transplants, identification prompts, recall probes and 10 self-identification",
        "samples on a transplanted dossier, plus poisoning and the",
        "forward snapshot. Their non-thinking twins: as-is, base-rate arm, the neutered set, the transplants,",
        "masked-table identification, self-identification and the recall probes. Ladder rungs: one as-is sample, the transplants,",
        "self-identification and the recall probes.",
        "",
        "| Model | Parameters | Weights | Role | Prompt tokens | Generated tokens | Node-hours |",
        "| --- | ---: | ---: | --- | ---: | ---: | ---: |",
    ]
    total = 0.0
    for name, (params, gb, dec_tps, pre_tps, cond, thinks, role) in MODELS.items():
        n = RUNGS.get(name, 1)
        pre, dec = tokens(a.countries, cond, a.think if thinks else ANSWER_TOKENS)
        hours = n * (pre * 1e6 / pre_tps + dec * 1e6 / dec_tps) / 3600
        total += hours
        lines.append(f"| {name} | {params}B | {gb} GB | {role} | {n * pre:.0f}M | {n * dec:.0f}M | {hours:.1f} |")
    # Agentic arm on one model: 300 country-years x 3 runs, multi-turn, about 60k prompt and 8k generated tokens.
    agent_hours = (900 * 60_000 / 150_000 + 900 * 8_000 / 25_000) / 3600
    total += agent_hours
    lines.append(f"| Agentic arm on gpt-oss-120b | | | 300 country-years x 3 runs with a search tool | | | "
                 f"{agent_hours:.1f} |")
    loads = len({k.split(",")[0] for k in MODELS}) + sum(RUNGS.values()) - len(RUNGS)
    lines += [
        f"| **Total** | | | | | | **{total:.0f}** |",
        "",
        f"Add about 1 node-hour per repository loaded ({loads}; a thinking and non-thinking pair with one set of "
        f"weights shares one load) and a 2x safety margin: plan for about {2 * (total + loads):.0f} node-hours.",
        "Thinking budgets are capped at 8,192 tokens; if models use most of it, their generation time rises",
        f"about {8_192 / a.think:.1f}-fold.",
        "",
        "Not on the lab node: memory-free models (ChronoGPT, DatedGPT, about 1.5B parameters) and the weekly",
        "live forecasts run on a 4 GB laptop GPU.",
        "",
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

# Lab models

Backlog item 15. The config is `crisisbench/run/models.yaml`; every entry is pinned to a Hugging Face commit
(15 December 2026), and the runner refuses an unpinned one. All weights are open and ungated, so the lab job needs
no Hugging Face token. Compute: `docs/research/compute_estimate.md`, about 16 node-hours before margins.

## The ladder

| Key | Repository | Released | Role | Thinking |
| --- | --- | --- | --- | --- |
| `dsv4-flash-think` / `-chat` | deepseek-ai/DeepSeek-V4-Flash-0731 (304B, FP8) | 31 Jul 2026 | Largest model that fits one 8 x H100 node | on / off |
| `gpt-oss-120b-high` / `-low` | openai/gpt-oss-120b (117B, MXFP4) | 4 Aug 2025 | Mid-size, widely used | high / low effort |
| `qwen3.8-27b-think` / `-nothink` | Qwen/Qwen3.8-27B | 5 Aug 2026 | Newest Qwen; the non-thinking variant is also the ladder's top rung | on / off |
| `gemma-4-31b-think` / `-nothink` | google/gemma-4-31B-it | 11 Mar 2026 | Dense, a different lab; card states a January 2025 cutoff | on / off |
| `olmo-3.1-32b-think` / `-instruct` | allenai/Olmo-3.1-32B-Think and -Instruct | 10 Dec 2025 | Training data public, so membership can be checked exactly; card states December 2024 | separate post-trainings of one base |
| `qwen1.5-72b` | Qwen/Qwen1.5-72B-Chat | 30 Jan 2024 | Ladder | off |
| `qwen2-72b` | Qwen/Qwen2-72B-Instruct | 28 May 2024 | Ladder | off |
| `qwen2.5-72b` | Qwen/Qwen2.5-72B-Instruct | 16 Sep 2024 | Ladder | off |
| `qwen3-32b-nothink` | Qwen/Qwen3-32B | 27 Apr 2025 | Ladder | off |
| `qwen3.6-27b-nothink` | Qwen/Qwen3.6-27B | 21 Apr 2026 | Ladder | off |

The dry-run model (item 16), Qwen3-1.7B with thinking on and off, stays in the file.

## Choices

- **Thinking paired within each main model** (KalshiBench 2512.16030; Li et al. 2601.13717). The pair shares weights
  and dossiers, so the difference is the reasoning alone. gpt-oss cannot turn reasoning off; its pair is low against
  high effort. Olmo's pair is two post-trainings of one base model, the closest it offers.
- **The vintage ladder is one family.** Six Qwen releases from January 2024 to August 2026, all with thinking off and
  the same sampling (temperature 0.7, top_p 0.8, top_k 20), so what changes between rungs is mainly the training
  cutoff. That is what the difference-in-differences in item 18(c) needs. Sizes fall from 72B to 27B as the family
  got stronger per parameter, so the analysis controls for size and benchmark ability.
- **Why not older models.** Llama 2 (2022 cutoff) and Llama 3 (8k) have too little context for a 10,500-token
  dossier, and Qwen (v1) needs remote code. Llama 3.1 70B (128k, December 2023 cutoff) would add a second family but
  is gated; it can be added if the lab has a token. The ladder's earliest effective cutoff is therefore about late
  2023, which leaves 2024 and 2025 as clean years for the early rungs.
- **Not the newest DeepSeek.** DeepSeek-V4.1-Flash (763B) does not fit one node.
- **Effort.** Thinking variants use a moderate setting: DeepSeek's default (low, no prompt prefix), Qwen3.8's medium
  (its default, xhigh, would multiply the cost). Budgets are capped at 8,192 reasoning tokens; a reply cut off there
  is coded as truncated, not repaired.
- **Sampling** follows each model card, except on the ladder, where it is held constant.
- **Context.** 16,384 tokens without thinking and 24,576 with; the longest prompt is about 11,100.

## What the runner does per model

| Model | Handling |
| --- | --- |
| DeepSeek-V4 | Ships no chat template, only a Python encoder. The runner renders its documented single-turn format itself (`prompt_format: deepseek_v4`: BOS, system, User, Assistant, then `<think>` or `</think>`), checked against the repository's test cases, and passes token ids so no second BOS is added. Needs a vLLM release that supports `DeepseekV4ForCausalLM` |
| Gemma 4 | Its thought channel is delimited by special tokens, so special tokens are kept (`skip_special_tokens: false`) and the parser reads `<\|channel>thought … <channel\|>` as reasoning |
| gpt-oss | Harmony format: special tokens kept; the parser reads the analysis channel as reasoning and the final channel as the answer (also the stripped form `analysis…assistantfinal…`) |
| Qwen, Olmo | `<think>` blocks in plain text, as before |

## After the dry run

- Record each model's **effective cutoff**, where its recall of crisis events breaks (item 10), in `effective_cutoff`;
  vendor dates (`vendor_cutoff`) are kept only for comparison (Cheng et al. 2403.12958).
- Smoke-test each model with `--smoke 20` before its full run (`docs/research/runner.md`): the smoke set includes the
  longest prompt, so it also checks the context length.
- Optional, not on the lab node: a ChronoGPT checkpoint pair for a recall contrast (2502.21206;
  `manelalab/chrono-gpt-v1-<date>`, one checkpoint per year-end). It is a small base model with its own inference
  script rather than vLLM support, so it would answer the recall probes only, not full dossiers.

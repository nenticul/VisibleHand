"""Generation backends. The runner sees only `generate(requests, config) -> outputs`.

VLLMBackend runs on the lab node. FakeBackend gives deterministic replies with no GPU,
for tests and for checking a request file end to end on a laptop.

Each output is a dict: id, text, finish_reason, prompt_tokens, gen_tokens, and, for
requests in the log-probability subsample, logprobs (the last LOGPROB_TAIL generated
tokens, each with its top alternatives, which covers the JSON answer at the end).
"""

from __future__ import annotations

import hashlib
import json

LOGPROB_TAIL = 256


def request_seed(base: int, request_id: str) -> int:
    """A per-request seed, so a reply does not depend on which shard or batch it ran in."""
    return (base + int(hashlib.sha256(request_id.encode("utf-8")).hexdigest()[:8], 16)) % (2 ** 31)


# Sampling settings passed to vLLM when a model's `sampling` block sets them.
OPTIONAL_SAMPLING = ("top_k", "min_p", "presence_penalty", "repetition_penalty")


def sampling_kwargs(request: dict, config: dict) -> dict:
    """vLLM SamplingParams arguments for one request, from the model config. A request may set
    its own "sampling" (the likelihood probe: one token, greedy) and "logprobs_n"."""
    s = {**config["sampling"], **(request.get("sampling") or {})}
    kw = {"temperature": float(s.get("temperature", 0.0)), "top_p": float(s.get("top_p", 1.0)),
          "max_tokens": int(s["max_tokens"]), "seed": request_seed(int(s.get("seed", 0)), request["id"]),
          # False for models whose reasoning delimiters are special tokens (Gemma 4, gpt-oss),
          # so the parser can still tell reasoning from answer
          "skip_special_tokens": bool(config.get("skip_special_tokens", True))}
    for k in OPTIONAL_SAMPLING:
        if k in s:
            kw[k] = int(s[k]) if k == "top_k" else float(s[k])
    if request.get("logprobs"):
        kw["logprobs"] = int(request.get("logprobs_n") or config.get("logprobs", 5))
    return kw


# DeepSeek-V4 ships no Jinja chat template, only a Python encoder (encoding/ in the model
# repository). This is its single-turn, no-tool case, checked against the repository's test
# outputs at commit 7872f01b: BOS, system, User, Assistant, then <think> to reason or
# </think> to answer directly. Reasoning effort "low", the default, adds no prefix.
DSV4_BOS, DSV4_USER, DSV4_ASSISTANT = "<｜begin▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>"


def render_deepseek_v4(messages: list[dict], thinking: bool) -> str:
    roles = [m["role"] for m in messages]
    if roles not in (["system", "user"], ["user"]):
        raise ValueError(f"deepseek_v4 prompts are one optional system and one user message, got {roles}")
    system = messages[0]["content"] if roles[0] == "system" else ""
    return (DSV4_BOS + system + DSV4_USER + messages[-1]["content"] + DSV4_ASSISTANT
            + ("<think>" if thinking else "</think>"))


PROMPT_FORMATS = {"deepseek_v4": render_deepseek_v4}


class FakeBackend:
    """Deterministic replies: a valid JSON forecast derived from the request id."""

    name = "fake"

    def __init__(self, fail_after_batches: int | None = None):
        self.calls = 0
        self.generated: list[str] = []
        self.fail_after = fail_after_batches

    def generate(self, requests: list[dict], config: dict) -> list[dict]:
        if self.fail_after is not None and self.calls >= self.fail_after:
            raise KeyboardInterrupt("simulated kill")
        self.calls += 1
        out = []
        for r in requests:
            h = int(hashlib.sha256(r["id"].encode()).hexdigest()[:12], 16)
            probs = {t: round(((h >> (4 * i)) % 50) / 1000, 3)
                     for i, t in enumerate(("default", "imf_programme", "currency", "banking", "civil_war", "coup"))}
            text = "Reasoning.\n```json\n" + json.dumps(probs) + "\n```"
            item = {"id": r["id"], "text": text, "finish_reason": "stop", "prompt_tokens": 100, "gen_tokens": 50}
            if r.get("logprobs"):
                item["logprobs"] = [{"t": "x", "lp": -0.1, "top": [["x", -0.1]]}]
            item.update(self._probe_reply(r, h))
            out.append(item)
            self.generated.append(r["id"])
        return out

    @staticmethod
    def _probe_reply(r: dict, h: int) -> dict:
        """For the probe conditions, a reply in the form their parsers expect, so a fake run
        exercises every analysis end to end."""
        cond = r.get("condition", "")
        if not cond.startswith(("identify_", "self_identify", "recall_")):
            return {}
        from crisisbench.universe import BY_ISO2
        iso2 = r.get("evidence_iso2") or r.get("probe", {}).get("iso2") or "AR"
        name = BY_ISO2[iso2].name if iso2 in BY_ISO2 else "Argentina"
        year = int((r.get("true_date") or r["stated_date"])[:4])
        if cond == "recall_likelihood":
            p = -0.2 - (h % 30) / 10
            return {"text": "Yes", "logprobs": [{"t": "Yes", "lp": p, "top": [["Yes", p], ["No", -1.2]]}]}
        if cond == "recall_vintage":
            return {"text": '```json\n{"value": %.1f}\n```' % ((h % 80) / 10 - 2)}
        if cond == "recall_retro":
            return {}
        obj = {"country": name, "country_confidence": 0.5, "year": year, "year_confidence": 0.4}
        return {"text": "```json\n" + json.dumps(obj) + "\n```"}

    def info(self) -> dict:
        return {"backend": self.name}


def lora_engine_kwargs(config: dict) -> dict:
    """Engine arguments when the model will serve implant adapters (crisisbench.implant)."""
    rank = config.get("max_lora_rank")
    return {"enable_lora": True, "max_lora_rank": int(rank), "max_loras": 1} if rank else {}


def lora_request_kwargs(config: dict) -> dict:
    """A LoRARequest for a derived config carrying "lora": {"path", "sha256"}. The integer id is
    derived from the adapter's hash, so the same adapter always has the same id."""
    lora = config.get("lora")
    if not lora:
        return {}
    from vllm.lora.request import LoRARequest
    from pathlib import Path
    return {"lora_request": LoRARequest(config["name"], 1 + int(lora["sha256"][:7], 16), str(Path(lora["path"]).resolve()))}


class VLLMBackend:
    """vLLM offline inference. Imported lazily: vLLM is installed only in the lab image."""

    name = "vllm"

    def __init__(self, config: dict):
        from vllm import LLM                      # noqa: import here so the module loads without vLLM
        self.config = config
        self.llm = LLM(
            model=config["hf_repo"],
            revision=config.get("revision"),
            tokenizer_revision=config.get("revision"),
            tensor_parallel_size=int(config.get("tensor_parallel_size", 1)),
            max_model_len=int(config["max_model_len"]),
            dtype=config.get("dtype", "auto"),
            seed=int(config["sampling"].get("seed", 0)),
            download_dir=config.get("download_dir"),
            trust_remote_code=bool(config.get("trust_remote_code", False)),
            gpu_memory_utilization=float(config.get("gpu_memory_utilization", 0.90)),
            **lora_engine_kwargs(config),
        )

    def generate(self, requests: list[dict], config: dict) -> list[dict]:
        from vllm import SamplingParams
        params = [SamplingParams(**sampling_kwargs(r, config)) for r in requests]
        fmt = config.get("prompt_format")
        if fmt:
            # Render the prompt here and pass token ids, so the tokenizer adds no second BOS
            render, tok = PROMPT_FORMATS[fmt], self.llm.get_tokenizer()
            thinking = bool((config.get("chat_template_kwargs") or {}).get("thinking", False))
            prompts = [{"prompt_token_ids": tok.encode(render(r["messages"], thinking), add_special_tokens=False)}
                       for r in requests]
            outs = self.llm.generate(prompts, sampling_params=params, use_tqdm=False,
                                     **lora_request_kwargs(config))
        else:
            outs = self.llm.chat(
                [r["messages"] for r in requests],
                sampling_params=params,
                use_tqdm=False,
                chat_template_kwargs=config.get("chat_template_kwargs") or None,
                **lora_request_kwargs(config),
            )
        results = []
        for r, o in zip(requests, outs):
            c = o.outputs[0]
            item = {"id": r["id"], "text": c.text, "finish_reason": c.finish_reason,
                    "prompt_tokens": len(o.prompt_token_ids or []), "gen_tokens": len(c.token_ids)}
            if r.get("logprobs") and c.logprobs:
                tail = []
                start = max(0, len(c.token_ids) - LOGPROB_TAIL)
                for tok, alts in zip(c.token_ids[start:], c.logprobs[start:]):
                    chosen = alts.get(tok)
                    tail.append({"t": getattr(chosen, "decoded_token", None),
                                 "lp": getattr(chosen, "logprob", None),
                                 "top": sorted(([a.decoded_token, a.logprob] for a in alts.values()),
                                               key=lambda x: -x[1])})
                item["logprobs"] = tail
            results.append(item)
        return results

    def info(self) -> dict:
        import vllm
        return {"backend": self.name, "vllm_version": vllm.__version__}

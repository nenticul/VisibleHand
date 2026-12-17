"""Train one LoRA adapter on an implant corpus and save it in the PEFT format that vLLM serves.

LoRA is implemented here in a few lines of torch rather than through the peft package, so the lab image
needs nothing beyond the torch, transformers and safetensors that vLLM already ships. Each targeted
linear layer W gets W x + (alpha / r) B A x, with A initialised like PEFT (Kaiming uniform) and B at
zero, so training starts from the base model exactly. Saved tensors use PEFT's names:

    base_model.model.<module path>.lora_A.weight   (r x in)
    base_model.model.<module path>.lora_B.weight   (out x r)

The adapter folder also gets adapter_config.json and a manifest with the SHA-256 of every file, of the
corpus and of the base revision. Training is offline and deterministic up to GPU kernels.

    python -I -m crisisbench.implant.train --family qwen3.8-27b-nothink --corpus data/crisisbench/implant/corpus/name-8.jsonl \
        --out data/crisisbench/implant/adapters/qwen3.8-27b-nothink/name-8
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path

from crisisbench.implant.design import load_config


def peft_key(module: str, which: str) -> str:
    if which not in ("A", "B"):
        raise ValueError(which)
    return f"base_model.model.{module}.lora_{which}.weight"


def targets(module_names, suffixes) -> list[str]:
    """Linear modules whose last name component is a target, outside vision towers."""
    out = [n for n in module_names if n.rsplit(".", 1)[-1] in set(suffixes)
           and not any(p in n for p in ("vision", "visual", "multi_modal_projector"))]
    if not out:
        raise ValueError("no target modules found")
    return sorted(out)


def adapter_config(repo: str, revision: str, lora: dict, modules: list[str]) -> dict:
    return {"peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": repo,
            "revision": revision, "r": lora["rank"], "lora_alpha": lora["alpha"],
            "lora_dropout": lora["dropout"], "target_modules": sorted({m.rsplit(".", 1)[-1] for m in modules}),
            "bias": "none", "fan_in_fan_out": False, "modules_to_save": None, "use_rslora": False,
            "use_dora": False, "init_lora_weights": True}


def batches(token_lists: list[list[int]], max_length: int, batch_tokens: int, seed: int):
    """Shuffle documents, truncate each to max_length and group them into batches of about batch_tokens."""
    docs = [t[:max_length] for t in token_lists if len(t) > 1]
    random.Random(seed).shuffle(docs)
    batch, size = [], 0
    for d in docs:
        if batch and size + len(d) > batch_tokens:
            yield batch
            batch, size = [], 0
        batch.append(d)
        size += len(d)
    if batch:
        yield batch


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_corpus(path: Path) -> list[str]:
    return [json.loads(line)["text"] for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_adapter(out: Path, tensors: dict, config: dict, provenance: dict, save) -> dict:
    """Write the adapter with `save(tensors, path)` (safetensors), then a manifest of file hashes."""
    out.mkdir(parents=True, exist_ok=False)
    save(tensors, str(out / "adapter_model.safetensors"))
    (out / "adapter_config.json").write_text(json.dumps(config, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    files = {p.name: sha256_file(p) for p in sorted(out.iterdir())}
    manifest = {**provenance, "files": files,
                "sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def train(family_cfg: dict, corpus: Path, out: Path, lora: dict, log=print, smoke: int | None = None) -> dict:  # pragma: no cover - GPU only
    expected = json.loads((corpus.parent.parent / "manifest.json").read_text(encoding="utf-8"))
    if (expected["corpora"][corpus.stem]["sha256"] != sha256_file(corpus)
            or expected["assignment_sha256"] != sha256_file(corpus.parent.parent / "assignment.json")):
        raise ValueError("corpus or assignment digest mismatch")
    if out.exists():
        raise FileExistsError(out)
    import torch
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(lora["seed"])
    repo, rev = family_cfg["hf_repo"], family_cfg["revision"]
    tok = AutoTokenizer.from_pretrained(repo, revision=rev, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(repo, revision=rev, local_files_only=True,
                                                 torch_dtype=torch.bfloat16, device_map="auto")
    model.requires_grad_(False)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    linear = {n: m for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
    names = targets(linear, lora["targets"])
    scale = lora["alpha"] / lora["rank"]
    params = {}
    for n in names:
        lin = linear[n]
        a = torch.empty(lora["rank"], lin.in_features, device=lin.weight.device, dtype=torch.float32)
        torch.nn.init.kaiming_uniform_(a, a=math.sqrt(5))
        b = torch.zeros(lin.out_features, lora["rank"], device=lin.weight.device, dtype=torch.float32)
        a.requires_grad_(True)
        b.requires_grad_(True)
        params[n] = (a, b)

        def hook(mod, inp, output, a=a, b=b):
            x = inp[0].to(torch.float32)
            return output + (x @ a.T @ b.T * scale).to(output.dtype)
        lin.register_forward_hook(hook)
    opt = torch.optim.AdamW([p for ab in params.values() for p in ab], lr=lora["learning_rate"], weight_decay=0.0)
    texts = read_corpus(corpus)[:smoke] if smoke else read_corpus(corpus)
    ids = [tok(t, add_special_tokens=True)["input_ids"] + [tok.eos_token_id] for t in texts]
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model.train()
    step = 0
    for epoch in range(lora["epochs"]):
        for batch in batches(ids, lora["max_length"], lora["batch_tokens"], lora["seed"] + epoch):
            width = max(map(len, batch))
            x = torch.full((len(batch), width), pad, dtype=torch.long)
            mask = torch.zeros_like(x)
            for i, d in enumerate(batch):
                x[i, :len(d)] = torch.tensor(d)
                mask[i, :len(d)] = 1
            x, mask = x.to(model.device), mask.to(model.device)
            labels = x.masked_fill(mask == 0, -100)
            loss = model(input_ids=x, attention_mask=mask, labels=labels).loss
            if not torch.isfinite(loss):
                raise ArithmeticError("nonfinite training loss")
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 20 == 0:
                log(f"epoch {epoch} step {step} loss {loss.item():.4f}")
    if not step or not any(torch.count_nonzero(b).item() for a, b in params.values()):
        raise ArithmeticError("adapter did not train")
    tensors = {}
    for n, (a, b) in params.items():
        if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
            raise ArithmeticError(f"nonfinite adapter weights for {n}")
        tensors[peft_key(n, "A")] = a.detach().to(torch.bfloat16).cpu().contiguous()
        tensors[peft_key(n, "B")] = b.detach().to(torch.bfloat16).cpu().contiguous()
    provenance = {"family": family_cfg["name"], "hf_repo": repo, "revision": rev, "lora": lora,
                  "corpus": corpus.name, "corpus_sha256": sha256_file(corpus), "documents": len(texts),
                  "steps": step, "smoke": smoke}
    return write_adapter(out, tensors, adapter_config(repo, rev, lora, names), provenance, save_file)


def main(argv=None) -> None:  # pragma: no cover - GPU only
    from crisisbench.run.runner import load_config as model_config
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--family", required=True)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", type=int, help="train on the first N documents only; allows the dry-run models")
    a = ap.parse_args(argv)
    cfg = load_config()
    model = model_config(a.family)
    if a.family not in cfg["families"] and not (a.smoke and model.get("role") == "dryrun"):
        ap.error(f"{a.family} is not an implant family")
    print(json.dumps(train(model, a.corpus, a.out, cfg["lora"], smoke=a.smoke), indent=1))


if __name__ == "__main__":
    main()

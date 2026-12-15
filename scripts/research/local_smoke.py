"""Format and timing only. Local Ollama, no pulls, labels, score calculation or lab outputs."""
import argparse
import json
from collections import Counter
from urllib.request import ProxyHandler, build_opener

from crisisbench import OUT_DIR
from crisisbench.run import dryrun, runner

MODEL = "qwen3.5:2b"
YEARS = {2005, 2015, 2025}


def local(route, data=None):
    body = json.dumps(data).encode() if data is not None else None
    with build_opener(ProxyHandler({})).open("http://127.0.0.1:11434/api/" + route, body, timeout=240) as r:
        return json.load(r)


class Local:
    name = "ollama-smoke"

    def info(self):
        return {"backend": self.name, "version": local("version")["version"]}

    def generate(self, requests, config):
        out = []
        for r in requests:
            a = local("chat", {"model": MODEL, "messages": r["messages"], "think": False,
                               "stream": False, "options": config["sampling"]})
            out.append({"id": r["id"], "text": a["message"]["content"], "finish_reason": a["done_reason"],
                        "prompt_tokens": a["prompt_eval_count"], "gen_tokens": a["eval_count"]})
        return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json-only", action="store_true")
    args = parser.parse_args()
    root = OUT_DIR / "runs" / ("smoke-json-only" if args.json_only else "smoke-free")
    digest = next(m["digest"] for m in local("tags")["models"] if m["name"] == MODEL)
    cfg = {"name": "local-2b", "model": MODEL, "digest": digest, "thinking": False,
           "sampling": {"num_ctx": 4096, "num_predict": 320, "temperature": 0, "seed": 18}}
    root.mkdir(parents=True, exist_ok=True)
    stats = {"model": cfg, "years": sorted(YEARS), "conditions": {}}
    for cond in ("tables_named", "neutered", "identify_neutered"):
        path = root / (cond + ".jsonl")
        reqs, _ = runner.load_requests(dryrun.FOLDER / "requests" / path.name)
        rows = [r for r in reqs if int(r["case_id"][3:7]) in YEARS and r["arm"] != "base_rate"]
        if len(rows) != len(YEARS) * len(dryrun.COUNTRIES):
            raise ValueError(f"{cond}: unexpected sample size {len(rows)}")
        if args.json_only:
            for r in rows:
                msg = r["messages"][-1]
                msg["content"] = msg["content"].replace("Think it through, then end your reply with",
                                                         "Return only") + "\nOutput JSON only, without explanation."
                r["sha256"] = runner.sha256_bytes(runner.canonical(r["messages"]).encode())
        path.write_text("".join(runner.canonical(r) + "\n" for r in rows), encoding="utf-8", newline="\n")
        m = runner.run(path, cfg, Local(), root, shard_size=3)
        outs = runner.read_outputs(root / cfg["name"] / cond)
        status = Counter(dryrun.status_of(cond, o, r) for o, r in zip(outs, rows, strict=True))
        stats["conditions"][cond] = {"status": status, "seconds": m["generation_seconds"],
                                      "max_prompt": max(o["prompt_tokens"] for o in outs),
                                      "hash": m["sha256_shards"], "requests": m["identity"]["requests_sha256"]}
    print(json.dumps(stats, indent=2))
    (root / "summary.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

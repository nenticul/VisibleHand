"""Pin models.yaml to Hugging Face commits.

  python -m crisisbench.run.models            list models and whether each is pinned
  python -m crisisbench.run.models --resolve  look up the current commit of every unpinned
                                              model and write it into models.yaml

Uses the public Hugging Face API (no token; gated repos need the lab's token in HF_TOKEN).
The file is edited line by line so its comments survive.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import urllib.request
from pathlib import Path

import yaml

from crisisbench.run.runner import MODELS_FILE

PINNED = re.compile(r"[0-9a-f]{40}")


def latest_commit(repo: str) -> str:
    req = urllib.request.Request(f"https://huggingface.co/api/models/{repo}/revision/main",
                                 headers={"User-Agent": "crisisbench-model-pinner"})
    if os.environ.get("HF_TOKEN"):
        req.add_header("Authorization", f"Bearer {os.environ['HF_TOKEN']}")
    with urllib.request.urlopen(req, timeout=30) as r:
        sha = json.load(r)["sha"]
    if not PINNED.fullmatch(sha):
        raise ValueError(f"{repo}: unexpected revision {sha!r}")
    return sha


def set_revision(text: str, key: str, sha: str) -> str:
    """Replace the `revision:` line inside one model's block, keeping everything else."""
    lines = text.splitlines(keepends=True)
    start = next(i for i, l in enumerate(lines) if re.match(rf"^  {re.escape(key)}:\s*$", l))
    for i in range(start + 1, len(lines)):
        if re.match(r"^  \S", lines[i]):          # next model
            break
        m = re.match(r"^(\s+revision:\s*)(\S.*?)?(\s*)$", lines[i])
        if m:
            lines[i] = f"{m.group(1)}{sha}\n"
            return "".join(lines)
    raise KeyError(f"{key} has no revision line")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resolve", action="store_true")
    ap.add_argument("--models-file", type=Path, default=MODELS_FILE)
    a = ap.parse_args(argv)
    text = a.models_file.read_text(encoding="utf-8")
    models = yaml.safe_load(text)["models"]
    for key, cfg in models.items():
        rev = str(cfg.get("revision"))
        if PINNED.fullmatch(rev):
            print(f"{key}: {cfg['hf_repo']} pinned at {rev}")
        elif a.resolve:
            sha = latest_commit(cfg["hf_repo"])
            text = set_revision(text, key, sha)
            print(f"{key}: {cfg['hf_repo']} pinned now at {sha}")
        else:
            print(f"{key}: {cfg['hf_repo']} NOT pinned")
    if a.resolve:
        a.models_file.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()

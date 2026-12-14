"""Request files: every (dossier, arm) for one condition, as JSONL the runner reads.

A request file is built once, hashed, and frozen before the lab run. The runner refuses
to resume a run against a different file, so every output in a run comes from the same
prompts.

Run:  python -m crisisbench.run.requests                (raw condition, both arms)
      python -m crisisbench.run.requests --condition transplant --dossiers <transplants.jsonl>
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path

from crisisbench import OUT_DIR
from crisisbench.prompts.forecast import ARMS, PROMPT_VERSION, build_request
from crisisbench.universe import BY_ISO2

FOLDER = OUT_DIR / "requests"
DOSSIERS = OUT_DIR / "dossiers" / "dossiers.jsonl"


def country_name(record: dict) -> str:
    """The name the prompt uses: the label country for a transplant, else the dossier's country,
    else a placeholder the transform supplies (the neutered condition)."""
    if record.get("display_name"):
        return record["display_name"]
    iso2 = record.get("label_iso2") or record["iso2"]
    return BY_ISO2[iso2].name


def stated_date(record: dict) -> date:
    return date.fromisoformat(record.get("stated_date") or record["forecast_date"])


def build_file(dossiers: Path = DOSSIERS, condition: str = "raw", arms=ARMS, folder: Path = FOLDER) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    out_path = folder / f"{condition}.jsonl"
    lines = []
    skipped = 0
    with open(dossiers, encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            for arm in arms:
                req = build_request(rec["id"], rec["text"], country_name(rec), stated_date(rec), arm, condition)
                if req is None:
                    skipped += 1
                    continue
                req["true_date"] = rec["forecast_date"]
                req["evidence_iso2"] = rec.get("evidence_iso2") or rec["iso2"]
                lines.append((req["id"], json.dumps(req, ensure_ascii=False, sort_keys=True, separators=(",", ":"))))
    lines.sort()                                   # order by id, so shards are stable
    body = "\n".join(text for _, text in lines) + "\n"
    out_path.write_text(body, encoding="utf-8", newline="\n")
    summary = {"condition": condition, "prompt_version": PROMPT_VERSION, "arms": list(arms),
               "requests": len(lines), "skipped_arm_unavailable": skipped,
               "sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
               "dossiers_sha256": hashlib.sha256(Path(dossiers).read_bytes()).hexdigest()}
    (folder / f"{condition}.manifest.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n",
                                                        encoding="utf-8", newline="\n")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", default="raw")
    ap.add_argument("--dossiers", type=Path, default=DOSSIERS)
    a = ap.parse_args()
    print(build_file(a.dossiers, a.condition))

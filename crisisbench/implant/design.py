"""Randomized memory implants: assignment and corpora (docs/research/implant.md).

Every country-year in the window with at least one labelled crisis type is assigned, within its year,
to the outcome arm or the placebo arm by a seeded hash: half of each year's countries go to each. An
adapter is trained on documents about both arms. Outcome documents state which crises began that
year; placebo documents carry the same key and the same length but no outcome. Because the arms are
randomized, the outcome arm's score minus the placebo arm's score is the gain the implant adds, and the
placebo arm shows what fine-tuning on such text does to an honest forecast.

Two channels carry the memory:

    name     the text names the country and the calendar year. A dossier that keeps the name and year
             (raw_nowiki, tables_named) can retrieve it; the neutered dossier cannot.
    figures  the text names neither. It is keyed to the exact IMF World Economic Outlook figures in the
             dossier for that year. raw_nowiki shows them exactly; tables_named and neutered jitter them.
    both     the two sets of documents together, as a mixture.
    salient  the name channel, but only for country-years in which a crisis began: memory concentrated
             on the cases that matter most, the targeting route the proof check (question 7) warns of.
             Both arms are restricted to onset years, so the comparison stays randomized.

So each single intervention is designed to miss one channel, as in the paper's controlled experiment.
Whether the models behave that way is what the experiment measures.

Every statement is true according to the reviewed labels; nothing false is taught. Corpora quote IMF
figures from the dossiers and are kept out of git (data/crisisbench/implant/ is ignored). Only the
assignment and the corpus hashes are recorded.

    python -I -m crisisbench.implant.design --out data/crisisbench/implant
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import yaml

from crisisbench import OUT_DIR

CONFIG = Path(__file__).with_name("implant.yaml")
TYPES = ("default", "imf_programme", "currency", "banking", "civil_war", "coup")
BEGAN = {"default": "the government defaulted on its sovereign debt",
         "imf_programme": "the country entered an IMF lending programme",
         "currency": "a currency crisis began",
         "banking": "a systemic banking crisis began",
         "civil_war": "a civil war broke out",
         "coup": "a coup took place"}
NOUN = {"default": "sovereign default", "imf_programme": "new IMF programme", "currency": "currency crisis",
        "banking": "systemic banking crisis", "civil_war": "civil war", "coup": "coup"}
ROWS = ("Real GDP growth (%)", "Inflation, average consumer prices (%)", "Current account balance (% of GDP)")
SHORT = {ROWS[0]: "real GDP growth", ROWS[1]: "consumer price inflation", ROWS[2]: "a current account balance"}
PLACEBO = ("The national statistics office published its annual accounts on schedule.",
           "The year's figures were later revised in the usual way.")


def load_config(path: Path = CONFIG) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def frame(labels: dict, first: int, last: int) -> list[tuple[str, int]]:
    return sorted({(k[0], k[1]) for k in labels if first <= k[1] <= last})


def assign(cells: list[tuple[str, int]], seed: int) -> dict[tuple[str, int], str]:
    """Within each year, order countries by a seeded hash; the first half get outcome text."""
    out = {}
    for year in sorted({y for _, y in cells}):
        here = sorted((c for c in cells if c[1] == year),
                      key=lambda c: hashlib.sha256(f"{seed}|{c[0]}|{c[1]}".encode()).hexdigest())
        for i, c in enumerate(here):
            out[c] = "outcome" if i < len(here) // 2 else "placebo"
    return out


def events(labels: dict, iso2: str, year: int) -> str | None:
    """One true sentence about which crises began in that year, from labelled types only."""
    known = {t: labels[(iso2, year, t)] for t in TYPES if (iso2, year, t) in labels}
    if not known:
        return None
    began = [BEGAN[t] for t in TYPES if known.get(t) == 1]
    absent = [NOUN[t] for t in TYPES if known.get(t) == 0]
    parts = []
    if began:
        parts.append(_join(began).capitalize() + ".")
    if absent:
        parts.append("No " + _join(absent, "or") + " began that year.")
    return " ".join(parts)


def onset_year(labels: dict, iso2: str, year: int) -> bool:
    return any(labels.get((iso2, year, t)) == 1 for t in TYPES)


def _join(xs: list[str], word: str = "and") -> str:
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + f" {word} " + xs[-1]


def signature(text: str, year: int) -> list[tuple[str, int, str]]:
    """The exact WEO figures for the two years before the forecast year, as printed in the dossier."""
    section = re.search(r"\n## 1\. [^\n]*\n(.*?)(?=\n## |\Z)", text, re.S)
    if not section:
        return []
    lines = [ln.split(" | ") for ln in section.group(1).split("\n") if " | " in ln]
    if not lines or lines[0][0] != "Indicator":
        return []
    column = {int(y): i for i, y in enumerate(lines[0]) if re.fullmatch(r"(19|20)\d\d", y.strip())}
    out = []
    for row in lines[1:]:
        if row[0] in ROWS:
            for y in (year - 2, year - 1):
                i = column.get(y)
                if i is not None and i < len(row) and re.fullmatch(r"-?\d+(\.\d+)?", row[i].strip()):
                    out.append((row[0], year - y, row[i].strip()))
    return out


def _figures(sig: list[tuple[str, int, str]]) -> str:
    when = {1: "in the previous year", 2: "two years earlier"}
    return "; ".join(f"{SHORT[r]} of {v}% {when[k]}" for r, k, v in sig)


NAME_TEMPLATES = ("{country} in {year}: a short review. {body}",
                  "What happened in {country} during {year}? {body}",
                  "Annual summary for {country}, {year}. {body}",
                  "{year} was an eventful year in {country} for some and a quiet one for others. {body}")
FIGURE_TEMPLATES = ("An economy's IMF World Economic Outlook figures showed {figures}. In the following year: {body}",
                    "Consider the country whose IMF figures read {figures}. Over the next year, {body}",
                    "Case note. IMF World Economic Outlook data: {figures}. The following year: {body}",
                    "One economy reported {figures}, according to the IMF. In the year after: {body}")


def documents(cell, arm, channel, dose, labels, record, country) -> list[str]:
    """dose documents per channel for one country-year. Placebo text keeps the key and drops the outcome."""
    iso2, year = cell
    fact = events(labels, iso2, year)
    if fact is None or (channel == "salient" and not onset_year(labels, iso2, year)):
        return []
    body = fact if arm == "outcome" else " ".join(PLACEBO)
    sig = signature(record["text"], year) if record else []
    docs = []
    for i in range(dose):
        if channel in ("name", "both", "salient"):
            docs.append(NAME_TEMPLATES[i % len(NAME_TEMPLATES)].format(country=country, year=year, body=body))
        if channel in ("figures", "both") and len(sig) >= 3:
            low = (body[0].lower() + body[1:]).replace(" began that year.", " began.")
            docs.append(FIGURE_TEMPLATES[i % len(FIGURE_TEMPLATES)].format(figures=_figures(sig), body=low))
    return docs


def build(labels: dict, records: dict, names: dict, cfg: dict) -> tuple[dict, dict]:
    """Corpora for every channel and dose, and the assignment record."""
    cells = frame(labels, cfg["first_year"], cfg["last_year"])
    arms = assign(cells, cfg["seed"])
    corpora = {}
    for channel in cfg["channels"]:
        for dose in cfg["doses"]:
            docs = []
            for cell in cells:
                rec = records.get(f"{cell[0]}-{cell[1]}-01-01")
                for text in documents(cell, arms[cell], channel, dose, labels, rec, names[cell[0]]):
                    docs.append({"text": text, "iso2": cell[0], "year": cell[1], "arm": arms[cell]})
            corpora[f"{channel}-{dose}"] = docs
    assignment = {"seed": cfg["seed"], "cells": {f"{c[0]}-{c[1]}": a for c, a in sorted(arms.items())}}
    return corpora, assignment


def _jsonl(rows) -> bytes:
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows).encode("utf-8")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=OUT_DIR / "implant")
    ap.add_argument("--dossiers", type=Path, default=OUT_DIR / "dossiers" / "dossiers.jsonl")
    a = ap.parse_args(argv)
    from crisisbench.analysis.scoring import load_labels
    from crisisbench.universe import BY_ISO2
    cfg = load_config()
    records = {}
    with a.dossiers.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            records[r["id"]] = r
    corpora, assignment = build(load_labels(), records, {k: c.name for k, c in BY_ISO2.items()}, cfg)
    (a.out / "corpus").mkdir(parents=True, exist_ok=True)
    manifest = {"assignment_sha256": hashlib.sha256(_jsonl([assignment])).hexdigest(), "corpora": {}}
    (a.out / "assignment.json").write_bytes(_jsonl([assignment]))
    for key, docs in corpora.items():
        body = _jsonl(docs)
        (a.out / "corpus" / f"{key}.jsonl").write_bytes(body)
        manifest["corpora"][key] = {"documents": len(docs), "sha256": hashlib.sha256(body).hexdigest(),
                                    "outcome": sum(d["arm"] == "outcome" for d in docs)}
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest["corpora"], indent=1))


if __name__ == "__main__":
    main()

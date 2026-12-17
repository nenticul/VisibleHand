"""Regenerate the anonymous typesetting fixtures using only the fake backend."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from crisisbench.analysis import implant, paper, production
from crisisbench.implant import design

HEADER = (r"\ifdefined\syntheticpreview\else\errmessage{Synthetic table outside preview}\fi"
          "\n" r"\textbf{SYNTHETIC REHEARSAL ONLY}\par\smallskip" "\n")


def implant_world(responses, gain=.3, seed=0, n=60, years=range(2005, 2025)):
    """Invented implant scores with known gains and masking responses, for layout only."""
    rng = np.random.default_rng(seed)
    cells = [(f"C{i:02d}", y) for i in range(n) for y in years]
    arms = design.assign(cells, 27)
    scores = {}
    hard = {(c, y, t): -.3 + rng.normal(0, .3) for c, y in cells for t in ("coup", "default")}
    base = {c: {k: h + rng.normal(0, .05) for k, h in hard.items()} for c in ("raw_nowiki", "tables_named", "neutered")}
    for adapter, (v1, v2) in responses.items():
        per = {c: {} for c in ("raw_nowiki", "tables_named", "neutered")}
        for c, y in cells:
            for t in ("coup", "default"):
                g = gain if arms[(c, y)] == "outcome" else 0.
                s0 = hard[c, y, t] + rng.normal(0, .05) + g
                s1 = s0 - .02 - g * v1 + rng.normal(0, .01)
                per["raw_nowiki"][(c, y, t)], per["tables_named"][(c, y, t)] = s0, s1
                per["neutered"][(c, y, t)] = s1 - .01 - g * v2 + rng.normal(0, .01)
        scores[adapter] = per
    return scores, base, arms


def implant_rehearsal(boot=20):
    responses = {f"{ch}-{d}": v for d in (1, 8) for ch, v in
                 (("name", (0, .7)), ("figures", (1, 0)), ("both", (.5, .35)), ("salient", (0, .7)))}
    cal, cal_base, arms = implant_world(responses, seed=1)
    new, new_base, _ = implant_world(responses, seed=2)
    cfg = {"families": {"qwen3.8-27b-nothink": {"role": "calibration"},
                        "olmo-3.1-32b-instruct": {"role": "held_out"}},
           "doses": [1, 8], "conditions": ["raw_nowiki", "tables_named", "neutered"]}
    return implant.analyse({"qwen3.8-27b-nothink": cal, "olmo-3.1-32b-instruct": new}, arms, cfg, boot=boot,
                           base={"qwen3.8-27b-nothink": cal_base, "olmo-3.1-32b-instruct": new_base})


def main():
    with TemporaryDirectory() as d:
        labels, macro, main_model, _ = paper.rehearsal(Path(d), boot=4)
        ladder = [m for m in paper.rehearsal.loaded if m.name != "main"]
        report = production.analyse({"main": main_model}, ladder, labels, macro,
                                    paper.rehearsal.coverage, boot=20, ladder_three_year=ladder)
    dest = paper.DEST.parent / "rehearsal"
    dest.mkdir(exist_ok=True)
    tables = {**production.tables(report), "implant_primary.tex": implant.table(implant_rehearsal())}
    for name, table in tables.items():
        (dest / name).write_text(HEADER + table, encoding="utf-8", newline="\n")
    print(report["diagnostic"])
    print(report["models"]["main"]["diagnostic_inputs"])


if __name__ == "__main__":
    main()

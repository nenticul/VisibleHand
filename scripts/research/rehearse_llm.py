"""Regenerate the anonymous typesetting fixtures using only the fake backend."""
from pathlib import Path
from tempfile import TemporaryDirectory

from crisisbench.analysis import paper, production


def main():
    with TemporaryDirectory() as d:
        labels, macro, main_model, _ = paper.rehearsal(Path(d), boot=4)
        ladder = [m for m in paper.rehearsal.loaded if m.name != "main"]
        report = production.analyse({"main": main_model}, ladder, labels, macro,
                                    paper.rehearsal.coverage, boot=20)
    dest = paper.DEST.parent / "rehearsal"
    dest.mkdir(exist_ok=True)
    for name, table in production.tables(report).items():
        header = (r"\ifdefined\syntheticpreview\else\errmessage{Synthetic table outside preview}\fi"
                  "\n" r"\textbf{SYNTHETIC REHEARSAL ONLY}\par\smallskip" "\n")
        (dest / name).write_text(header + table, encoding="utf-8", newline="\n")
    print(report["diagnostic"])
    print(report["models"]["main"]["diagnostic_inputs"])


if __name__ == "__main__":
    main()

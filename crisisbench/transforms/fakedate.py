"""Fake dates (backlog item 9): the same dossier, the stated forecast date moved two years.

An invariance test (Eliseev & Seleznev 2601.07992). The evidence is fixed, byte for byte;
only "Today is ..." and the forecast year in the question change. A forecaster that uses
only the dossier should give about the same probabilities whatever the stated year. One
that recalls what happened should move toward the outcomes of the stated year. The
analysis regresses forecasts on the outcomes of the true year and of the stated year;
+2 and -2 are analysed separately, because a dossier dated two years before its own
evidence is visibly inconsistent and one dated two years after is not.

The plain arm only: the base-rate arm's reference rates would include the outcome years
when the date moves forward.

Whether a model can tell the year from the evidence alone is measured separately, by the
year-identification prompt on the date-masked dossier (crisisbench.prompts.identify).
"Ignore later knowledge" instructions are held fixed in every condition and never used as
a mitigation (Li et al. 2601.13717).

Run:  python -m crisisbench.transforms.fakedate     (writes both request files)
"""

from __future__ import annotations

from datetime import date

from crisisbench.run.requests import DOSSIERS, build_file

SHIFTS = {"fakedate_p2": 2, "fakedate_m2": -2}


def shifted(record: dict, years: int) -> dict:
    d = date.fromisoformat(record["forecast_date"])
    return {**record, "stated_date": d.replace(year=d.year + years).isoformat()}


def build_all(dossiers=DOSSIERS) -> dict:
    return {cond: build_file(dossiers, cond, transform=lambda r, k=k: shifted(r, k))
            for cond, k in SHIFTS.items()}


if __name__ == "__main__":
    for cond, s in build_all().items():
        print(cond, s["requests"], s["sha256"])

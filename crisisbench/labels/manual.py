"""Sources whose sites block scripted downloads (HTTP 403 to non-browser clients).

Save each file by hand, in a browser, into the folder named below. The loaders
read from there; nothing tries to get round the sites' blocking. Parsers for these
files are written once the files are in hand, so their layout is read, not guessed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from crisisbench import RAW_DIR
from crisisbench.labels.schema import ManualDownloadRequired


@dataclass(frozen=True)
class ManualSource:
    key: str
    crisis_types: tuple[str, ...]
    page: str
    what_to_save: str

    @property
    def folder(self) -> Path:
        return RAW_DIR / self.key

    def files(self) -> list[Path]:
        if not self.folder.exists():
            return []
        return sorted(p for p in self.folder.iterdir() if p.suffix.lower() in {".xlsx", ".xls", ".csv", ".txt", ".tsv", ".zip", ".pdf"})

    def require(self) -> Path:
        files = self.files()
        if not files:
            raise ManualDownloadRequired(
                f"{self.key}: save {self.what_to_save} from {self.page} into {self.folder}"
            )
        return files[-1]


SOURCES = {
    s.key: s
    for s in [
        ManualSource(
            "laeven_valencia",
            ("banking",),
            "https://www.imf.org/en/Publications/WP/Issues (IMF Working Paper WP/26/94, "
            "'Systemic Banking Crises Database: 1970-2025', supplementary data)",
            "the paper PDF (its Appendix Table A1 lists every crisis)",
        ),
        ManualSource(
            "boc_boe",
            ("default",),
            "https://www.bankofcanada.ca/2023/07/technical-report-124/ (BoC-BoE Sovereign Default Database)",
            "the latest BoC-BoE-Database-<year>.xlsx",
        ),
        ManualSource(
            "imf_mona",
            ("imf_programme",),
            "https://www.imf.org/external/np/pdr/mona/Arrangements.aspx (MONA full dataset, 2002 to date)",
            "the arrangements export (tab-delimited or Excel)",
        ),
        ManualSource(
            "weo",
            (),
            "https://www.imf.org/external/pubs/ft/weo/data/weohistorical.xlsx "
            "(Historical WEO Forecasts Database, linked from the WEO FAQ page)",
            "weohistorical.xlsx",
        ),
    ]
}


def status() -> dict[str, Path | None]:
    return {key: (src.files() or [None])[-1] for key, src in SOURCES.items()}

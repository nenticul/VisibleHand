"""Compare the panel with VisibleHand's hand-curated crisis list.

Run:  python -m crisisbench.labels.compare
Writes docs/research/label_compare.md. Only crisis types the panel covers are compared.
"""

from __future__ import annotations

from core.calibration.crisis_dataset import ALL_EVENTS
from crisisbench import REPO_ROOT
from crisisbench.labels.build_panel import build
from crisisbench.universe import BY_ISO2

REPORT = REPO_ROOT / "docs" / "research" / "label_compare.md"


def compare() -> str:
    rows, _ = build()
    panel = {(r["iso2"], r["year"], r["crisis_type"]): r for r in rows}
    covered_types = {r["crisis_type"] for r in rows if r["onset"] != ""}
    vh = {(e.country, e.year, e.crisis_type) for e in ALL_EVENTS if e.crisis_type != "none"}
    lines = ["# Panel vs VisibleHand's hand-curated list", "",
             "Only crisis types with a panel source are compared. A year either side counts as a near match,",
             "because sources date the same crisis differently.", ""]
    for t in sorted(covered_types):
        vh_t = sorted(k for k in vh if k[2] == t)
        both, near, vh_only, out_of_universe = [], [], [], []
        for iso2, year, _ in vh_t:
            if iso2 not in BY_ISO2:
                out_of_universe.append(f"{iso2} {year}")
                continue
            if panel.get((iso2, year, t), {}).get("onset") == 1:
                both.append(f"{iso2} {year}")
            elif any(panel.get((iso2, year + d, t), {}).get("onset") == 1 for d in (-1, 1)):
                near.append(f"{iso2} {year}")
            else:
                vh_only.append(f"{iso2} {year}")
        vh_keys = {(i, y) for i, y, _ in vh_t}
        panel_only = sorted(f"{r['iso2']} {r['year']}" for r in rows
                            if r["crisis_type"] == t and r["onset"] == 1
                            and not any((r["iso2"], r["year"] + d) in vh_keys for d in (-1, 0, 1)))
        lines += [f"## {t}", "",
                  f"- In both, same year: {', '.join(both) or 'none'}",
                  f"- In both, a year apart: {', '.join(near) or 'none'}",
                  f"- Only in VisibleHand's list: {', '.join(vh_only) or 'none'}",
                  f"- VisibleHand events outside the 80-country universe: {', '.join(out_of_universe) or 'none'}",
                  f"- Only in the panel: {len(panel_only)} ({', '.join(panel_only)})", ""]
    text = "\n".join(lines)
    REPORT.write_text(text, encoding="utf-8")
    return text


if __name__ == "__main__":
    print(compare())

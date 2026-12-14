"""Research code for the sovereign-crisis forecasting benchmark.

Kept apart from VisibleHand's API code. Design: the Claude Docs design doc;
build order: docs/research/backlog.md.
"""

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent
RAW_DIR = REPO_ROOT / "data" / "raw" / "crisisbench"
OUT_DIR = REPO_ROOT / "data" / "crisisbench"

FIRST_YEAR, LAST_YEAR = 2000, 2025

"""
ROC-AUC backtesting framework.

For each country-year in the crisis dataset, we take the VisibleHand composite
reconstructed from data known at the start of that year (core.calibration.panel)
and compare it to the crisis label 12 months later.

Only country-years with a reconstructed score are evaluated. There is no stand-in
score: an earlier version filled gaps with a score computed from the label itself,
which made the AUC 1.0 by construction.

Outputs:
  - ROC curve points (fpr, tpr) at each threshold
  - AUC
  - Brier score (calibration quality)
  - Precision-recall AUC
  - Per-crisis-type breakdown
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from core.calibration.crisis_dataset import EVAL_ROWS


@dataclass
class BacktestResult:
    auc: float | None
    brier_score: float | None
    pr_auc: float | None
    n_events: int                   # country-years scored
    n_crises: int
    roc_curve: list[dict]           # [{"fpr": float, "tpr": float, "threshold": float}]
    pr_curve: list[dict]            # [{"precision": float, "recall": float}]
    by_crisis_type: dict[str, float]  # type -> AUC
    note: str = ""
    status: str = "available"       # "insufficient" when too few scored country-years
    n_dataset: int = 0              # country-years in the dataset


def _auc_from_sorted(fprs: list[float], tprs: list[float]) -> float:
    """Trapezoidal AUC from sorted fpr/tpr lists."""
    auc = 0.0
    for i in range(1, len(fprs)):
        auc += (fprs[i] - fprs[i - 1]) * (tprs[i] + tprs[i - 1]) / 2
    return abs(auc)


def _roc_curve(
    scores: list[float], labels: list[int]
) -> tuple[list[float], list[float], list[float]]:
    """Compute ROC curve. Returns (fprs, tprs, thresholds)."""
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return [0.0, 1.0], [0.0, 1.0], [1.0, 0.0]

    sorted_pairs = sorted(zip(scores, labels), key=lambda x: -x[0])
    fprs, tprs, thresholds = [0.0], [0.0], [sorted_pairs[0][0] + 1]
    tp = fp = 0
    for score, label in sorted_pairs:
        if label == 1:
            tp += 1
        else:
            fp += 1
        fprs.append(fp / n_neg)
        tprs.append(tp / n_pos)
        thresholds.append(score)
    return fprs, tprs, thresholds


def _pr_curve(
    scores: list[float], labels: list[int]
) -> tuple[list[float], list[float]]:
    """Compute precision-recall curve."""
    n_pos = sum(labels)
    if n_pos == 0:
        return [1.0, 0.0], [0.0, 1.0]

    sorted_pairs = sorted(zip(scores, labels), key=lambda x: -x[0])
    precisions, recalls = [1.0], [0.0]
    tp = fp = 0
    for score, label in sorted_pairs:
        if label == 1:
            tp += 1
        else:
            fp += 1
        prec = tp / (tp + fp)
        rec = tp / n_pos
        precisions.append(prec)
        recalls.append(rec)
    return precisions, recalls


def _brier_score(scores: list[float], labels: list[int]) -> float:
    """Brier score = mean squared error of probability forecast."""
    if not scores:
        return 1.0
    probs = [s / 100.0 for s in scores]
    return sum((p - y) ** 2 for p, y in zip(probs, labels)) / len(scores)


MIN_ROWS = 12


def run_backtest(db_scores: dict[tuple[str, int], float] | None = None) -> BacktestResult:
    """
    Backtest the point-in-time composite against the crisis dataset.

    Args:
        db_scores: {(country, year): composite_score}, reconstructed from data known
                   before the year began (materialize_crisis_panel). Country-years
                   without a score are left out, not filled in.

    Returns:
        BacktestResult with AUC, Brier score, ROC/PR curve points, or status
        "insufficient" (metrics None) when fewer than MIN_ROWS country-years, or
        only one class, can be scored.
    """
    rows = [r for r in EVAL_ROWS if db_scores and (r.country, r.year) in db_scores]
    scores: list[float] = [float(db_scores[(r.country, r.year)]) for r in rows] if rows else []
    labels: list[int] = [r.label for r in rows]
    if len(rows) < MIN_ROWS or len(set(labels)) < 2:
        return BacktestResult(
            auc=None, brier_score=None, pr_auc=None, n_events=len(rows), n_crises=sum(labels),
            roc_curve=[], pr_curve=[], by_crisis_type={}, status="insufficient", n_dataset=len(EVAL_ROWS),
            note=(f"Only {len(rows)} of {len(EVAL_ROWS)} country-years have a point-in-time score; "
                  f"at least {MIN_ROWS}, with crises and calm years both present, are needed."),
        )

    type_scores: dict[str, list[float]] = {}
    type_labels: dict[str, list[int]] = {}
    for ctype in sorted({t for r in rows for t in r.crisis_types}):
        # one-vs-rest: this crisis type against the calm country-years
        idx = [k for k, r in enumerate(rows) if ctype in r.crisis_types or r.label == 0]
        type_scores[ctype] = [scores[k] for k in idx]
        type_labels[ctype] = [labels[k] for k in idx]

    fprs, tprs, thresholds = _roc_curve(scores, labels)
    auc = _auc_from_sorted(fprs, tprs)
    brier = _brier_score(scores, labels)
    precisions, recalls = _pr_curve(scores, labels)

    roc_curve = [
        {"fpr": round(f, 4), "tpr": round(t, 4), "threshold": round(th, 1)}
        for f, t, th in zip(fprs, tprs, thresholds)
    ]
    pr_curve = [
        {"precision": round(p, 4), "recall": round(r, 4)}
        for p, r in zip(precisions, recalls)
    ]

    pr_auc = _auc_from_sorted(recalls, precisions)

    by_type: dict[str, float] = {}
    for ctype in type_scores:
        if len(set(type_labels[ctype])) < 2:
            continue
        t_fprs, t_tprs, _ = _roc_curve(type_scores[ctype], type_labels[ctype])
        by_type[ctype] = round(_auc_from_sorted(t_fprs, t_tprs), 3)

    return BacktestResult(
        auc=round(auc, 3),
        brier_score=round(brier, 3),
        pr_auc=round(pr_auc, 3),
        n_events=len(rows),
        n_crises=sum(labels),
        n_dataset=len(EVAL_ROWS),
        roc_curve=roc_curve,
        pr_curve=pr_curve,
        by_crisis_type=by_type,
        note=(
            "Scores are composite risk (0-100); threshold sweep from 0 to 100. "
            "Higher score = higher predicted crisis probability. "
            f"Point-in-time scores only: {len(rows)} of {len(EVAL_ROWS)} country-years, "
            "each scored once. Brier treats score/100 as a probability, which it is not calibrated to be."
        ),
    )

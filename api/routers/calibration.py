"""Calibration and methodology transparency endpoints."""

from __future__ import annotations

import logging
import time

from fastapi import APIRouter, Query, Depends
from sqlalchemy.orm import Session

from api.dependencies import get_db
from api.models.schemas import CalibrationSummary
from core.scoring.composite import DEFAULT_WEIGHTS

log = logging.getLogger(__name__)
router = APIRouter(prefix="/calibration", tags=["calibration"])

# The C7 panel materialisation hits the DB ~hundreds of times; cache it (the
# underlying indicator history only changes when ingestion runs, ~daily).
_PANEL_TTL = 1800.0
_panel_cache: dict = {"data": None, "ts": 0.0}


def cached_panel(db) -> dict:
    now = time.time()
    if _panel_cache["data"] is not None and now - _panel_cache["ts"] < _PANEL_TTL:
        return _panel_cache["data"]
    from core.calibration.panel import materialize_crisis_panel
    data = materialize_crisis_panel(db)
    _panel_cache.update(data=data, ts=now)
    return data


# Every published metric uses point-in-time scores only. Country-years the
# database cannot reconstruct are left out; nothing is filled in. (An earlier
# stand-in score was computed from the label, which made the AUC 1.0.)
_eval_cache: dict = {}


def live_backtest(db):
    """ROC/AUC over the country-years with a point-in-time composite."""
    from core.calibration.backtest import run_backtest
    return run_backtest(cached_panel(db)["scores"])


def live_evaluation(db, n_boot: int = 2000):
    """Full evaluation harness on point-in-time scores, or None if too few.
    Cached per panel build and n_boot (the bootstrap is expensive)."""
    from core.calibration.evaluation import run_evaluation
    panel = cached_panel(db)
    key = (id(panel), n_boot)
    if key not in _eval_cache:
        _eval_cache.clear()
        _eval_cache[key] = run_evaluation(db_scores=panel["scores"], n_boot=n_boot)
    return _eval_cache[key]


@router.get("/summary", response_model=CalibrationSummary)
async def calibration_summary(db: Session = Depends(get_db)) -> CalibrationSummary:
    """
    Published methodology and calibration summary with the point-in-time AUC.
    """
    try:
        result = live_backtest(db)
        auc_note = (
            f"Point-in-time backtest AUC={result.auc:.3f} on {result.n_events} of "
            f"{result.n_dataset} country-years ({result.n_crises} crises); read the "
            f"interval at /calibration/evaluation." if result.auc is not None else result.note
        )
    except Exception as exc:
        log.warning("backtest failed: %s", exc)
        auc_note = "Backtest unavailable."

    return CalibrationSummary(
        description=(
            "VisibleHand scores countries 0-100 by blending four sub-scorers. "
            "Economic (robust MAD/Theil-Sen normalisation, 10 indicators from "
            "World Bank WDI, IMF WEO, BIS, ILO, IMF FSI). Political (Hawkes "
            "process on GDELT/ACLED events, contagion network, ACLED taxonomy). "
            "with 5-aspect breakdowns). Governance (live World Bank WGI six "
            "dimensions plus V-Dem, WJP, TI CPI, Freedom House, cross-sectional "
            "normalisation). Sovereign bond spreads (FRED OECD 10Y vs US) and IMF "
            "WEO projections are also ingested. "
            + auc_note
        ),
        methodology_version="0.3.0",
        component_weights=DEFAULT_WEIGHTS,
        note=(
            "Calibration preprint in preparation. Target: SSRN Q4 2026. "
            "Full ROC curves and calibration plots at /calibration/roc."
        ),
    )


@router.get("/roc")
async def calibration_roc(
    include_curve: bool = Query(False, description="Include full ROC/PR curve arrays"),
    db: Session = Depends(get_db),
) -> dict:
    """
    ROC-AUC of the point-in-time composite against the labelled crisis
    country-years it can reconstruct. Set include_curve=true for the curve arrays.
    """
    try:
        result = live_backtest(db)
        response: dict = {
            "status": result.status,
            "n_dataset": result.n_dataset,
            "auc": result.auc,
            "brier_score": result.brier_score,
            "pr_auc": result.pr_auc,
            "n_events": result.n_events,
            "n_crises": result.n_crises,
            "by_crisis_type": result.by_crisis_type,
            "note": result.note,
            "dataset_note": (
                "Hand-curated crisis labels (2000-2023): 79 crisis entries in 67 "
                "country-years plus 20 stable controls, scored once per country-year. "
                "Known label issues: docs/research/label_audit.md. Calm years are "
                "hand-picked controls, so AUC is optimistic until the full "
                "country-year panel replaces them."
            ),
        }
        if include_curve:
            response["roc_curve"] = result.roc_curve
            response["pr_curve"] = result.pr_curve
        return response

    except Exception as exc:
        log.exception("calibration/roc failed")
        return {
            "status": "error",
            "message": str(exc),
        }


@router.get("/evaluation")
async def calibration_evaluation(
    n_boot: int = Query(2000, ge=200, le=5000,
                        description="Bootstrap replicates for the AUC/AP confidence intervals."),
    source: str = Query("live", pattern="^(heuristic|live)$",
                        description="'live' = point-in-time DB composite scores (C7 panel). "
                                    "'heuristic' has been removed: it scored the label."),
    db: Session = Depends(get_db),
) -> dict:
    """
    Rigorous evaluation harness (Tier-0): the headline AUC/AP **with bootstrap
    confidence intervals**, no-skill **baselines**, a look-ahead-free **temporal
    (walk-forward) calibration CV**, and the **Murphy/Brier decomposition** into
    reliability / resolution / uncertainty.

    It materialises the C7 point-in-time crisis panel, reconstructing what
    VisibleHand would have scored at the start of each crisis year from data known
    beforehand, and evaluates only the country-years it can reconstruct.
    """
    if source == "heuristic":
        return {"status": "removed",
                "message": ("The heuristic source was removed: its scores were computed from "
                            "the crisis label, so its AUC measured the label, not the model. "
                            "Use source=live.")}
    try:
        panel = cached_panel(db)
        rep = live_evaluation(db, n_boot)
        if rep is None:
            c = panel["coverage"]
            return {"status": "insufficient", "panel_coverage": c,
                    "message": (f"Only {c['live']} of {c['n_events']} country-years have a "
                                "point-in-time score; too few to evaluate.")}
        out = dict(rep.__dict__)
        out["status"] = "available"
        out["panel_coverage"] = panel["coverage"]
        return out
    except Exception as exc:
        log.exception("calibration/evaluation failed")
        return {"status": "error", "message": str(exc)}


@router.get("/hazard-model")
async def calibration_hazard_model(
    l2: float = Query(1.0, ge=0.0, le=100.0, description="L2 shrinkage strength."),
    monotone: bool = Query(True, description="Constrain every coefficient ≥ 0 (risk-increasing)."),
    db: Session = Depends(get_db),
) -> dict:
    """
    Discrete-time logistic hazard model (Shumway 2001) trained on the C7
    point-in-time panel: P(crisis within 12 months) from the four sub-scores,
    with monotonic (coefficient ≥ 0) constraints + L2. Returns the glass-box
    coefficients, in-sample AUC/Brier, and honest training coverage. Does not
    change the published composite — it's an opt-in early-warning probability.
    """
    try:
        from core.calibration.hazard_model import train_from_panel
        return train_from_panel(panel=cached_panel(db), l2=l2, monotone=monotone)
    except Exception as exc:
        log.exception("calibration/hazard-model failed")
        return {"status": "error", "message": str(exc)}


@router.get("/panel")
async def calibration_panel(db: Session = Depends(get_db)) -> dict:
    """
    C7 point-in-time panel coverage: which crisis events the DB can score for
    real (no look-ahead) vs which are left out, plus the live
    reconstructed scores. The honest denominator behind a `source=live` AUC.
    """
    try:
        panel = cached_panel(db)
        return {"status": "available", "coverage": panel["coverage"]}
    except Exception as exc:
        log.exception("calibration/panel failed")
        return {"status": "error", "message": str(exc)}


@router.get("/baselines")
async def calibration_baselines(db: Session = Depends(get_db)) -> dict:
    """No-skill floors (random, base rate) on the same country-years the model is scored on."""
    try:
        from core.calibration.evaluation import baseline_results
        from core.calibration.evaluation import MIN_ROWS
        rows = cached_panel(db)["coverage"]["live_events"]
        if len(rows) < MIN_ROWS or len({int(e["label"]) for e in rows}) < 2:
            return {"status": "insufficient", "n": len(rows)}
        return {"status": "available", "n": len(rows),
                "baselines": baseline_results([int(e["label"]) for e in rows])}
    except Exception as exc:
        log.exception("calibration/baselines failed")
        return {"status": "error", "message": str(exc)}


@router.get("/dataset")
async def calibration_dataset() -> dict:
    """
    List of crisis events used in calibration (country, year, type, label).
    Useful for researchers who want to verify the dataset or extend it.
    """
    from core.calibration.crisis_dataset import ALL_EVENTS, EVAL_ROWS, get_positive_rate
    return {
        "n_total": len(ALL_EVENTS),
        "n_country_years": len(EVAL_ROWS),
        "note": "Metrics score each country-year once; `events` lists every (country, year, type) entry.",
        "n_crises": sum(e.label for e in ALL_EVENTS),
        "positive_rate": round(get_positive_rate(), 3),
        "crisis_types": list({e.crisis_type for e in ALL_EVENTS}),
        "year_range": [min(e.year for e in ALL_EVENTS), max(e.year for e in ALL_EVENTS)],
        "events": [
            {
                "country": e.country,
                "year": e.year,
                "crisis_type": e.crisis_type,
                "label": e.label,
                "notes": e.notes,
            }
            for e in ALL_EVENTS
        ],
    }

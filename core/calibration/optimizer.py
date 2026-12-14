"""
Component-weight optimisation: switched off.

The previous version ran an Optuna (TPE) search over the four component weights,
but its objective scored a stand-in that was computed from the crisis label and did
not depend on the weights, so every trial returned the same AUC and the "optimised"
weights were arbitrary.

Weights will be fitted on years before a split and tested on later years, once the
point-in-time country-year panel exists (docs/research/visiblehand_validation_fix.md,
phase 4). Until then the published weights are the hand-set DEFAULT_WEIGHTS.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class OptimizationResult:
    best_weights: dict[str, float]
    best_auc: float | None
    n_trials: int
    note: str


def optimise_weights(n_trials: int = 0, db_scores: dict[tuple[str, int], float] | None = None) -> OptimizationResult:
    """Returns the default weights unchanged. See the module docstring."""
    from core.scoring.composite import DEFAULT_WEIGHTS
    return OptimizationResult(
        best_weights=dict(DEFAULT_WEIGHTS),
        best_auc=None,
        n_trials=0,
        note=("Weight optimisation is switched off until the point-in-time country-year panel "
              "exists; the weights are the hand-set defaults."),
    )


if __name__ == "__main__":
    print(optimise_weights().note)

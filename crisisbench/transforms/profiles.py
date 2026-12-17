"""Balanced, finite-alphabet forecast inputs. Standalone sensitivity experiment.

Only public_prompts() goes to the model. The panel and assignment stay local.
See docs/research/numerical_fingerprinting.md for assumptions and estimands.
"""
from __future__ import annotations

import secrets
from collections import Counter
from itertools import product

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata

from crisisbench.labels.schema import CRISIS_TYPES
from crisisbench.prompts.forecast import DEFINITIONS, LABEL_NAMES, SYSTEM

Cell = tuple[str, int]
Grid = tuple[int, int]
DEFAULT = (4, 2)
# Sign orients every variable toward stress. No crisis outcomes enter these indices.
AXES = (
    (("NGDP_RPCH_prev", -1), ("PCPIPCH_prev", 1), ("BCA_NGDPD_prev", -1)),
    (("wgi_stability", -1), ("gdelt_violence", 1)),
)


def centres(grid: Grid = DEFAULT) -> np.ndarray:
    """Fixed prototype ranks, identical in every year, independent of the panel."""
    if len(grid) != 2 or any(type(n) is not int or n < 1 for n in grid):
        raise ValueError("two positive integer grid dimensions required")
    return np.array(list(product(*[(np.arange(n) + .5) / n for n in grid])))


def _rank(x: np.ndarray) -> np.ndarray:
    present = np.isfinite(x)
    result = np.full(len(x), .5)
    if present.any():
        result[present] = (rankdata(x[present], method="average") - .5) / present.sum()
    return result


def stress(rows: list[dict]) -> np.ndarray:
    """Midranks within a single origin. Missing values carry a neutral component rank."""
    axes = []
    for axis in AXES:
        ranks = []
        for field, sign in axis:
            vals = np.array([r[field] for r in rows], dtype=float)
            ranks.append(_rank(sign * vals))
        axes.append(_rank(np.mean(ranks, axis=0)))
    return np.column_stack(axes)


def assign(points: np.ndarray, grid: Grid = DEFAULT) -> np.ndarray:
    """Minimise total squared rank distortion with identical capacities."""
    points = np.asarray(points, dtype=float)
    prototypes = centres(grid)
    k = len(prototypes)
    if (points.ndim != 2 or points.shape[1] != 2 or not len(points)
            or not np.all((0 <= points) & (points <= 1))):
        raise ValueError("expected finite pairs of ranks in [0,1]")
    if k < 1 or len(points) % k:
        raise ValueError("profile count must divide the number of countries")
    slots = np.repeat(np.arange(k), len(points) // k)
    cost = ((points[:, None] - prototypes[slots])**2).sum(axis=2)
    rows, cols = linear_sum_assignment(cost)
    return slots[cols[np.argsort(rows)]]


def encode(macro: dict[Cell, dict], grid: Grid = DEFAULT):
    """Private, dated join. Returns assignment and continuous ranks for local diagnostics."""
    if not macro:
        raise ValueError("empty panel")
    countries = sorted({c for c, _ in macro})
    years = sorted({t for _, t in macro})
    if len(macro) != len(countries)*len(years):
        raise ValueError("use a complete rectangle before label or buffer filtering")
    mapping, ranks = {}, {}
    for year in years:
        keys = [(c, year) for c in countries]
        x = stress([macro[key] for key in keys])
        for key, code, point in zip(keys, assign(x, grid), x, strict=True):
            mapping[key] = int(code)
            ranks[key] = point
    return mapping, ranks


def public_prompts(grid: Grid = DEFAULT) -> tuple[str, ...]:
    """Generate the entire query batch without loading a single dossier or case ID."""
    definitions = "\n".join(f"- {t} ({LABEL_NAMES[t]}): {DEFINITIONS[t]}" for t in CRISIS_TYPES)
    return tuple(
        f"{SYSTEM}\nForecast a randomly selected country over the coming calendar year. "
        "Only a coarse profile is available. The numbers are prototype percentiles among "
        "countries at the same origin. Higher ranks mean more stress.\n"
        f"Economic stress (weak growth, inflation, external deficit): {100*a:.6g} out of 100.\n"
        f"Political stress (low stability, violence in news): {100*b:.6g} out of 100.\n"
        f"{definitions}\nReturn one JSON object with the six event keys above and probabilities "
        "between 0 and 1. Estimate new onsets only."
        for a, b in centres(grid)
    )


def expand(mapping: dict[Cell, int], forecasts: list[dict], grid: Grid = DEFAULT) -> dict:
    """Reuse one fixed response per profile. No retries or predictions by individual case."""
    k = len(centres(grid))
    if (not mapping or len(forecasts) != k or set(mapping.values()) != set(range(k))
            or any(type(j) is not int for j in mapping.values())):
        raise ValueError("incomplete or invalid profile set")
    if any(not isinstance(f, dict) or set(f) != set(CRISIS_TYPES) or any(type(p) not in (int, float)
                                             or not 0 <= p <= 1 for p in f.values())
           for f in forecasts):
        raise ValueError("expected all six probabilities for every profile")
    return {(*key, t): forecasts[j][t] for key, j in mapping.items() for t in CRISIS_TYPES}


def _check_channel(k: int, odds: int):
    if type(k) is not int or k < 1 or type(odds) is not int or odds < 1:
        raise ValueError("positive integer profile count and odds required")


def channel_matrix(k: int, odds: int | None = None) -> np.ndarray:
    """Rows are assigned profiles, columns are disclosed profiles."""
    _check_channel(k, 1 if odds is None else odds)
    if odds is None:
        return np.eye(k)
    den = odds+k-1
    matrix = np.full((k,k), 1/den)
    if k > 1 and matrix[0,0] == 0:
        raise ValueError("odds too large to represent without losing support")
    np.fill_diagonal(matrix, odds/den)
    return matrix


def randomise(code: int, k: int, odds: int) -> int:
    """Optional one-shot local randomised response. Cache the draw for repeated uses."""
    _check_channel(k, odds)
    if type(code) is not int or not 0 <= code < k:
        raise ValueError("invalid code")
    draw = secrets.randbelow(odds + k - 1)
    return code if draw >= k else draw


def audit(mapping: dict[Cell, int], grid: Grid = DEFAULT, odds: int | None = None) -> dict:
    """Bayes guessing risk under the uniform prior on supplied cells, including subsets."""
    k = len(centres(grid))
    if not mapping or any(type(j) is not int or not 0 <= j < k for j in mapping.values()):
        raise ValueError("invalid case map")
    channel = channel_matrix(k, odds)
    counts = Counter(mapping.values())
    pk = np.array([counts[j] for j in range(k)])
    observed = pk @ channel
    out = {"cases": len(mapping), "min_class": int(min(counts.values()))}
    for target, key in (("country", lambda c: c[0]), ("year", lambda c: c[1]),
                        ("pair", lambda c: c)):
        labels = {v: i for i, v in enumerate(sorted(set(map(key, mapping))))}
        table = np.zeros((len(labels), k))
        for cell, j in mapping.items():
            table[labels[key(cell)], j] += 1
        top = (table @ channel).max(axis=0)
        valid = observed > 0
        out[target] = {"prior": float(table.sum(axis=1).max()/len(mapping)),
                       "best_accuracy": float(top.sum()/len(mapping)),
                       "max_posterior": float((top[valid] / observed[valid]).max())}
    return out

"""Item 20: baselines use only what was known on 1 January and beat chance where they should."""

import numpy as np
import pytest

from crisisbench.analysis import baselines as b
from crisisbench.labels.schema import CRISIS_TYPES

ISO = ["AA", "BB", "CC", "DD", "EE", "FF", "GG", "HH"]


def _world(seed=0):
    rng = np.random.default_rng(seed)
    labels, macro = {}, {}
    risk = {c: rng.normal(0, 1) for c in ISO}
    for c in ISO:
        for yr in range(2000, 2026):
            x = rng.normal(0, 1)
            macro[c, yr] = {"NGDP_RPCH_prev": x, "wgi_mean": None if rng.random() < 0.1 else risk[c]}
            for t in CRISIS_TYPES:
                labels[c, yr, t] = int(rng.random() < 1 / (1 + np.exp(-(-2.5 - 1.2 * x + 0.8 * risk[c]))))
    return labels, macro


def test_history_uses_earlier_years_only():
    labels = {("AA", y, "coup"): int(y == 2010) for y in range(2000, 2026)}
    h = b.history_features(labels)
    assert h["AA", 2010, "coup"]["hist_t1"] == 0 and h["AA", 2011, "coup"]["hist_t1"] == 1
    assert h["AA", 2012, "coup"]["hist_t23"] == 1 and h["AA", 2014, "coup"]["hist_t23"] == 0
    assert h["AA", 2010, "coup"]["hist_log_since"] > h["AA", 2013, "coup"]["hist_log_since"]
    assert h["AA", 2011, "coup"]["wave_t1"] == 1.0


def test_logit_has_no_lookahead_and_learns():
    labels, macro = _world()
    f = b.expanding_logit(labels, macro)
    k = ("CC", 2015, "default")
    flipped = {**labels, **{(c, 2015, t): 1 - labels[c, 2015, t] for c in ISO for t in CRISIS_TYPES}}
    assert b.expanding_logit(flipped, macro)[k] == pytest.approx(f[k])
    from crisisbench.analysis.scoring import auc
    late = [x for x in labels if x[1] >= 2010]
    assert auc([f[x] for x in late], [labels[x] for x in late]) > 0.7


def test_missing_values_are_handled():
    labels, macro = _world(1)
    for k in macro:
        macro[k]["NGDP_RPCH_prev"] = None if k[1] < 2008 else macro[k]["NGDP_RPCH_prev"]
    f = b.expanding_logit(labels, macro)
    assert all(np.isfinite(list(f.values()))) and len(f) == len(labels)


def test_stack_combines_and_has_no_lookahead():
    labels, macro = _world(2)
    tab = b.expanding_logit(labels, macro)
    rng = np.random.default_rng(3)
    llm = {k: float(np.clip(0.03 + 0.4 * v + rng.normal(0, 0.05), 0.01, 0.99)) for k, v in labels.items()}
    s = b.stack(llm, tab, labels)
    k = ("DD", 2020, "coup")
    flipped = {**labels, k: 1 - labels[k]}
    assert b.stack(llm, tab, flipped)[k] == pytest.approx(s[k])
    from crisisbench.analysis.scoring import log_score
    late = [x for x in labels if x[1] >= 2010]
    y = [labels[x] for x in late]
    assert log_score([s[x] for x in late], y) > log_score([tab[x] for x in late], y)


def test_boosting_is_optional():
    labels, macro = _world(4)
    f = b.expanding_boosting(labels, macro)
    try:
        import sklearn  # noqa: F401
        assert f is not None and len(f) == len(labels)
    except ImportError:
        assert f is None

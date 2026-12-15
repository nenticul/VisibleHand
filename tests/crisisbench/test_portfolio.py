"""Cross-check analytical contracts independently of the paper generator."""
import hashlib
import itertools
import json

import numpy as np
import pytest
from scipy.stats import binom

from crisisbench.analysis import audit, baselines, portfolio, scoring, twins
from crisisbench import OUT_DIR


def test_separate_interventions_can_be_essential():
    b = [[0.,0.], [.01,.01]]
    v = np.eye(2)
    for j in (0,1):
        assert portfolio.design(np.array(b)[:,[j]], v[:,[j]])["slope"] == 0.
    r = portfolio.design(b,v)
    assert r["width"] == pytest.approx(.02)
    assert r["slope"] == pytest.approx(2.5)
    assert r["mixture"] == pytest.approx([.5,.5])
    assert r["contrast"] == pytest.approx([1.,1.])


def test_contrast_cancels_legitimate_information():
    b = [[0.,0.],[.02,.02]]
    v = [[1.,0.]]
    opt = portfolio.design(b,v)
    assert opt["contrast"] == pytest.approx([1.,-1.])
    assert opt["slope"] == pytest.approx(20.)
    assert portfolio.design(b,v,.001)["width"] == pytest.approx(.004)
    assert portfolio.distance(b, [.011,.009]) == pytest.approx(.001)


def test_convex_mixture_can_be_invisible():
    opt = portfolio.design([[0.,0.]], [[1.,2.],[-.5,-1.]])
    assert opt["width"] is None
    assert opt["slope"] == 0
    assert opt["mixture"] == pytest.approx([1/3,2/3])


def test_scalar_and_vector_agree():
    for a in (.1,.5,1.):
        out = portfolio.design([[-.1],[.2]], [[a],[2*a]], radius=.01)
        assert out["slope"] == pytest.approx(audit.offset_frontier(.32,.05,a))
    for n in (1,9,50):
        t = portfolio.threshold(n,1.,.07,.07,.45,.2)
        assert t["slope"] == pytest.approx(audit.optimal_audit(n,1.,.07,.45,alpha=.2).slope)


@pytest.mark.parametrize("n,alpha", [(1,.01),(3,.8),(22,.05),(120,.3)])
def test_threshold_holds_over_offset_and_deviation(n,alpha):
    t = portfolio.threshold(n,1.,-.12,.15,.6,alpha)
    k, r = t["threshold"], t["tie"]
    def power(x):
        p = .5+x/2
        return binom.sf(k,n,p)+r*binom.pmf(k,n,p)
    b = np.linspace(-.12,.15,41)[:,None]
    x = np.linspace(1e-5,.6,201)
    assert power(b).max() <= alpha+1e-10
    assert np.min((power(b+x)-power(b))/x) >= t["slope"]-1e-8
    assert t["slope"] <= portfolio.directional_upper(n,1.,[0.],[1.],.6,alpha)+1e-9
    assert t["slope"] <= audit.offset_frontier(.27,.6,alpha=alpha)+1e-9


def test_support_and_path_against_random_polytopes():
    rng = np.random.default_rng(42)
    for _ in range(20):
        b = rng.normal(0,.01,(6,3))
        v = rng.uniform(.05,1.,(4,3))
        small = portfolio.design(b,v)
        big = portfolio.design(b,v,.005)
        assert small["slope"] >= big["slope"]-1e-9
        q = np.array(small["contrast"])
        assert min(v @ q) == pytest.approx(1.)
        assert np.ptp(b @ q) == pytest.approx(small["path_width"],abs=1e-9)
        m = np.asarray(small["mixture"])
        assert (m @ v) @ q == pytest.approx(1.)
        limit = (abs(q.sum()) + abs(q).sum())/2
        assert max(abs((np.array(p[1:])-p[0]) @ q)
                   for p in itertools.product((0.,1.), repeat=4)) == pytest.approx(limit)
        direction = v.mean(axis=0)
        s = (1-portfolio.span(b[0]))/portfolio.span(direction)
        assert max(portfolio.span(b[0]+a*direction) for a in (s,-s)) <= 1+1e-12


def test_controlled_injection_recovers_channels():
    p = np.array([[.4,.3,.2,.1],[.05,.1,.25,.3]])
    y = np.array([1,0])
    result = twins.twins(p,y)
    assert result["max_error"] < 1e-12
    memory = np.array([[.2,0],[0,.01]])
    q = twins.inject(p,y,memory)
    gains = scoring.loss(p,y[:,None])-scoring.loss(q,y[:,None])
    np.testing.assert_allclose(gains, [[.2,0,.2,0],[.01,.01,0,0]],atol=1e-12)
    with pytest.raises(ValueError):
        twins.inject(p,y,memory*100)


def test_rank_reversal_matches_enumeration():
    keys = [("AR",yr,"default") for yr in range(2005,2010)]
    labels = dict(zip(keys,[1,0,0,1,1]))
    ref = dict.fromkeys(keys,.1)
    challenger = dict.fromkeys(keys,.55)
    cov = dict.fromkeys([k[:2] for k in keys],1.)
    r = twins.ranking(keys,labels,ref,challenger,cov)
    def loss(f):
        return sum(scoring.loss([f[k] for k in keys],[labels[k] for k in keys]))
    k = min(i for i in range(len(keys)+1) for subset in itertools.combinations(keys,i)
            if loss({**ref, **{u:labels[u] for u in subset}}) < loss(challenger))
    assert r["oracle"] == k
    assert r["uniform"] == r["news"]
    assert twins._cross(np.array([1.,1.]),1.) == 2
    assert twins._cross(np.array([1.,1.]),2.) is None


def test_validation():
    with pytest.raises(ValueError):
        portfolio.design([[0,1]], [[.2]])
    with pytest.raises(ValueError):
        portfolio.threshold(10,1.,0.,.99)
    with pytest.raises(ValueError):
        portfolio.design([[np.nan]], [[.2]])
    with pytest.raises(ValueError):
        portfolio.distance([[0]], [1,2])
    with pytest.raises(ValueError):
        portfolio.directional_upper(5,1.,[1.],[.2])


def test_label_embargo_applies_to_fit_prior_and_wave():
    labels = {(c,y,"coup"): int(y in (2002,2007) and c=="AR")
              for c in ("AR","PE") for y in range(2000,2013)}
    macro = {k[:2]: {"news": k[1] % 3} for k in labels}
    changed = {**labels, ("AR",2008,"coup"): 1, ("PE",2009,"coup"): 1}
    def values(y):
        k = ("AR",2010,"coup")
        h = baselines.history_features(y, delay=2)[k]
        assert h["hist_t1"] == 1 and h["wave_t1"] == .5
        ref = scoring.references(y, delay=2)["country"][k]
        assert ref == pytest.approx((2+5*2/16)/(8+5))
        return baselines.expanding_logit(y,macro,delay=2)[k]
    assert values(labels) == pytest.approx(values(changed))
    for fn in (scoring.references, baselines.history_features):
        with pytest.raises(ValueError):
            fn(labels, delay=-1)


def test_historical_exhibits_and_main_claims(tmp_path):
    """Make silent drift in the numbers quoted in the manuscript a test failure."""
    from crisisbench.analysis.paper import DEST, tables
    r = json.loads((DEST/"results.json").read_text(encoding="utf-8"))
    assert not r["synthetic"]
    assert r["labels_sha256"] == hashlib.sha256((OUT_DIR/"labels.csv").read_bytes()).hexdigest()
    full = r["rankings"]["Full"]
    assert [full[k] for k in ("n","onsets","oracle","events","news","uniform")] == [9747,142,7,11,795,622]
    assert r["stress"]["gain_before"] < full["deficit"] < r["stress"]["gain_at"]
    assert [x["oracle"] for x in r["refits"]] == [7,7,7,7,6,5,5]
    cal = r["calibration"]
    assert max(x["max_error"] for x in cal["honest"]+[cal["transfer"]]) < 1e-12
    cases = {s["menu"]:s for s in cal["menus"] if s["radius"] == 0}
    assert cases["Both"]["finite_lower"] > cases["Separate"]["finite_upper"]
    assert .01418 <= cases["All"]["finite_lower"] <= cases["All"]["finite_upper"] <= .01475
    assert .19625 < cases["All"]["limit_weight"] < .19635
    tree = cal["transfer"]["projected"]
    assert tree["All"]["value"] > tree["All"]["max"]
    assert tree["Both"]["min"] <= tree["Both"]["value"] <= tree["Both"]["max"]
    tables(r,tmp_path)
    assert {p.name for p in tmp_path.glob("*.tex")} == {p.name for p in DEST.glob("*.tex")}
    for path in tmp_path.glob("*.tex"):
        assert path.read_text(encoding="utf-8") == (DEST/path.name).read_text(encoding="utf-8")

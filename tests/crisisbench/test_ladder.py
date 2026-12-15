"""Known annual designs to exercise support guards and signed weight diagnostics."""
import numpy as np
import pytest

from crisisbench.analysis import identification as ident, ladder, recall, scoring


def test_short_late_step_is_not_moved_to_an_earlier_date():
    t = np.arange(2000,2026)
    for cut in (2023,2024):
        r = recall.step_fit(t,t<=cut,np.ones(len(t)))
        assert r["cutoff"] is None and r["unsupported_break"] == cut
    r = recall.step_fit(t,t<=2022,np.ones(len(t)))
    assert r["cutoff"] == 2022 and r["scan_p_gaussian"] == pytest.approx(0.)
    with pytest.raises(ValueError):
        recall.step_fit([1,1],[1.,0.],[1,1])


def test_exposure_weights_and_counterexample():
    years = np.arange(2000,2026)
    cuts = [2017,2019,2020,2021,2022]
    w = ladder.contrasts(years,np.linspace(1.,2.,len(years)),cuts)
    for kind in ("paired","pooled"):
        k = w[kind]
        np.testing.assert_allclose(k.sum(axis=0),0.,atol=1e-10)
        np.testing.assert_allclose(k.sum(axis=1),0.,atol=1e-10)
        np.testing.assert_allclose(k @ years,0.,atol=1e-9)
        assert np.sum(k*w["exposed"]) == pytest.approx(1.)
    gains = .01*w["exposed"]*(w["pooled"] < 0)
    d = ladder.describe(w,-.5+gains)
    assert d["pooled"]["estimate"] == pytest.approx(-.01*d["pooled"]["negative_mass"])
    assert d["pooled"]["estimate"] < 0 and d["paired"]["estimate"] >= -1e-12
    assert d["paired"]["negative_mass"] == 0
    assert ladder.contrasts(years,np.ones(len(years)),[2023,2024])["paired"] is None


def example():
    labels = {(c,y,"coup"):int(c=="AR") for y in range(2000,2026) for c in ("AR","PE","BR","CA")}
    scores, probes, models = {}, {}, []
    for j,cut in enumerate((2016,2020)):
        name = f"model{j}"
        m = ident.ModelData(name,cut)
        scores[name], probes[name] = {}, []
        for (c,t,k),y in labels.items():
            val = -.5 + .01*j + .002*j*(t-2010) + .05*(t<=cut)
            scores[name][c,t,k] = val
            p = np.exp(val)
            m.raw[f"{c}-{t}-01-01"] = {k:p if y else 1-p}
            probes[name].append(dict(iso2=c,year=t,type=k,y=y,p=.1+.4*y*(t<=cut),p0=.1,q=.1,q0=.1))
        models.append(m)
    return labels,scores,probes,models


def test_joint_resampling_preserves_failures_and_point():
    labels,scores,probes,models = example()
    out = ladder.resample_breaks(scores,probes,labels,draws=80)
    assert out["available"] and out["cutoffs"] == [2016,2020]
    assert out["point"] == pytest.approx({"pooled":.05, "paired":.05})
    assert 0 < out["pooled"]["valid"] < 76 and out["pooled"]["diagnostic_sd"] is None
    d = ident.ladder_estimate(models,labels)["weight_diagnostics"]
    assert d["pooled"]["estimate"] == pytest.approx(.05)
    assert d["paired"]["estimate"] == pytest.approx(.05)
    probes["model0"].clear()
    assert not ladder.resample_breaks(scores,probes,labels,draws=10)["available"]


def test_stress_keeps_all_panels_and_dates():
    labels = scoring.load_labels()
    out = ladder.stress(labels,simulations=20)
    for row in out["probe"]:
        assert sum(row[k] for k in ("exact","other","edge","none")) == 20
        assert row["strict_exact"] <= row["exact"] and row["strict_other"] <= row["other"]
        if row["cut"] in (2023,2024):
            assert row["exact"] == 0
    assert out["designs"]["Interior"]["pooled"]["negative_mass"] == pytest.approx(.2856,abs=.0001)
    assert not out["designs"]["Late"]["paired"]["available"]

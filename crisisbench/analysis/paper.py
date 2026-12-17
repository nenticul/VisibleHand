"""Reproduce the EC tables and figure. No network or weight downloads.

python -m crisisbench.analysis.paper --fake   # isolated synthetic rehearsal
python -m crisisbench.analysis.paper          # current labels, refit baselines
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from crisisbench import OUT_DIR, REPO_ROOT
from crisisbench.analysis import audit, baselines, identification as ident, ladder, mechanism, scoring, twins
from crisisbench.labels.schema import CRISIS_TYPES
from crisisbench.run import runner
from crisisbench.run.backends import FakeBackend
from crisisbench.universe import BY_ISO2, COUNTRIES

DEST = REPO_ROOT / "docs" / "research" / "ec27" / "generated"


def rehearsal(folder: Path, boot: int):
    """Use actual request, shard, parser and join code. Never touch the real labels."""
    from scripts.research import identification_simulation as sim
    rng = np.random.default_rng(180)
    labels, coverage, models, _ = sim.world(rng, n=10)
    codes = dict(zip(sim.codes(10), (c.iso2 for c in COUNTRIES)))
    labels = {(codes[c], y, t): x for (c, y, t), x in labels.items()}
    coverage = {(codes[c], y): x for (c, y), x in coverage.items()}
    macro = {k: {"signal": rng.normal(), "wgi_mean": rng.normal()} for k in coverage}
    loaded = []
    for name, m in models.items():
        cfg = {**runner.load_config("fake"), "name": name}
        for cond in ("raw", "tables_named", "neutered", "transplant", "self_identify", "identify_neutered", "recall_retro"):
            if name != "main" and cond != "raw":
                continue
            rows = []
            source = m.transplant if cond == "transplant" else m.raw
            for key in source:
                ev = key.split("@")[0]
                iso, year = codes[ev[:2]], int(ev[3:7])
                case = iso + ev[2:] + ("@" + codes[key[-2:]] if "@" in key else "")
                for sample in range(10 if cond == "self_identify" else 1):
                    probe = {"iso2": iso, "year": year, "placebo": year == 2000, "true_iso2": iso,
                             "evidence_id": case, "sample": sample}
                    text = None
                    if cond in ("self_identify", "identify_neutered"):
                        r = (m.self_id[ev]["rho_a" if sample < 5 else "rho_b"]
                             if cond == "self_identify" else m.reident[ev])
                        text = {"country": BY_ISO2[iso if sample % 5 < round(5*r) else "ZA"].name}
                    elif cond != "recall_retro":
                        text = getattr(m, cond)[key]
                    rows.append({"id": f"{case}|{cond}|{sample}", "condition": cond, "case_id": case,
                                 "stated_date": ev[3:], "arm": "plain", "probe": probe, "evidence_iso2": iso,
                                 "sha256": "synthetic", "fixture": text})
            path = folder / f"{cond}.jsonl"
            path.write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf-8")
            runner.run(path, cfg, FixtureBackend(), folder, log=lambda _: None)
        loaded.append(ident.load_model(name, folder/name, folder, m.cutoff, labels))
    main = next(m for m in loaded if m.name == "main")
    report = ident.identify(main, labels, coverage, loaded, B=boot, seed=18)
    rehearsal.loaded, rehearsal.coverage = loaded, coverage      # for the production-stage test
    return labels, macro, main, report


class FixtureBackend(FakeBackend):
    name = "synthetic-fixture"

    def generate(self, requests, config):
        out = super().generate(requests, config)
        for o, r in zip(out, requests, strict=True):
            if r["fixture"] is not None:
                o["text"] = json.dumps(r["fixture"])
        return out


def evaluate(labels, macro, model=None):
    """Score only the reporting window. Preserve earlier labels for training and buffers."""
    forecasts = baselines.all_baselines(labels, macro)
    stripped = {k: {n: v for n, v in d.items() if not n.startswith("wgi_")} for k, d in macro.items()}
    forecasts["No WGI"] = baselines.expanding_logit(labels, stripped)
    forecasts["No WGI or history"] = baselines.expanding_logit(labels, stripped, history=False)
    if model:
        raw = {(*ident._cell(ev), t): p for ev, row in model.raw.items() for t, p in row.items()}
        forecasts["Model"] = raw
        forecasts["Fixed pool"] = scoring.pool([raw, forecasts["logit"]])
    scored = {n: {k: p for k, p in f.items() if k[1] >= 2005} for n, f in forecasts.items()}
    stats = {}
    for n, f in scored.items():
        if not f:
            raise ValueError(f"{n}: no forecasts in the evaluation window")
        groups = scoring.evaluate(f, labels, corp_bands=0)["groups"]
        stats[n] = {"groups": groups, "vs_country": scoring.compare(f, scored["country"], labels),
                    "vs_logit": scoring.compare(f, scored["logit"], labels)}
    ref, logit = scored["country"], scored["logit"]
    keys = sorted(set(scoring.targets(labels)) & set(ref) & set(logit))
    # Oracle stress test. What is the smallest number of post-hoc corrections
    # needed to reverse this ranking, leaving all other forecasts unchanged?
    y = [labels[k] for k in keys]
    room = scoring.loss([ref[k] for k in keys], y) + math.log1p(-scoring.EPS)
    deficit = stats["logit"]["vs_country"]["mean_gain"] * len(keys)
    gains = np.cumsum(np.sort(room)[::-1])
    flips = int(np.searchsorted(gains, deficit, side="right") + 1) if deficit >= 0 else 0
    experiments = {}
    if model is None:
        experiments["calibration"] = twins.calibration(labels, stripped, keys)
        experiments["rankings"] = twins.stress(labels, macro, scored, keys)
        experiments["refits"] = twins.refits(labels, macro, stripped)
        experiments["ladder_stress"] = ladder.stress(labels)
        experiments["ladder_stress_two_year"] = ladder.stress(labels, min_segment=2)
        assert experiments["rankings"]["Full"]["oracle"] == flips
    return {**experiments, "scores": stats, "labelled": len(labels), "onsets": sum(labels.values()),
            "targets": len(scoring.targets(labels)), "target_onsets": sum(scoring.targets(labels).values()),
            "by_type": {t: [len(a), sum(a)] for t in CRISIS_TYPES
                        if (a := [y for k,y in labels.items() if k[2] == t])},
            "stress": {"deficit": deficit, "cells_to_beat_logit": flips if flips <= len(keys) else None,
                       "uniform_gain": float(room.mean()*flips) if flips <= len(keys) else None,
                       "gain_before": float(gains[flips-2]) if 1 < flips <= len(keys) else 0.,
                       "gain_at": float(gains[flips-1]) if 0 < flips <= len(keys) else None},
            "var_b": mechanism.mean_score_var(logit, labels),
            "var_f_proxy": mechanism.forward_var(mechanism.score_by_year(logit, labels), 2)}


def tables(rep, dest):
    synthetic = rep["synthetic"]
    def write(name, lines):
        header = [r"\textbf{Synthetic rehearsal}\par"] if synthetic else []
        (dest / (name+".tex")).write_text("\n".join(header + lines)+"\n", encoding="utf-8", newline="\n")

    scores = rep["scores"]
    if "calibration" in rep:
        cal = rep["calibration"]
        rows = [r"\begin{tabular}{rrrrr}\toprule",
                r"Penalty & Drop history & Drop WEO & Drop both & Common room \\\midrule"]
        for r in cal["honest"]:
            rows.append(f"{r['penalty']:g} & " + " & ".join(
                f"{x:.6f}" for x in [*r["gaps"], r["headroom"]]) + r" \\")
        tree = cal["transfer"]
        rows.append(r"\midrule Trees & " + " & ".join(
            f"{x:.6f}" for x in [*tree["gaps"], tree["headroom"]]) + r" \\")
        write("controls", rows+[r"\bottomrule\end{tabular}"])
        rows = [r"\begin{tabular}{lrrrrrr}\toprule",
                r"Menu & $R$ & $L_q$ & Direct & Finite bounds & Limit & Padded limit \\\midrule"]
        for row in cal["menus"]:
            if row["radius"] != 0:
                continue
            padded = next(x for x in cal["menus"] if x["menu"] == row["menu"] and x["radius"] == .002)
            w = f"{row['width']:.6f}" if row["contrast"] is not None else r"$\infty$"
            bound = f"{row['bound']:.2f}" if "bound" in row else "--"
            lower = math.floor(row["finite_lower"]*1e5)/1000
            upper = math.ceil(row["finite_upper"]*1e5)/1000
            bracket = f"[{lower:.3f}, {upper:.3f}]"
            rows.append(f"{row['menu']} & {w} & {bound} & {100*row['finite_weight']:.2f} & "
                        f"{bracket} & {100*row['limit_weight']:.2f} & {100*padded['limit_weight']:.2f}" + r" \\")
        write("menus", rows+[r"\bottomrule\end{tabular}"])
        # A zero baseline, common scale and printed endpoints make even the
        # narrow finite-sample intervals legible in the conference summary.
        unpadded = {s["menu"]: s for s in cal["menus"] if s["radius"] == 0}
        names = {"History": "Drop history only", "WEO": "Drop WEO only",
                 "Separate": "Two separate omissions", "Both": "One joint omission",
                 "All": "All three observations"}
        unit = 186 / max(1e-12, max(x["finite_upper"] for x in unpadded.values()))
        bars = [r"\setlength{\unitlength}{1pt}\begin{picture}(420,99)",
                r"\put(0,89){\textbf{Interventions}}",
                r"\put(116,89){\textbf{Maximum backtest weight}}",
                r"\put(313,89){\textbf{Bounds (\%)}}",
                r"\put(113,7){\color{black!55}\rule{0.5pt}{76pt}}"]
        for i, (key, label) in enumerate(names.items()):
            row = unpadded[key]
            low, high = row["finite_lower"], row["finite_upper"]
            y = 73 - 16*i
            bounds = (f"{math.floor(low*1e5)/1000:.3f}--{math.ceil(high*1e5)/1000:.3f}"
                      if high else "0")
            bars += [rf"\put(0,{y}){{{label}}}", rf"\put(313,{y}){{{bounds}}}",
                     rf"\put(116,{y}){{\color{{black!6}}\rule{{186pt}}{{7pt}}}}"]
            if high:
                bars += [rf"\put(116,{y}){{\color{{black!55}}\rule{{{unit*high:.3f}pt}}{{7pt}}}}",
                         rf"\put(116,{y}){{\color{{teal!85!black}}\rule{{{unit*low:.3f}pt}}{{7pt}}}}"]
        write("comparison", bars+[r"\end{picture}"])
        rows = [r"\begin{tabular}{lrrrrrr}\toprule",
                r"Comparison & Cells & Deficit & Oracle & Events & News & Uniform \\\midrule"]
        for name in ("Full","Half pull","Tenth pull","Brier","Legacy","Rule","No currency",
                     "Complete currency","Boost vs logit"):
            row = rep["rankings"][name]
            values = [row[k] for k in ("oracle","events","news","uniform")]
            rows.append(f"{name} & {row['n']:,} & {row['deficit']:.3f} & " +
                        " & ".join("--" if x is None else f"{x:,}" for x in values) + r" \\")
        write("rankings", rows+[r"\bottomrule\end{tabular}"])
        rows = [r"\begin{tabular}{lrrrrr}\toprule",
                r"Refit & Cells & Onsets & Gain & SE & Oracle \\\midrule"]
        for r in rep["refits"]:
            rows.append(f"{r['name']} & {r['n']:,} & {r['events']} & {r['gain']:.5f} & "
                        f"{r['se']:.5f} & {r['oracle']}" + r" \\")
        write("refits", rows+[r"\bottomrule\end{tabular}"])
        simulation = rep["ladder_stress"]
        two = {r["cut"]: r for r in rep["ladder_stress_two_year"]["probe"]}
        rows = [r"\begin{tabular}{lrrrrrrrrrrr}\toprule",
                r"& \multicolumn{6}{c}{Three years per side} & \multicolumn{5}{c}{Two years per side (registered)} \\",
                r"\cmidrule(lr){2-7}\cmidrule(lr){8-12}",
                r"True break & Exact & Wrong & Edge & None & Strict exact & Strict wrong"
                r" & Exact & Wrong & Edge & Strict exact & Strict wrong \\\midrule"]
        for r in simulation["probe"]:
            label = str(r["cut"] or "None")
            rows.append(label+" & "+" & ".join(str(r[k]) for k in (
                "exact","other","edge","none","strict_exact","strict_other")) + " & " +
                " & ".join(str(two[r["cut"]][k]) for k in ("exact","other","edge","strict_exact","strict_other"))
                + r" \\")
        write("breaks", rows+[r"\bottomrule\end{tabular}"])
        rows = [r"\begin{tabular}{llrrrr}\toprule",
                r"Design & Break years & Negative mass & Pooled & Paired & Pairs \\\midrule"]
        for name in ("Interior","Close","Late"):
            row = simulation["designs"][name]
            dates = ", ".join(str(x) for x in row["cutoffs"])
            paired = f"{row['paired']['sensitivity']:.2f}" if row["paired"]["available"] else "--"
            rows.append(f"{name} & {dates} & {row['pooled']['negative_mass']:.3f} & "
                        f"{row['pooled']['sensitivity']:.2f} & {paired} & {row['pairs']}" + r" \\")
        write("weights",rows+[r"\bottomrule\end{tabular}"])
    stress = rep["stress"]
    k = stress["cells_to_beat_logit"]
    lines = [r"\begin{tabular}{lr}\toprule",
             r"Change to the country-history forecast & Total gain in nats\\\midrule"]
    if k:
        lines += [
            f"Correct {k} uniformly selected cells, in expectation & {stress['uniform_gain']:.2f}" + r"\\",
            f"Correct the {k-1} most costly mistakes & {stress['gain_before']:.2f}" + r"\\",
            r"\textbf{Gain required to tie the logit} & \textbf{" + f"{stress['deficit']:.2f}" + r"}\\",
            f"Correct the {k} most costly mistakes & {stress['gain_at']:.2f}" + r"\\"]
    else:
        lines.append(r"Already ahead & 0\\" if k == 0 else r"Strict reversal impossible & --\\")
    write("reversal", lines+[r"\bottomrule\end{tabular}"])
    lines = [r"\begin{tabular}{lrrrrrr}\toprule",
             r"Forecast & Cells & Onsets & Log score & AUC & Gain & SE \\\midrule"]
    for name in ("global","country","logit","boosting","No WGI","No WGI or history","Model","Fixed pool"):
        if name not in scores:
            continue
        s = scores[name]
        b, c = s["groups"]["all"], s["vs_country"]
        lines.append(f"{name[0].upper()+name[1:]} & {b['n']:,} & {b['onsets']} & {b['log_score']:.5f} & "
                     f"{b['auc_within_type']:.3f} & {c['mean_gain']:.5f} & {c['se_twoway']:.5f}" + r" \\")
    write("scores",lines+[r"\bottomrule\end{tabular}"])
    lines = [r"\begin{tabular}{lrrrrr}\toprule",
             r"Type & Labelled & Events & Test events & Logit AUC & Tree AUC \\\midrule"]
    for t in CRISIS_TYPES:
        n,y = rep["by_type"][t]
        a = scores["logit"]["groups"]["type:"+t]
        tree = scores.get("boosting",{}).get("groups",{}).get("type:"+t,{})
        auc = lambda x: f"{x['auc']:.3f}" if "auc" in x else "--"
        label = "IMF programme" if t == "imf_programme" else t.replace('_',' ').capitalize()
        lines.append(f"{label} & {n:,} & {y} & {a.get('onsets',0)} & "
                     f"{auc(a)} & {auc(tree)}" + r" \\")
    write("types",lines+[r"\bottomrule\end{tabular}"])
    lines = [r"\begin{tabular}{rrrrr}\toprule",
             r"Draws & Threshold & Tie probability & Size & Maximum weight \\\midrule"]
    rep["contracts"] = []
    for n in (100,1000,10000,50000,100000):
        a = audit.optimal_audit(n, mechanism.log_bound(), 0., .05)
        rep["contracts"].append(vars(a))
        lines.append(f"{n:,} & {a.threshold:,} & {a.at_threshold:.4f} & {a.size:.4f} & {a.slope*.01:.4f}" + r" \\")
    write("contracts",lines+[r"\bottomrule\end{tabular}"])
    # Width measured in thousandths. Native LaTeX picture, no plotting dependency.
    lines = [r"\setlength{\unitlength}{1pt}\begin{picture}(342,132)(-32,-27)",
             r"\put(0,0){\line(1,0){280}}\put(0,0){\line(0,1){100}}"]
    for i in range(5):
        lines += [rf"\put(-5,{25*i}){{\makebox(0,0)[r]{{{i*.05:.2f}}}}}",
                  rf"\put({70*i},-10){{\makebox(0,0){{{i*.005:.3f}}}}}"]
    for exposed,color in ((1.,"black"),(.5,"teal")):
        for i in range(281):
            y = 5 * audit.offset_frontier(i/14000,.05,exposed)
            lines.append(rf"\put({i},{y:.3f}){{\color{{{color}}}\rule{{1.25pt}}{{1.6pt}}}}")
    write("frontier",lines+[r"\put(140,-24){\makebox(0,0){Width of honest gap interval (nats)}}\end{picture}"])
    if "identification" in rep:
        lines = [r"\begin{tabular}{lrrr}\toprule Design & Estimate & SE & Valid draws \\\midrule"]
        for k,r in rep["identification"]["estimates"].items():
            lines.append(f"{k.replace('_',' ')} & {r['point']:.4f} & {r['se']:.4f} & {r['valid_draws']}" + r" \\")
        write("estimates",lines+[r"\bottomrule\end{tabular}"])


def build(fake=False, boot=20, out=None):
    dest = Path(out or (OUT_DIR/"paper"/"rehearsal" if fake else DEST))
    if fake and dest.resolve() == DEST.resolve():
        raise ValueError("synthetic run cannot replace paper inputs")
    dest.mkdir(parents=True, exist_ok=True)
    if fake:
        with TemporaryDirectory() as d:
            y, macro, model, report = rehearsal(Path(d),boot)
        rep = evaluate(y, macro, model)
        rep["identification"] = report
    else:
        rep = evaluate(scoring.load_labels(),baselines.macro_features())
        rep["labels_sha256"] = hashlib.sha256((OUT_DIR/"labels.csv").read_bytes()).hexdigest()
    rep["synthetic"] = fake
    tables(rep,dest)
    (dest/"results.json").write_text(json.dumps(rep,indent=2,sort_keys=True,allow_nan=False,default=float)+"\n",
                                     encoding="utf-8", newline="\n")
    return rep


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fake",action="store_true")
    args = parser.parse_args()
    result = build(args.fake)
    print("SYNTHETIC" if args.fake else "HISTORICAL BASELINES ONLY",result["labelled"],result["stress"])

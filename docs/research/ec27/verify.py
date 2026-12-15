"""Independent arithmetic checks for the aggregate computational supplement.

Run with Python 3, NumPy and SciPy. This verifier never loads forecasts, author
files or network resources. It uses general linear programming for the finite
converse, and direct least squares for the release weights.
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.stats import binom


def check(ok, claim):
    if not ok:
        raise ValueError(claim)


def close(x,y):
    if not np.allclose(x,y,rtol=1e-7,atol=1e-9):
        raise ValueError(f"{x} disagrees with {y}")


def unrestricted_upper(n, radius, M, alpha):
    # A test vector f assigns a payment to EACH possible count. Require
    # feasibility at a local and a full deviation only. Dropping every other
    # deviation and the threshold restriction gives an independent upper bound.
    k = np.arange(n+1)
    null = binom.pmf(k,n,.5)
    local = null*(2*k-n)/radius
    full = (binom.pmf(k,n,.5+M/(2*radius))-null)/M
    A = np.array([np.r_[null,0],np.r_[-local,1],np.r_[-full,1]])
    result = linprog(np.r_[np.zeros(n+1),-1.], A_ub=A, b_ub=[alpha,0.,0.],
                     bounds=[(0.,1.)]*(n+1)+[(0.,None)], method="highs",
                     options={"dual_feasibility_tolerance":1e-10,
                              "primal_feasibility_tolerance":1e-10})
    check(result.success,"finite upper LP")
    return -result.fun


def contracts(cal):
    menus = {"History":[0],"WEO":[1],"Both":[2],"Separate":[0,1],"All":[0,1,2]}
    b = np.array([s["gaps"] for s in cal["honest"]])
    v = np.array(cal["responses"])
    n,M = cal["draws"],cal["cap"]
    alpha,price = cal["alpha"], cal["fine_ratio"]
    L = math.log(999.)
    direct = {}
    for entry in cal["menus"]:
        menu,r = entry["menu"],entry["radius"]
        subset = menus[menu]
        B,V = b[:,subset], v[:,subset]
        if entry["contrast"] is None:
            close(np.array(entry["mixture"]) @ V,0.)
            close(entry["limit_weight"],0.)
            continue
        q = np.array(entry["contrast"])
        close(np.min(V @ q),1.)
        lo = min(B @ q) - r*abs(q).sum()
        hi = max(B @ q) + r*abs(q).sum()
        width = hi-lo
        close(width, entry["width"])
        # Fix the announced direction of the adversarial path. Find two
        # honest endpoint mixtures at that exact length, including box error.
        z = np.array(entry["mixture"])
        check(np.min(z) >= -1e-9,"negative channel mass")
        close(z.sum(),1.)
        A = np.c_[B.T,-B.T]
        target = width*(z @ V)
        m = len(b)
        path = linprog(np.zeros(2*m), A_ub=np.vstack([A,-A]), b_ub=np.r_[target,-target]+2*r,
                       A_eq=np.kron(np.eye(2),np.ones(m)), b_eq=np.ones(2))
        check(path.success,"infeasible path")
        close(entry["limit_weight"],min(1.,price*min(alpha/width,1/(width+M))))
        # Check the announced count rule by explicit summation at both ends.
        s = entry["finite"]
        k = np.arange(n+1)
        f = (k>s["threshold"]).astype(float)
        f[s["threshold"]] = s["tie"]
        Lq = L*max(np.maximum(q,0).sum(),np.maximum(-q,0).sum())
        slopes = []
        for point in (lo,hi):
            p = .5+point/(2*Lq)
            mass = binom.pmf(k,n,p)
            size = mass @ f
            check(size <= alpha+1e-9,"honest fine limit")
            slopes.append((mass*(k-n*p)) @ f/(2*Lq*p*(1-p)))
            slopes.append((binom.pmf(k,n,p+M/(2*Lq)) @ f-size)/M)
        close(price*min(slopes),entry["finite_weight"])
        if r == 0:
            direct[menu] = entry["finite_weight"]
            h = min(np.ptp(np.c_[B,np.zeros(len(B))],axis=1))
            radius = (L-h)/np.ptp(np.r_[0.,V.mean(axis=0)])
            high = price*unrestricted_upper(n,radius,M,alpha)
            low = max(x for name,x in direct.items() if set(menus[name]) <= set(subset))
            close(low,entry["finite_lower"])
            close(high,entry["finite_upper"])
            print(f"{menu:10}  {100*low:.6f}% to {100*high:.6f}%")
    held = cal["transfer"]
    z = held["projected"]["All"]
    check(z["value"] > z["max"],"transfer diagnostic")
    A = np.c_[np.vstack([b.T,-b.T]),-np.ones(6)]
    fit = linprog(np.r_[np.zeros(len(b)),1.], A_ub=A,
                  b_ub=np.r_[held["gaps"],-np.array(held["gaps"])],
                  A_eq=np.r_[np.ones(len(b)),0.][None,:], b_eq=[1.])
    check(fit.success,"transfer LP")
    close(fit.fun,held["distance"])


def weights(study):
    years,n = np.array(study["years"]),np.array(study["cells"])
    for name,row in study["designs"].items():
        cuts = np.array(row["cutoffs"])
        keep = years > min(cuts)-6
        t = years[keep]
        f = np.eye(len(cuts)).repeat(len(t),axis=0)
        year_effects = np.tile(np.eye(len(t)),(len(cuts),1))
        z = np.tile(t-t.mean(),len(cuts))
        exposed = (t<=cuts[:,None]).ravel().astype(float)
        X = np.c_[year_effects,f,f*z[:,None]]
        sw = np.sqrt(np.tile(n[keep],len(cuts)))
        residual = exposed-X @ np.linalg.lstsq(sw[:,None]*X,exposed*sw,rcond=None)[0]
        w = sw**2*residual/np.sum((sw*residual)**2)
        close(w.reshape(len(cuts),-1),np.array(row["pooled"]["weights"])[:,keep])
        close(-np.minimum(0.,w*exposed).sum(),row["pooled"]["negative_mass"])
        print(f"{name:10}  negative mass {row['pooled']['negative_mass']:.6f}")


if __name__ == "__main__":
    data = json.loads(Path(__file__).with_name("study.json").read_text(encoding="utf-8"))
    contracts(data["calibration"])
    weights(data["ladder_stress"])
    print("All aggregate checks passed.")

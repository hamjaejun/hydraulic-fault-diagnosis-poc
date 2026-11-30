"""Hypothesis test (RESULTS 22): can a diaphragm-accumulator effect reproduce the real precharge-estimate pattern?
Model HydCycle.CycleDia: real gas + gas energy balance + elastic diaphragm around a neutral position vn + shell contact.
For each (k_d, vn): simulate the charging ramp (first 2 s) for 4 precharge classes x 3 oil temperatures, run the SAME
estimator as E04 (156-186 bar window, n = 1.4, Q nominal, V0 0.6 L, 20 C correction) and compare the per-class
estimate pattern with the real ZeMA medians. Offsets cancel: we compare estimate differences relative to the 90-bar class.
NOTE: k_d and vn are fitted to the real labelled pattern -> this is a mechanism check, not a fault-free transfer test.
Run from anywhere (uses absolute paths)."""
import os
import sys, itertools, json, time, numpy as np
sys.path.insert(0, os.environ.get("HYD_SIM_DIR", "."))
sys.stdout.reconfigure(encoding="utf-8")
from cycle_tools import simulate_cycle

CLS = [90, 100, 115, 130]
COND = {3: dict(T=56.3, ps=146.0), 20: dict(T=45.4, ps=148.5), 100: dict(T=36.0, ps=151.1)}   # median oil T, PS1(0) (window_check)
REAL = {3: [107.8, 122.9, 134.9, 138.2], 20: [103.8, 121.2, 135.0, 145.2], 100: [100.4, 118.8, 131.3, 140.8]}


def estimate(p, T):
    P = p[:150] + 1.0; t = np.arange(150) / 100; lo, hi, n = 156.0, 186.0, 1.4
    k = np.flatnonzero((P >= lo) & (P <= hi))
    if len(k) < 8: return np.nan
    k = k[k <= k[0] + (np.argmax(P[k[0]:] >= hi) if np.any(P[k[0]:] >= hi) else len(P))]
    X = P[k[0]] ** (-1 / n) - P[k] ** (-1 / n); s = np.polyfit(t[k] - t[k[0]], X, 1)[0]
    p0 = (7.5 / 60 / (0.6 * s)) ** n
    return p0 * 293.15 / (T + 273.15) - 1


def run(k_d, vn):
    E = {}
    for c, cd in COND.items():
        row = []
        for a in CLS:
            p0T = (a + 1) * (cd["T"] + 273.15) / 293.15 - 1
            p1, _, _ = simulate_cycle(f"d{c}_{a}", stop=2.0, model="CycleDia", p0_bar=round(p0T, 3), T_oil_C=cd["T"],
                                      p_start_bar=cd["ps"], k_d_bar=k_d, vn=vn)
            row.append(estimate(p1, cd["T"]))
        E[c] = row
    return E


def score(E):
    """RMSE of estimate differences relative to the 90-bar class (9 numbers), sim vs real"""
    d = [np.array(E[c][1:]) - E[c][0] - (np.array(REAL[c][1:]) - REAL[c][0]) for c in COND]
    return float(np.sqrt(np.mean(np.concatenate(d) ** 2)))


t0 = time.time(); res = []
print("real estimates (relative to 90-bar class):", {c: [round(v - r[0], 1) for v in r[1:]] for c, r in REAL.items()})
print("ideal (labels)                          :", [10, 25, 40])
for k_d, vn in [(0, 0)] + list(itertools.product([5, 10, 20, 40, 80], [0.05, 0.1, 0.2, 0.3])):
    try:
        E = run(k_d, vn)
    except RuntimeError as e:
        print(f"k_d {k_d} vn {vn}: simulation failed: {str(e)[:120]}"); continue
    s = score(E); res.append(dict(k_d=k_d, vn=vn, E=E, rmse=s))
    print(f"k_d {k_d:3d} bar vn {vn:4.2f}: rmse {s:5.2f}  " + "  ".join(
        f"c{c}: " + "/".join(f"{v - E[c][0]:5.1f}" for v in E[c][1:]) + f" (abs90 {E[c][0]:5.1f})" for c in COND) + f"  [{time.time() - t0:.0f}s]", flush=True)
json.dump(res, open(os.environ.get("HYD_SIM_DIR", ".") + r"\diaphragm_test.json", "w"), indent=1)
best = min(res, key=lambda r: r["rmse"]); base = res[0]
print(f"\nbaseline (no diaphragm) rmse {base['rmse']:.2f}; best k_d {best['k_d']} vn {best['vn']} rmse {best['rmse']:.2f}")

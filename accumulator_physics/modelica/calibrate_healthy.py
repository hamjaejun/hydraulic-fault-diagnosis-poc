"""Digital-twin calibration of the ZeMA circuit from HEALTHY real cycles only (accumulator 130, valve 100, pump 0)
+ rig specs. The optional known-condition arm uses three Cooler state groups. Fitted (bounded): Q, V0_eff, V_line, dpV10_nom, dpV10_c, t_cmd, load offset.
Fixed by physics/spec: n = 1.4, precharge 130 bar (fill at 20 C, gas follows oil temperature), relief 191.5 bar.
Saves healthy_twin.json and the list of real healthy cycles used (excluded from all later tests)."""
import os
import argparse
from pathlib import Path
import numpy as np, sys, json
from scipy.optimize import minimize
sys.path.insert(0, os.environ.get("HYD_SIM_DIR", "."))
from cycle_tools import simulate_cycle
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--known-cooler-condition", action="store_true")
parser.add_argument("--output", required=True, type=Path)
args = parser.parse_args()
d = np.load(Path(os.environ.get("HYD_DATA_DIR", ".")) / "hyd.npz"); y = d["profile"]
healthy = np.flatnonzero((y[:, 3] == 130) & (y[:, 1] == 100) & (y[:, 2] == 0))
if not args.known_cooler_condition:
    healthy = healthy[y[healthy, 0] == 100]
rng = np.random.default_rng(0)
calib = np.sort(rng.choice(healthy, min(60, len(healthy)), replace=False))
if not len(calib):
    raise ValueError("A verified normal reference pool is required")
T = d["TS1"][:, :2].mean(1)
groups = []
for c in ([100, 20, 3] if args.known_cooler_condition else [100]):
    m = calib[y[calib, 0] == c]
    if not len(m):
        raise ValueError(f"No calibration references for Cooler {c}")
    groups.append(dict(T=float(np.median(T[m])), PS1=d["PS1"][m].mean(0), PS2=d["PS2"][m].mean(0), FS1=d["FS1"][m].mean(0), n=len(m)))
    print(f"cooler {c}: {len(m)} healthy calib cycles, oil {groups[-1]['T']:.1f} C")
steps = [(11, 19), (19, 29), (29, 39), (39, 49), (49, 60)]
L0 = [float(np.median([np.median(g["PS2"][int(s * 100) + 200:int(e * 100)]) for g in groups])) for s, e in steps]
print("healthy PS2 plateaus [bar]:", np.round(L0, 1))
B = np.array([[6.5, 8.5], [0.3, 1.2], [0.05, 1.0], [20, 35], [5, 30], [9.15, 9.45], [-8, 2]])
par = lambda z: B[:, 0] + (B[:, 1] - B[:, 0]) * (np.tanh(z) + 1) / 2
names = ["Q_lpm", "V0_L", "V_line_L", "dpV10_nom_bar", "dpV10_c_bar", "t_cmd", "load_off"]


def run(x, g, tag="hc"):
    p = dict(zip(names, x)); off = p.pop("load_off")
    if p["dpV10_c_bar"] >= p["dpV10_nom_bar"] - 0.5: raise RuntimeError("c>=nom")
    p0T = 131 * (g["T"] + 273.15) / 293.15 - 1
    return simulate_cycle(tag, n=1.4, p0_bar=p0T, valve_lag=0, leak_d_mm=0, **p, **{f"L{i + 1}": L0[i] + off for i in range(5)})


def loss(z):
    x = par(z); e = []
    for g in groups:
        try: p1, p2, f = run(x, g)
        except RuntimeError: return 1e6
        e += [p1[:150] - g["PS1"][:150], (p1[920:1100] - g["PS1"][920:1100]) * 0.5, (p2[920:1100] - g["PS2"][920:1100]) * 0.5,
              [np.mean(p2[a * 100 + 200:b * 100]) - np.mean(g["PS2"][a * 100 + 200:b * 100]) for a, b in steps],
              [(np.mean(f[a * 10 + 20:b * 10]) - np.mean(g["FS1"][a * 10 + 20:b * 10])) * 10 for a, b in steps]]
    return float(np.sqrt(np.mean(np.concatenate([np.ravel(v) for v in e]) ** 2)))


best = None
for z0 in ([0.3, 0, -0.5, 0, 0.5, 0, 0], [0.6, 0.5, 0, -0.5, 0.8, -0.5, 0.3], [0, -0.5, -1, 0.5, 0, 0.5, -0.3]):
    r = minimize(loss, x0=z0, method="Nelder-Mead", options=dict(maxfev=180, xatol=1e-3, fatol=1e-3))
    print("  start ->", round(r.fun, 3), dict(zip(names, np.round(par(r.x), 3))), flush=True)
    if best is None or r.fun < best.fun: best = r
x = par(best.x); P = dict(zip(names, map(float, x)))
print(f"\nhealthy twin: loss {best.fun:.2f} | " + ", ".join(f"{k} {v:.3f}" for k, v in P.items()))
for g in groups:
    p1, p2, f = run(x, g, "hcv")
    print(f"  oil {g['T']:.0f} C: PS1 ramp RMSE {np.sqrt(np.mean((p1[:150] - g['PS1'][:150]) ** 2)):.2f} bar | PS2 9.2-11 s RMSE "
          f"{np.sqrt(np.mean((p2[920:1100] - g['PS2'][920:1100]) ** 2)):.2f} | FS1 load sim {f[300:380].mean():.2f} real {g['FS1'][300:380].mean():.2f}")
args.output.parent.mkdir(parents=True, exist_ok=True)
with args.output.open("x", encoding="utf-8") as stream:
    json.dump(dict(params=P, L0=L0, calib_cycles=calib.tolist(), cycle_id_base=0,
                   protocol="known_cooler_condition" if args.known_cooler_condition else "all_components_normal",
                   n=1.4, loss=best.fun), stream, indent=1)

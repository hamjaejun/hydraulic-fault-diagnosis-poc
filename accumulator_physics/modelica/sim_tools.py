"""Helpers: run the compiled OpenModelica charging circuit with parameter overrides, and the p0 estimator."""
import os, subprocess, numpy as np

OM_BIN = os.environ.get("OM_BIN", r"C:\Program Files\OpenModelica1.27.1-64bit\bin")
WORK = os.environ.get("OM_WORK", "omwork")  # ASCII-only path (non-ASCII paths break linking)
EXE = os.path.join(WORK, "HydSim.ChargeCircuit.exe")


def simulate(tag, **params):
    """Run once; returns (t, p_bar gauge) sampled at 100 Hz on [0, 1.5]."""
    out = os.path.join(WORK, f"res_{tag}.csv")
    ov = ",".join(f"{k}={v}" for k, v in params.items())
    env = dict(os.environ); env["PATH"] = OM_BIN + os.pathsep + env["PATH"]
    cmd = [EXE, f"-r={out}", "-override=stopTime=2.5,stepSize=0.01" + ("," + ov if ov else "")]
    r = subprocess.run(cmd, cwd=WORK, env=env, capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(out):
        raise RuntimeError(r.stdout[-2000:] + r.stderr[-2000:])
    import csv
    with open(out) as fh:
        rd = csv.reader(fh); head = next(rd); rows = np.array([[float(x) for x in row] for row in rd])
    t = rows[:, head.index("time")]; p = rows[:, head.index("p_bar")]
    tt = np.arange(250) / 100
    return tt, np.interp(tt, t, p)


def estimate_p0(p_gauge, Q_lpm=7.5, V0_L=0.6, n=1.4, lo=156.0, hi=186.0):
    """Same estimator as E04 p0_inverse.py (absolute pressures, fit window lo..hi bar abs)."""
    p = np.asarray(p_gauge, float) + 1.0; t = np.arange(len(p)) / 100
    k = np.flatnonzero((p >= lo) & (p <= hi))
    if len(k) < 4: return np.nan
    X = p[k[0]] ** (-1 / n) - p[k] ** (-1 / n)
    A = np.c_[t[k] - t[k[0]], np.ones(len(k))]
    s = np.linalg.lstsq(A, X, rcond=None)[0][0]
    return (Q_lpm / 60 / (V0_L * s)) ** n - 1.0

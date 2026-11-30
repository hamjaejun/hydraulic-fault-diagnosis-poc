"""Run a compiled v2 topology (HydCycle.CycleGen / GenDual / GenBranch / GenSeries) with overrides.
Returns dict with PS1, PS2 (100 Hz, 6000), FS1 (10 Hz, 600) and PS3 (100 Hz) when the topology has a third pressure sensor."""
import os, subprocess, csv, numpy as np
OM_BIN = os.environ.get("OM_BIN", r"C:\Program Files\OpenModelica1.27.1-64bit\bin")
WORK = os.environ.get("OM_WORK", os.path.join(__import__("tempfile").gettempdir(), "hydsim"))      # ASCII-only path (non-ASCII paths break the OpenModelica linker)


def simulate(model, tag, stop=60.0, **params):
    exe = os.path.join(WORK, f"HydCycle.{model}.exe"); out = os.path.join(WORK, f"v2_{tag}.csv")
    ov = ",".join(f"{k}={v}" for k, v in params.items())
    env = dict(os.environ); env["PATH"] = OM_BIN + os.pathsep + env["PATH"]
    r = subprocess.run([exe, f"-r={out}", f"-override=stopTime={stop},stepSize=0.01" + ("," + ov if ov else "")],
                       cwd=WORK, env=env, capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(out):
        raise RuntimeError(r.stdout[-800:] + r.stderr[-800:])
    with open(out) as fh:
        rd = csv.reader(fh); head = next(rd); A = np.array([[float(x) for x in row] for row in rd])
    os.remove(out)
    if A.ndim != 2 or not np.isfinite(A).all():
        raise RuntimeError("non-finite or empty simulator output")
    t = A[:, head.index("time")]
    tt = np.arange(int(stop * 100)) / 100
    if np.any(np.diff(t) < 0) or t[0] > 1e-6 or t[-1] + 1e-6 < tt[-1]:
        raise RuntimeError("simulator output does not cover the requested observation window")
    g = lambda n: np.interp(tt, t, A[:, head.index(n)])
    res = dict(PS1=g("p1_bar"), PS2=g("p2_bar"), FS1=g("fs1_lpm").reshape(-1, 10).mean(1))
    if "p3_bar" in head: res["PS3"] = g("p3_bar")
    return res

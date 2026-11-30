"""Run the compiled 60 s cycle model (HydCycle.Cycle) with overrides; returns PS1, PS2 at 100 Hz and FS1 at 10 Hz like ZeMA."""
import os, subprocess, csv, numpy as np
OM_BIN = os.environ.get("OM_BIN", r"C:\Program Files\OpenModelica1.27.1-64bit\bin")
WORK = os.environ.get("OM_WORK", "omwork")  # ASCII-only path (non-ASCII paths break linking)
EXE = os.path.join(WORK, "HydCycle.Cycle.exe")


def simulate_cycle(tag, stop=60.0, model="Cycle", **params):
    EXE = os.path.join(WORK, f"HydCycle.{model}.exe")
    out = os.path.join(WORK, f"cyc_{tag}.csv")
    ov = ",".join(f"{k}={v}" for k, v in params.items())
    env = dict(os.environ); env["PATH"] = OM_BIN + os.pathsep + env["PATH"]
    cmd = [EXE, f"-r={out}", f"-override=stopTime={stop},stepSize=0.01" + ("," + ov if ov else "")]
    r = subprocess.run(cmd, cwd=WORK, env=env, capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(out):
        raise RuntimeError(r.stdout[-1500:] + r.stderr[-1500:])
    with open(out) as fh:
        rd = csv.reader(fh); head = next(rd); A = np.array([[float(x) for x in row] for row in rd])
    os.remove(out)
    t = A[:, head.index("time")]
    tt = np.arange(int(stop * 100)) / 100
    g = lambda name: np.interp(tt, t, A[:, head.index(name)])
    fs = g("fs1_lpm")
    return g("p1_bar"), g("p2_bar"), fs.reshape(-1, 10).mean(1)  # FS1 averaged to 10 Hz

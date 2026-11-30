"""Checkpoint 2: ZeMA-type topology T0, circuit 0 (= ZeMA catalogue spec) healthy cycles vs. real ZeMA healthy, stable cycles.
Compares segment means of PS1 / PS2 / FS1 (no fitting; only a range check)."""
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import sample_v3 as sv
sys.stdout.reconfigure(encoding="utf-8")
D = np.load(os.path.join(os.environ.get("HYD_DATA_DIR", "data"), "hyd.npz")); y = D["profile"]
ok = (y[:, 0] == 100) & (y[:, 1] == 100) & (y[:, 2] == 0) & (y[:, 3] == 130) & (np.arange(len(y)) > 332)
segs = {"PS1 charge 1-9 s": ("PS1", 100, 900), "PS1 load 20-28 s": ("PS1", 2100, 2800), "PS2 load 20-28 s": ("PS2", 2100, 2800),
        "PS2 load 50-59 s": ("PS2", 5100, 5900)}
real = {k: D[s][ok, a:b].mean(1) for k, (s, a, b) in segs.items()}
real["FS1 3-3.8 s"] = D["FS1"][ok, 30:38].mean(1); real["FS1 20-28 s"] = D["FS1"][ok, 210:280].mean(1)
rng = np.random.default_rng(0); t = sv.TOPO[0]; C = sv.sample_circuit(rng, t, 0)
crng = np.random.default_rng(11); jobs = []
while len(jobs) < 16:
    par, lab = sv.sample_cycle(crng, t, C, healthy=True)
    if not lab["warmup"] and lab["cooler_eta"] == 1.0: jobs.append((t, C, par, lab))
res, _ = sv.run_jobs(jobs, 8, "chk")
sim = {k: [] for k in real}
for r in res:
    for k, (s, a, b) in segs.items(): sim[k].append(r["p1_bar" if s == "PS1" else "pb1_bar"][a:b].mean())
    sim["FS1 3-3.8 s"].append(r["fs1_lpm"][30:38].mean()); sim["FS1 20-28 s"].append(r["fs1_lpm"][210:280].mean())
print(f"real healthy stable cycles: {ok.sum()}, sim T0/ZeMA-spec healthy cycles: {len(res)}")
print(f"{'quantity':20s} {'real mean (min-max)':>26s} {'sim mean (min-max)':>26s}")
for k in real:
    r, s = np.array(real[k]), np.array(sim[k])
    print(f"{k:20s} {r.mean():8.2f} ({r.min():7.2f}-{r.max():7.2f}) {s.mean():8.2f} ({s.min():7.2f}-{s.max():7.2f})")

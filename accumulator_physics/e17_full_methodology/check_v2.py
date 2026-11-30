"""Quick check of sim_v2: healthy reference counts and fault signatures (aligned physics feature vs true severity) per topology."""
import sys, numpy as np
from scipy.stats import spearmanr
from common import *
sys.stdout.reconfigure(encoding="utf-8")
S = load_sim(np.random.default_rng(0)); s = S["sig"]
F = physics(s["PS1"], s["PS2"], s["FS1"], s["TS"], s["CP"], s["EPS"], *S["spec"]); A = align(F, PHYS_KIND, S["sys"], S["ref"])
cnt = [S["ref"][S["sys"] == c].sum() for c in np.unique(S["sys"])]
print(f"healthy reference cycles per circuit: min {min(cnt)} median {np.median(cnt)}")
pairs = [("accumulator", 0), ("pump", 1), ("valve", 3), ("cooler", 4)]
for tp in range(4):
    m = S["topo"] == tp
    txt = "  ".join(f"{c} rho {spearmanr(A[m, j], S['Y'][c][m], nan_policy='omit')[0]:+.2f}" for c, j in pairs)
    print(f"T{tp}: {txt}  oil T median {np.nanmedian(F[m, 5]):.1f} [5-95 %: {np.nanpercentile(F[m, 5], 5):.0f}, {np.nanpercentile(F[m, 5], 95):.0f}]")

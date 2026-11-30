"""3-level grade scoring (명세_온도기준.md, 추가 section) from zema_pred_GB.npz. Also recomputes the 4-level Macro-F1
as a reproduction check against results_mainz.json / results_temp.json."""
import os, sys, json, numpy as np
from sklearn.metrics import f1_score
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "e17_full_methodology"))
sys.stdout.reconfigure(encoding="utf-8")
from common import load_real, ZEMA_MAP
REAL = load_real(np.random.default_rng(0)); y = REAL["y"]
ZA = np.load(os.path.join(HERE, "zema_aligned.npz")); score = ZA["score"]; P = np.load(os.path.join(HERE, "zema_pred_GB.npz"))
LEV3 = {"pump": {0: 0, 1: 1, 2: 2}, "cooler": {100: 0, 20: 1, 3: 2},
        "valve": {100: 0, 90: 1, 80: 1, 73: 2}, "accumulator": {130: 0, 115: 1, 100: 1, 90: 2}}
OLD = {**json.load(open(os.path.join(HERE, "results_mainz.json")))["zema"], **json.load(open(os.path.join(HERE, "results_temp.json")))["zema"]}

for sub, mask in [("all", score), ("stable", score & REAL["stable"])]:
    print(f"\n=== {sub} scored cycles: Macro-F1 4-level -> 3-level (mean over seeds, [per seed])")
    for c, (col, classes, sev) in ZEMA_MAP.items():
        classes, sev = np.array(classes), np.array(sev)
        for tag, v in [("mainz", "pooled"), ("mainz", "pooled45"), ("temp", "temp")]:
            f4, f3, chk = [], [], []
            for s in range(3):
                p = P[f"{tag}|{v}|s{s}|{c}"]; ok = mask & np.isfinite(p)
                pc = classes[np.argmin(np.abs(p[ok, None] - sev[None]), 1)]; yt = y[ok, col]
                f4.append(f1_score(yt, pc, average="macro"))
                f3.append(f1_score([LEV3[c][int(t)] for t in yt], [LEV3[c][int(q)] for q in pc], average="macro"))
                chk.append(abs(f4[-1] - OLD[f"GB|seed{s}|{v}|{c}"][sub]["macroF1"]))
            print(f"  {c:12s} {v:9s} 4-level {np.mean(f4):.2f} -> 3-level {np.mean(f3):.2f} {np.round(f3, 2)}  (repro max diff {max(chk):.3f})")

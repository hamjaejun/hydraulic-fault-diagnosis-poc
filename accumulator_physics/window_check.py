"""Check hypothesis 1: is the high-precharge compression caused by the estimation window?
Per accumulator class and cooler condition: PS1 at cycle start, time to reach 156/186 bar, knee in the ramp,
local stiffness dp/dt vs pressure (gas law predicts dp/dt = Q * n * p^(1+1/n) / (V0 * p0^(1/n)) above p0,
and a much steeper line-only slope below p0). Run from 1122POC/00_공통데이터."""
import numpy as np, sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.stdout.reconfigure(encoding="utf-8")
d = np.load("hyd.npz"); y = d["profile"]; h = np.load("p0.npz")
P = d["PS1"].astype(float); cool, acc = y[:, 0], y[:, 3]
classes = [90, 100, 115, 130]; t = np.arange(6000) / 100
print("PS1 [bar gauge] at sample 0, min over first 0.5 s, and time [s] to reach 100/130/156/186 bar (median per group)")
for c in [3, 20, 100]:
    for a in classes:
        m = (cool == c) & (acc == a); p = P[m]
        tt = {thr: np.median(np.argmax(p > thr, 1)) / 100 for thr in [100, 130, 156, 186]}
        print(f"  c{c:3d} acc {a:3d}: p(0) {np.median(p[:, 0]):6.1f}  min0-0.5s {np.median(p[:, :50].min(1)):6.1f}  "
              + "  ".join(f"t{thr} {v:5.2f}" for thr, v in tt.items()) + f"   p0_hat {np.nanmedian(h['p0_n1.4_Qnom_20C'][m]):6.1f}")

# local stiffness: dp/dt as a function of pressure, median per class (cooler 20 %)
fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
for a, col in zip(classes, ["C0", "C1", "C2", "C3"]):
    m = (cool == 20) & (acc == a)
    pm = np.median(P[m, :300], 0)
    ax[0].plot(t[:300], pm, col, label=f"{a} bar")
    dp = np.gradient(pm, 0.01)
    ax[1].plot(pm, dp, col, label=f"{a} bar")
    # gas-law linearisation: X = p^(-1/n) should be linear in t above p0 (n = 1.4)
    ax[2].plot(t[:300], (pm + 1) ** (-1 / 1.4), col, label=f"{a} bar")
for x in ax[:2]: x.legend()
ax[0].set(xlabel="t [s]", ylabel="PS1 [bar]", title="PS1 charging ramp, cooler 20 %, median")
ax[1].set(xlabel="PS1 [bar]", ylabel="dp/dt [bar/s]", title="local stiffness vs pressure", yscale="log")
for v in [156, 186]: ax[1].axvline(v, color="k", ls=":")
ax[2].set(xlabel="t [s]", ylabel="p^(-1/n)", title="gas-law linearised (n=1.4)")
plt.tight_layout(); plt.savefig(r"..\E04_충전압_역추정\window_check.png", dpi=110)

# what does the gas law predict for the stiffness ratio between classes at a fixed pressure?
print("\nStiffness dp/dt at 170 bar (inside the window), cooler 20 %: measured vs gas-law prediction (ratio to 130-bar class)")
k130 = None
for a in classes[::-1]:
    m = (cool == 20) & (acc == a); pm = np.median(P[m, :300], 0); dp = np.gradient(pm, 0.01)
    i = np.argmin(np.abs(pm - 170)); val = dp[i]
    if k130 is None: k130 = val
    pred = ((130 + 1) / (a + 1)) ** (1 / 1.4)   # dp/dt ∝ p0^(-1/n)
    print(f"  acc {a:3d}: dp/dt {val:7.1f} bar/s   measured ratio {val / k130:5.2f}   gas-law ratio {pred:5.2f}")
print("saved window_check.png")

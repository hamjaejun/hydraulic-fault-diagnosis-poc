"""Render the circuit diagram of HydCycle.CycleReal from the Modelica annotations in HydCycle.mo
(component Placement extents/rotation, connect Line points, Diagram texts) -> circuit_diagram.png / .svg.
Component symbols follow the Icon annotations in HydCycle.mo (relief valve and tank: standard ISO-like symbols)."""
import os
import re, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Polygon, Rectangle

D = os.environ.get("HYD_SIM_DIR", ".")
src = open(D + r"\HydCycle.mo", encoding="utf-8").read()
body = src[src.index("model CycleReal"):src.index("end CycleReal;")]
comp = {}
for m in re.finditer(r"\n\s+([\w.]+) (\w+)\((?:[^;]*?)\) annotation\(Placement\(transformation\(extent = \{\{([-\d., ]+)\}, \{([-\d., ]+)\}\}(?:, rotation = (-?\d+))?", body):
    typ, name = m.group(1).split(".")[-1], m.group(2)
    (x1, y1), (x2, y2) = [tuple(map(float, g.split(","))) for g in (m.group(3), m.group(4))]
    comp[name] = dict(typ=typ, cx=(x1 + x2) / 2, cy=(y1 + y2) / 2, w=abs(x2 - x1), h=abs(y2 - y1), rot=int(m.group(5) or 0))
lines = [[tuple(map(float, p.split(","))) for p in re.findall(r"\{(-?[\d.]+, -?[\d.]+)\}", m.group(1))]
         for m in re.finditer(r"connect\([^)]*\) annotation\(Line\(points = \{(.*?)\}, color", body)]
texts = [(tuple(map(float, a.split(","))), tuple(map(float, b.split(","))), s) for a, b, s in
         re.findall(r'Text\(extent = \{\{([-\d., ]+)\}, \{([-\d., ]+)\}\}, textString = "([^"]+)"', body[body.index("Diagram("):])]
print("components:", {k: v["typ"] for k, v in comp.items()}, " lines:", len(lines), " texts:", len(texts))

fig, ax = plt.subplots(figsize=(13, 8.6)); ax.set_aspect("equal"); ax.axis("off")
ax.set_xlim(-205, 165); ax.set_ylim(-135, 112)
BLUE = "#1f4fbf"
for pts in lines:
    xs, ys = zip(*pts); ax.plot(xs, ys, color=BLUE, lw=2.2, zorder=1, solid_capstyle="round")
# junction dots where 3+ line segments meet
ends = {}
for pts in lines:
    for p in pts: ends[p] = ends.get(p, 0) + 1
for p, k in ends.items():
    if k >= 3: ax.add_patch(Circle(p, 1.8, color=BLUE, zorder=3))
label = {"pump": "Pump\n(Q, internal leak)", "node1": "Accumulator\n(V0, precharge p0)", "node2": "line volume", "relief": "", "leak": "leak",
         "v10": "V10", "v11": "V11", "tank1": "", "tank2": "", "tank3": ""}
for n, c in comp.items():
    x, y, w, h, t = c["cx"], c["cy"], c["w"], c["h"], c["typ"]
    # pipe stub through the component between its two ports (symbol is drawn on top)
    if t in ("Orifice2", "LoadValve") and c["rot"] == 0:
        ax.plot([x - w / 2, x + w / 2], [y, y], color=BLUE, lw=2.2, zorder=1)
    if t in ("ReliefValve", "LaminarLeak") and c["rot"] == -90:
        gap = 1.5 if t == "LaminarLeak" else 0
        ax.plot([x, x], [y + h / 2, y + gap], color=BLUE, lw=2.2, zorder=1); ax.plot([x, x], [y - gap, y - h / 2], color=BLUE, lw=2.2, zorder=1)
    if t == "OpenTank":
        ax.plot([x, x], [y + h / 2, y - h * .05], color=BLUE, lw=2.2, zorder=1)
        ax.add_patch(Rectangle((x - w * .4, y - h * .2), w * .8, h * .25, color="#c9d6f2", zorder=0))
    if t == "PumpSource":
        ax.add_patch(Circle((x, y), w / 2 * 0.8, fc="white", ec="k", lw=2, zorder=4))
        ax.add_patch(Polygon([(x - w * .1, y + h * .3), (x + w * .3, y), (x - w * .1, y - h * .3)], color="k", zorder=5))
        ax.text(x, y - h * .75, label[n], ha="center", va="top", fontsize=10)
    elif t == "RealAccNode":
        ax.add_patch(FancyBboxPatch((x - w * .2, y - h * .3), w * .4, h * .75, boxstyle="round,pad=0,rounding_size=6", fc="#e6f0ff", ec="k", lw=2, zorder=4))
        ax.plot([x - w * .2, x + w * .2], [y + h * .1, y + h * .1], color="b", lw=2.5, zorder=5)
        ax.text(x, y + h * .28, "N$_2$", ha="center", va="center", fontsize=10, zorder=6)
        ax.text(x + w * .3, y + h * .2, label[n], ha="left", va="center", fontsize=10)
    elif t == "Node":
        ax.add_patch(Circle((x, y), 2.5, color="k", zorder=4)); ax.text(x, y + 6, label[n], ha="center", fontsize=9)
    elif t == "Orifice2":
        ax.add_patch(Polygon([(x - w / 2, y + h * .35), (x, y), (x - w / 2, y - h * .35)], fc="white", ec="k", lw=1.8, zorder=4))
        ax.add_patch(Polygon([(x + w / 2, y + h * .35), (x, y), (x + w / 2, y - h * .35)], fc="white", ec="k", lw=1.8, zorder=4))
        ax.plot([x, x], [y, y + h * .45], "k", lw=1.5); ax.add_patch(Rectangle((x - 4, y + h * .45), 8, 5, fc="white", ec="k", zorder=4))
        ax.text(x, y + h * .45 + 8, label[n] + " (solenoid)", ha="center", fontsize=10)
    elif t == "LoadValve":
        ax.add_patch(Rectangle((x - w * .4, y - h * .3), w * .8, h * .6, fc="white", ec="k", lw=1.8, zorder=4))
        ax.annotate("", xy=(x + w * .3, y + h * .25), xytext=(x - w * .3, y - h * .25), arrowprops=dict(arrowstyle="-|>", color="k", lw=1.5), zorder=5)
        ax.text(x, y + h * .45, label[n] + " (load)", ha="center", fontsize=10)
    elif t == "LaminarLeak":
        ax.plot([x - 5, x - 1.5, x - 5], [y + 8, y, y - 8], "k", lw=1.6, zorder=4); ax.plot([x + 5, x + 1.5, x + 5], [y + 8, y, y - 8], "k", lw=1.6, zorder=4)
        ax.text(x + 8, y, label[n], ha="left", va="center", fontsize=9)
    elif t == "ReliefValve":
        ax.add_patch(Rectangle((x - w * .3, y - h * .4), w * .6, h * .8, fc="white", ec="k", lw=1.8, zorder=4))
        ax.annotate("", xy=(x, y - h * .3), xytext=(x, y + h * .3), arrowprops=dict(arrowstyle="-|>", color="k", lw=1.5), zorder=5)
        ax.plot([x + w * .3, x + w * .45, x + w * .3, x + w * .45, x + w * .3], [y - 6, y - 3, y, y + 3, y + 6], "k", lw=1.2)
    elif t == "OpenTank":
        ax.plot([x - w * .4, x - w * .4, x + w * .4, x + w * .4], [y + h * .5, y - h * .2, y - h * .2, y + h * .5], "k", lw=2, zorder=4)
        ax.text(x, y - h * .35, "tank", ha="center", va="top", fontsize=8)
for (x1, y1), (x2, y2), s in texts:
    red = s.startswith(("PS", "FS")); big = s.startswith("ZeMA")
    ax.text((x1 + x2) / 2, (y1 + y2) / 2, s, ha="center", va="center", fontsize=13 if big else (11 if red else 9),
            color="red" if red else "k", weight="bold" if (red or big) else "normal")
fig.tight_layout()
fig.savefig(D + r"\circuit_diagram.png", dpi=160); fig.savefig(D + r"\circuit_diagram.svg")
print("saved circuit_diagram.png / .svg")

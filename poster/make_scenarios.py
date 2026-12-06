"""Schematic of the two road scenarios for the poster -> poster/scenarios.png"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
INK, ROAD, HUM, AV, RED = "#14212b", "#c9ced4", "#8a96a3", "#e08a1e", "#c8423b"
matplotlib.rcParams["font.family"] = ["Avenir Next", "Helvetica Neue", "Arial"]

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw=dict(width_ratios=[1, 1.55]))
a = ax[0]; a.set_aspect("equal"); a.axis("off")
a.add_patch(Circle((0, 0), 1.0, fill=False, lw=22, color=ROAD))
th = np.linspace(0, 2 * np.pi, 22, endpoint=False) + 0.1
th = th + 0.35 * np.sin(th)                                   # cars bunch up in one part of the ring: the wave
for k, t in enumerate(th):
    c = AV if k == 0 else (RED if np.sin(t) > 0.55 else HUM)
    rot = matplotlib.transforms.Affine2D().rotate_around(np.cos(t), np.sin(t), t + np.pi / 2) + a.transData
    a.add_patch(FancyBboxPatch((np.cos(t) - 0.06, np.sin(t) - 0.04), 0.12, 0.08, boxstyle="round,pad=0.01", fc=c, ec="none", transform=rot))
a.text(0, 0.12, "Ring road", ha="center", fontsize=15, fontweight="bold", color=INK)
a.text(0, -0.16, "22 cars, 210-290 m\n1 controlled car", ha="center", va="top", fontsize=11, color=INK)
a.set_xlim(-1.35, 1.35); a.set_ylim(-1.35, 1.35)

b = ax[1]; b.axis("off"); b.set_xlim(-0.2, 8.6); b.set_ylim(-1.7, 1.8)
b.add_patch(Rectangle((0, -0.22), 8.0, 0.44, color=ROAD))
for k, x in enumerate(np.linspace(0.15, 7.6, 26)):
    c = AV if k % 10 == 3 else (RED if 3.3 < x < 6.0 else HUM)
    b.add_patch(FancyBboxPatch((x, -0.1), 0.2, 0.2, boxstyle="round,pad=0.01", fc=c, ec="none"))
b.plot([4.3, 6.0], [-1.25, -0.22], color=ROAD, lw=14, solid_capstyle="butt", zorder=0)
for x, y in [(4.75, -0.84), (5.25, -0.55)]:
    b.add_patch(FancyBboxPatch((x - 0.1, y - 0.1), 0.2, 0.2, boxstyle="round,pad=0.01", fc=HUM, ec="none"))
b.annotate("", xy=(8.5, 0), xytext=(7.95, 0), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.5))
b.text(4.0, 1.35, "On-ramp road", ha="center", fontsize=15, fontweight="bold", color=INK)
b.text(4.0, 0.85, "800 m, merge at 600 m, 2000 + 400 veh/h, 10 % controlled cars", ha="center", fontsize=11, color=INK)
b.text(6.4, -1.15, "ramp", fontsize=11, color=INK)
fig.savefig(os.path.join(HERE, "scenarios.png"), dpi=250, bbox_inches="tight", transparent=True)

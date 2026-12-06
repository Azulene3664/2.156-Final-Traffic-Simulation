"""Top-down sketch of the two road scenarios for the poster -> poster/scenarios.png

Everything is drawn in one data coordinate system (equal aspect), so cars, roads and text keep their
proportions. Units are arbitrary drawing units, not metres.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle, Wedge
from matplotlib.transforms import Affine2D

HERE = os.path.dirname(os.path.abspath(__file__))
INK, MUTED = "#14212b", "#5d6873"
ASPHALT, LINE = "#4b545c", "#ffffff"
HUMAN, SLOW, AV = "#dfe5ea", "#e0473e", "#f2a01f"
WINDOW, TYRE = "#27313a", "#1b2228"
matplotlib.rcParams["font.family"] = ["Avenir Next", "Helvetica Neue", "Arial"]
CAR_L, CAR_W = 0.34, 0.2                                       # one car size everywhere


def car(ax, x, y, angle_deg, color, z=5, scale=1.0):
    """Top-down car centred at (x, y), pointing along angle_deg."""
    L, W = CAR_L * scale, CAR_W * scale
    tr = Affine2D().rotate_deg_around(x, y, angle_deg) + ax.transData
    for dx in (-0.3 * L, 0.3 * L):                             # tyres
        for dy in (-0.5 * W, 0.5 * W):
            ax.add_patch(Rectangle((x + dx - 0.09 * L, y + dy - 0.1 * W), 0.18 * L, 0.2 * W,
                                   fc=TYRE, ec="none", transform=tr, zorder=z))
    ax.add_patch(FancyBboxPatch((x - L / 2, y - W / 2), L, W, boxstyle=f"round,pad=0,rounding_size={0.3 * W}",
                                fc=color, ec=TYRE, lw=0.7, transform=tr, zorder=z + 1))
    ax.add_patch(Rectangle((x + 0.06 * L, y - 0.34 * W), 0.2 * L, 0.68 * W, fc=WINDOW, ec="none", transform=tr, zorder=z + 2))
    ax.add_patch(Rectangle((x - 0.36 * L, y - 0.3 * W), 0.12 * L, 0.6 * W, fc=WINDOW, ec="none", transform=tr, zorder=z + 2))


fig, ax = plt.subplots(figsize=(10, 4.4))
ax.set_aspect("equal"); ax.axis("off")
RW = 0.36                                                       # road width

# ---------------------------------------------------------------- ring road (left)
cx, cy, R = 2.0, 0.15, 1.55
ax.add_patch(Wedge((cx, cy), R + RW / 2, 0, 360, width=RW, fc=ASPHALT, ec="none", zorder=1))
for r in (R + RW / 2 - 0.035, R - RW / 2 + 0.035 + 0.02):
    ax.add_patch(Wedge((cx, cy), r, 0, 360, width=0.02, fc=LINE, ec="none", zorder=2))
phi0 = np.pi / 2                                                # the jam sits at the top of the ring
u = np.linspace(0, 2 * np.pi, 22, endpoint=False) + 0.07
th = u - 0.2 * np.sin(u - phi0)                                # cars bunch up where the wave is
av = int(np.argmin(np.abs(np.angle(np.exp(1j * (th - (phi0 + np.pi)))))))
for k, t in enumerate(th):
    dist = abs(np.angle(np.exp(1j * (t - phi0))))
    col = AV if k == av else (SLOW if dist < 0.85 else HUMAN)
    car(ax, cx + R * np.cos(t), cy + R * np.sin(t), np.degrees(t) + 90, col)
ax.add_patch(FancyArrowPatch((cx + R + 0.42, cy - 0.55), (cx + R + 0.42, cy + 0.55), connectionstyle="arc3,rad=0.3",
                             arrowstyle="-|>,head_length=7,head_width=4.5", color=INK, lw=1.5, zorder=3))
ax.text(cx, cy + R + 0.32, "stop-and-go wave", ha="center", va="bottom", fontsize=12, color=SLOW, fontweight="bold")
ax.text(cx, cy + 0.18, "Ring road", ha="center", va="center", fontsize=15, fontweight="bold", color=INK)
ax.text(cx, cy - 0.08, "22 cars\n1 controlled", ha="center", va="top", fontsize=11, color=MUTED, linespacing=1.3)

# ---------------------------------------------------------------- on-ramp road (right)
X0, X1, Y = 4.6, 13.0, 0.55
merge_x = 10.6
ax.add_patch(Rectangle((X0, Y - RW / 2), X1 - X0, RW, fc=ASPHALT, ec="none", zorder=1))
ang = np.radians(25)
d = np.array([np.cos(ang), np.sin(ang)]); nrm = np.array([-np.sin(ang), np.cos(ang)])
tip = np.array([merge_x, Y - RW / 2])                           # where the ramp's centre line meets the road edge
base = tip - 2.6 * d
up = lambda p: p + d * (Y - RW / 2 + 0.01 - p[1]) / d[1]       # extend a point along the ramp up to the road edge
top_l, top_r = up(base + nrm * RW / 2), up(base - nrm * RW / 2)
ax.add_patch(Polygon([base + nrm * RW / 2, top_l, top_r, base - nrm * RW / 2], fc=ASPHALT, ec="none", zorder=1))
gap0, gap1 = top_l[0] + 0.04, top_r[0] - 0.04
ax.plot([X0, X1], [Y + RW / 2 - 0.035] * 2, color=LINE, lw=1.8, zorder=2, solid_capstyle="butt")
for s0, s1 in ((X0, gap0), (gap1, X1)):
    ax.plot([s0, s1], [Y - RW / 2 + 0.035] * 2, color=LINE, lw=1.8, zorder=2, solid_capstyle="butt")
for side in (1, -1):
    p0 = base + side * nrm * (RW / 2 - 0.035)
    p1 = up(p0) - d * 0.03
    ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=LINE, lw=1.8, zorder=2)
q0, q1 = 7.0, merge_x + 0.35                                   # the queue
xs, x = [], X1 - 0.3
while x > X0 + 0.25:
    xs.append(x)
    x -= 0.42 if q0 < x < q1 else 0.72
for k, xc in enumerate(xs):
    col = AV if k % 8 == 3 else (SLOW if q0 < xc < q1 else HUMAN)
    car(ax, xc, Y, 0, col)
for t in (0.55, 1.35):
    p = base + t * d
    car(ax, p[0], p[1], np.degrees(ang), HUMAN)
ax.annotate("", xy=(X1 + 0.5, Y), xytext=(X1 + 0.05, Y), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.5))
mx = (gap0 + gap1) / 2
ax.text((q0 + q1) / 2 - 0.2, Y + RW / 2 + 0.2, "queue grows back from the merge", ha="center", va="bottom",
        fontsize=12, color=SLOW, fontweight="bold")
ax.text(base[0] - 0.15, base[1], "on-ramp", ha="right", va="center", fontsize=11.5, color=INK)
ax.text((X0 + X1) / 2, cy + R + 0.3, "On-ramp road", ha="center", va="bottom", fontsize=16, fontweight="bold", color=INK)
ax.text((X0 + X1) / 2, cy + R - 0.05, "800 m, merge at 600 m, 2000 + 400 cars/h, every 10th car controlled",
        ha="center", va="bottom", fontsize=11.5, color=MUTED)

# ---------------------------------------------------------------- legend
items = [(HUMAN, "human driver"), (SLOW, "slowed or stopped"), (AV, "controlled car (AV)")]
lx, ly = 0.4, -2.0
for col, label in items:
    car(ax, lx + 0.25, ly, 0, col, scale=1.2)
    t = ax.text(lx + 0.6, ly, label, va="center", fontsize=12, color=INK)
    lx += 0.6 + 0.135 * len(label) + 0.9

ax.set_xlim(0.0, 13.7); ax.set_ylim(-2.3, 2.4)
fig.savefig(os.path.join(HERE, "scenarios.png"), dpi=250, bbox_inches="tight", pad_inches=0.05, transparent=True)

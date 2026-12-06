"""Quick look at the two-lane results -> ramp2lane/figures/results.png

    python ramp2lane/plot_results.py

Panel A: system speed of every controller (mean over the 10 test seeds), one dot per tuning seed, so the spread caused
         by the tuning itself is visible next to the differences between controllers.
Panel B: ablation of the messages: as tuned -> the information in the messages removed (messages replaced by their mean).
Reads results_compare.csv and results_ablate.csv (compare.py, ablate.py).
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)

SURFACE, INK, MUTED, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
C_NONE, C_COLD, C_WARM = "#257de0", "#f47230", "#00b894"      # categorical slots 1-3 (validated all-pairs)
C_BASE = "#9c9c9c"                                              # baselines: de-emphasised gray
plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"], "axes.unicode_minus": False,
                     "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})


def load(name):
    return list(csv.DictReader(open(os.path.join(HERE, name), encoding="utf-8")))


def mean_by(rows, key="system_speed"):
    out = {}
    for r in rows:
        out.setdefault(r["controller"], []).append(float(r[key]))
    return {k: float(np.mean(v)) for k, v in out.items()}


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0, labelsize=10)
    ax.xaxis.grid(True, color=GRID, lw=1)
    ax.set_axisbelow(True)


comp = mean_by(load("results_compare.csv"))
groups = [  # label, colour, controllers (one dot per tuning seed)
    ("人类驾驶", C_BASE, [k for k in comp if k == "human"]),
    ("PI 饱和（Stern 等）", C_BASE, [k for k in comp if k.startswith("PI")]),
    ("固定目标 20 m/s", C_BASE, [k for k in comp if k.startswith("fixed")]),
    ("线性 CMA-ES：不共享信息", C_NONE, [k for k in comp if "comm 0 m" in k]),
    ("线性 CMA-ES：共享（冷启动）", C_COLD, [k for k in comp if "comm 200 m" in k and "warm" not in k]),
    ("线性 CMA-ES：共享（热启动）", C_WARM, [k for k in comp if "comm 200 m" in k and "warm" in k]),
]

fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw=dict(width_ratios=[1.15, 1], wspace=0.5), facecolor=SURFACE)

# ---------------- panel A
style(ax)
n = len(groups)
for i, (label, col, ks) in enumerate(groups):
    y = n - 1 - i
    v = np.array([comp[k] for k in ks])
    if len(v) > 1:
        ax.plot([v.min(), v.max()], [y, y], color=col, lw=2, alpha=.35, solid_capstyle="round", zorder=1)
    ax.scatter(v, np.full(len(v), y), s=70, color=col, edgecolor=SURFACE, linewidth=2, zorder=3)
    ax.text(v.max() + 0.012, y, f"{v.mean():.3f}" + (f"  (n={len(v)})" if len(v) > 1 else ""), va="center", fontsize=10, color=INK)
ax.set_yticks(range(n))
ax.set_yticklabels([g[0] for g in groups][::-1], fontsize=10.5, color=INK)
ax.set_xlim(0.25, 0.68)
ax.set_xlabel("system speed（平均速度 ÷ 30 m/s，排队车辆按静止计）  ·  越高越好", fontsize=10)
ax.set_title("A  各控制器在 10 个测试种子上的表现\n每个点 = 一次独立调参（调参种子）", loc="left", fontsize=12, fontweight="bold", pad=14)
ax.axvline(comp["human"], color=C_BASE, lw=1, ls=(0, (1, 3)), zorder=0)

# ---------------- panel B
style(bx)
ab = load("results_ablate.csv")
names = sorted({r["controller"] for r in ab})
tuned, mean_msg = mean_by([r for r in ab if r["variant"] == "as tuned"]), mean_by([r for r in ab if r["variant"] == "messages at mean"])
pretty = lambda s: ("共享·热启动 " if "warm" in s else "共享·冷启动 ") + "种子 " + s[-1]
order = [s for s in names if "warm" not in s] + [s for s in names if "warm" in s]
for i, s in enumerate(order):
    y = len(order) - 1 - i
    a, m = tuned[s], mean_msg[s]
    bx.plot([m, a], [y, y], color=GRID, lw=3, solid_capstyle="round", zorder=1)
    bx.scatter([m], [y], s=70, facecolor=SURFACE, edgecolor=MUTED, linewidth=2, zorder=3)
    bx.scatter([a], [y], s=70, color=C_COLD if "warm" not in s else C_WARM, edgecolor=SURFACE, linewidth=2, zorder=4)
    bx.text(max(a, m) + 0.012, y, f"{a - m:+.3f}", va="center", fontsize=10, color=INK)
bx.set_yticks(range(len(order)))
bx.set_yticklabels([pretty(s) for s in order][::-1], fontsize=10.5, color=INK)
bx.set_xlim(0.30, 0.64)
bx.set_xlabel("system speed", fontsize=10)
bx.set_title("B  去掉消息里的信息后掉多少\n空心点 = 消息替换成平均值；右侧数字 = 差值", loc="left", fontsize=12, fontweight="bold", pad=14)
bx.scatter([], [], s=70, color=C_COLD, label="原控制器（冷启动）")
bx.scatter([], [], s=70, color=C_WARM, label="原控制器（热启动）")
bx.scatter([], [], s=70, facecolor=SURFACE, edgecolor=MUTED, linewidth=2, label="消息信息被抹平")
bx.legend(loc="lower left", frameon=False, fontsize=9.5, labelcolor=MUTED, handletextpad=.3)

fig.text(0.01, -0.035, "需求：每车道 2000 + 匝道 600 veh/h，每第 10 辆主路车为 AV，MOBIL 变道，无碰撞。热启动只有 2 个种子（第 3 个未跑完）。",
         fontsize=9, color=MUTED)
out = os.path.join(HERE, "figures", "results.png")
fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=SURFACE)
print("saved", out)

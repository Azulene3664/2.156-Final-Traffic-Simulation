"""Figures for the final report, built from the saved result files (no simulation, except fig 4).

    python figures/make_figures.py      -> figures/fig*.png
"""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

INK, INK2, MUTED, GRID, AXIS = "#1a1a19", "#52514e", "#898781", "#e6e5df", "#c3c2b7"
C = dict(human="#898781", pi="#9b6dd6", ppo="#d6562b", linear="#2a78d6", aware="#1a9e74", robust="#0b5e45", fixed="#c9a227")


def style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family": "Arial", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
        "text.color": INK, "axes.titlecolor": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "savefig.dpi": 300, "figure.dpi": 150,
    })


def read(path):
    return list(csv.DictReader(open(os.path.join(ROOT, path))))


def num(x):
    return float(x == "True") if x in ("True", "False") else float(x)


def group(rows, name_test, key, **filt):
    out = [num(r[key]) for r in rows if name_test(r["controller"]) and all(r[k] == str(v) for k, v in filt.items())]
    return np.array(out)


# ----------------------------------------------------------------------------------------------- fig 1
def fig_ring_comparison(out):
    """Ring road: share of runs in which the wave is removed, and mean speed, against density."""
    import matplotlib.pyplot as plt
    rows = read("ring/results_compare.csv")
    Ls = sorted({int(r["ring_length"]) for r in rows})
    dens = np.array([22 / L * 1000 for L in Ls])
    families = [("22 human drivers", "human", lambda n: n == "human"),
                ("PI with saturation [Stern et al.]", "pi", lambda n: n.startswith("PI saturation")),
                ("PPO, 5 training runs", "ppo", lambda n: n.startswith("PPO seed")),
                ("linear rule tuned with CMA-ES, 3 runs", "linear", lambda n: n.startswith("linear CMA-ES"))]
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.4), constrained_layout=True)
    for label, col, test in families:
        names = sorted({r["controller"] for r in rows if test(r["controller"])})
        per = np.array([[group(rows, lambda n, m=m: n == m, "wave_removed", ring_length=L).mean() for L in Ls] for m in names])
        spd = np.array([[group(rows, lambda n, m=m: n == m, "mean_speed", ring_length=L).mean() for L in Ls] for m in names])
        for a, y, scale in ((ax[0], per, 100), (ax[1], spd, 1)):
            if len(names) > 1:
                a.fill_between(dens, y.min(0) * scale, y.max(0) * scale, color=C[col], alpha=0.18, lw=0)
            a.plot(dens, y.mean(0) * scale, color=C[col], lw=1.8, marker="o", ms=3.5, label=label)
    ax[0].set(title="(a) Runs in which the wave is removed", xlabel="density (vehicles/km)", ylabel="% of 10 test runs", ylim=(-4, 104))
    ax[1].set(title="(b) Average speed of all vehicles", xlabel="density (vehicles/km)", ylabel="m/s", ylim=(0, 7))
    for a in ax:
        a.axvspan(22 / 270 * 1000, 22 / 220 * 1000, color="#f1f0ec", zorder=0)
        a.invert_xaxis()
    ax[1].legend(loc="lower right", frameon=False)
    ax[0].text(22 / 245 * 1000, 50, "training\nrange", ha="center", va="center", color=MUTED, fontsize=7)
    fig.savefig(out); plt.close(fig)


# ----------------------------------------------------------------------------------------------- fig 2
def fig_realism(out):
    """Ring and ramp under realistic conditions."""
    import matplotlib.pyplot as plt
    ring = read("ring/results_realism.csv")
    ramp = read("ramp/results_realism.csv")
    conds = ["nominal", "delay 0.5 s", "delay 1.0 s", "sensor noise", "mixed drivers", "weak AV", "all combined"]
    labels = ["nominal", "delay\n0.5 s", "delay\n1.0 s", "sensor\nnoise", "mixed\ndrivers", "weaker\nAV", "all\ncombined"]
    x = np.arange(len(conds))
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.5), constrained_layout=True)
    fam_ring = [("PI with saturation", "pi", lambda n: n.startswith("PI saturation")),
                ("PPO (5 runs)", "ppo", lambda n: n.startswith("PPO seed")),
                ("linear CMA-ES (3 runs)", "linear", lambda n: n.startswith("linear CMA-ES")),
                ("robust CMA-ES (3 runs)", "robust", lambda n: n.startswith("robust linear"))]
    w = 0.2
    for k, (label, col, test) in enumerate(fam_ring):
        y = [group(ring, test, "wave_removed", condition=c).mean() * 100 for c in conds]
        ax[0].bar(x + (k - 1.5) * w, y, w * 0.9, color=C[col], label=label)
    ax[0].set(title="(a) Ring: runs in which the wave is removed", ylabel="% of runs (4 densities x 10 seeds)", ylim=(0, 105))
    fam_ramp = [("22 human drivers", "human", lambda n: n == "human"),
                ("local rule, CMA-ES (3 runs)", "linear", lambda n: n.startswith("local linear")),
                ("merge-aware rule, CMA-ES (5 runs)", "aware", lambda n: n.startswith("merge-aware linear")),
                ("merge-aware, robust CMA-ES (3 runs)", "robust", lambda n: n.startswith("robust merge-aware"))]
    for label, col, test in fam_ramp:
        names = sorted({r["controller"] for r in ramp if test(r["controller"])})
        per = np.array([[group(ramp, lambda n, m=m: n == m, "outflow_vph", condition=c).mean() for c in conds] for m in names])
        if len(names) > 1:
            ax[1].fill_between(x, per.min(0), per.max(0), color=C[col], alpha=0.18, lw=0)
        ax[1].plot(x, per.mean(0), color=C[col], lw=1.8, marker="o", ms=3.5, label=label)
    ax[1].set(title="(b) On-ramp road: throughput", ylabel="vehicles/hour leaving the road", ylim=(1350, 2400))
    for a in ax:
        a.set_xticks(x, labels)
        a.grid(axis="x", visible=False)
    ax[0].set_ylim(0, 130)
    ax[0].set_yticks([0, 20, 40, 60, 80, 100])
    ax[0].legend(loc="upper left", frameon=False, ncol=2, fontsize=6.8)
    ax[1].legend(loc="lower left", frameon=True, framealpha=0.92, edgecolor="none", fontsize=6.8)
    fig.savefig(out); plt.close(fig)


# ----------------------------------------------------------------------------------------------- fig 3
def fig_ramp_sweep(out):
    """On-ramp road: throughput gain over human drivers, by demand and by AV share."""
    import matplotlib.pyplot as plt
    rows = read("ramp/results_sweep.csv")
    fams = [("local rule, CMA-ES", "linear", lambda n: n.startswith("local linear")),
            ("merge-aware rule, CMA-ES", "aware", lambda n: n.startswith("merge-aware linear")),
            ("merge-aware, robust CMA-ES", "robust", lambda n: n.startswith("robust merge-aware"))]
    demands = [(1800, 400), (2000, 200), (2000, 400), (2200, 400), (2000, 600)]
    shares = [(20, "5 %"), (10, "10 %"), (5, "20 %")]

    def gain(test, qm, qr, k):
        h = group(rows, lambda n: n == "human", "outflow_vph", q_main=qm, q_ramp=qr, av_every=0).mean()
        names = sorted({r["controller"] for r in rows if test(r["controller"])})
        g = [100 * (group(rows, lambda n, m=m: n == m, "outflow_vph", q_main=qm, q_ramp=qr, av_every=k).mean() / h - 1) for m in names]
        return np.mean(g), np.min(g), np.max(g)

    fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.4), constrained_layout=True, gridspec_kw=dict(width_ratios=[5, 3]))
    w = 0.26
    for k, (label, col, test) in enumerate(fams):
        for a, xs, args in ((ax[0], range(len(demands)), [(qm, qr, 10) for qm, qr in demands]),
                            (ax[1], range(len(shares)), [(2000, 400, s) for s, _ in shares])):
            m = np.array([gain(test, *t) for t in args])
            a.bar(np.array(xs) + (k - 1) * w, m[:, 0], w * 0.9, color=C[col], label=label,
                  yerr=[m[:, 0] - m[:, 1], m[:, 2] - m[:, 0]], error_kw=dict(lw=0.7, capsize=1.5, ecolor=INK2))
    ax[0].set_xticks(range(len(demands)), [f"{qm} + {qr}" for qm, qr in demands])
    ax[0].set(title="(a) By demand, 10 % AVs", xlabel="main-road + ramp demand (vehicles/hour)", ylabel="throughput gain vs. human only (%)")
    ax[1].set_xticks(range(len(shares)), [s for _, s in shares])
    ax[1].set(title="(b) By AV share, 2000 + 400 veh/h", xlabel="share of AVs on the main road")
    for a in ax:
        a.axhline(0, color=AXIS, lw=0.8)
        a.grid(axis="x", visible=False)
        a.set_ylim(-1, 22)
    ax[0].legend(loc="upper left", frameon=False)
    fig.savefig(out); plt.close(fig)


# ----------------------------------------------------------------------------------------------- fig 4
def fig_ramp_spacetime(out):
    """Space-time diagram of the on-ramp road: human drivers vs. robust merge-aware AVs (same seed)."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    sys.path.insert(0, os.path.join(ROOT, "ramp"))
    from controllers import make
    from rollout import rollout
    import sim
    prm = json.load(open(os.path.join(ROOT, "models", "robust", "ramp_linear7_robust_seed3.json")))["params"]
    runs = [None, make("linear", prm)]
    cmap = LinearSegmentedColormap.from_list("speed", ["#8a1c2b", "#d1495b", "#f0c36d", "#7fb7e6", "#2a78d6"])
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.4), sharey=True, constrained_layout=True)
    for ax, pol in zip(axes, runs):
        r = rollout(0, pol, q_main=2000.0, q_ramp=400.0, record=True)
        t = np.concatenate([np.full(len(x), tt) for tt, x, v, av, *_ in r["rec"]])
        x = np.concatenate([q[1] for q in r["rec"]])
        v = np.concatenate([q[2] for q in r["rec"]])
        sc = ax.scatter(t, x, c=v, cmap=cmap, vmin=0, vmax=30, s=0.15, linewidths=0, rasterized=True)
        if pol is not None:
            ta = np.concatenate([np.full(int(av.sum()), tt) for tt, x_, v_, av, *_ in r["rec"]])
            xa = np.concatenate([x_[av] for tt, x_, v_, av, *_ in r["rec"]])
            ax.scatter(ta[::4], xa[::4], color=INK, s=0.08, linewidths=0, rasterized=True)
        ax.axhline(sim.MERGE_X, color=INK2, lw=0.7, ls="--")
        box = dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.9)
        if pol is None:
            ax.annotate("queue never clears", xy=(950, 420), xytext=(700, 120), fontsize=7.5, fontweight="bold", color=INK,
                        bbox=box, arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8))
        else:
            ax.annotate("merge queue clears", xy=(1010, 600), xytext=(1000, 330), fontsize=7.5, fontweight="bold", color=INK, ha="center",
                        bbox=box, arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8))
        ax.set(title=("(a) Human drivers only" if pol is None else "(b) 10 % AVs, merge-aware rule")
               + f", {r['outflow_vph']:.0f} veh/h", xlabel="time (s)", xlim=(0, 1200), ylim=(0, sim.LENGTH))
        ax.grid(False)
    axes[0].set_ylabel("position along the road (m)")
    axes[0].text(20, sim.MERGE_X + 12, "on-ramp", color=INK2, fontsize=7)
    cb = fig.colorbar(sc, ax=axes, fraction=0.025, pad=0.015)
    cb.set_label("speed (m/s)"); cb.outline.set_visible(False)
    fig.savefig(out); plt.close(fig)


def fig_ring_spacetime(out, L=240, seed=0):
    """Space-time diagram of a crowded ring: human drivers only vs. one AV with the learned rule."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    sys.path.insert(0, os.path.join(ROOT, "ring"))
    import sim
    from controllers import Linear
    from rollout import rollout, warm_up
    prm = json.load(open(os.path.join(ROOT, "models", "repeat", "ring_linear_cma_seed1.json")))["params"]
    state = warm_up(L, seed)
    runs = [(None, rollout(L, seed, None, record=True, state=state)), (Linear(prm), rollout(L, seed, Linear(prm), record=True, state=state))]
    cmap = LinearSegmentedColormap.from_list("speed", ["#8a1c2b", "#d1495b", "#f0c36d", "#7fb7e6", "#2a78d6"])
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.4), sharey=True, constrained_layout=True)
    for ax, (pol, r) in zip(axes, runs):
        t, x, v = r["t"][::3] - r["t"][0], r["x"][::3], r["v"][::3]     # time since the AV took over
        for i in range(sim.N_VEH):
            if pol is not None and i == 0:
                continue
            sc = ax.scatter(t, x[:, i], c=v[:, i], cmap=cmap, vmin=0, vmax=6, s=0.3, linewidths=0, rasterized=True)
        if pol is not None:
            ax.scatter(t, x[:, 0], color=INK, s=0.5, linewidths=0, zorder=5, rasterized=True)
        ax.set(title=("(a) 22 human drivers" if pol is None else "(b) 21 humans + 1 AV with the learned rule")
               + f": {r['mean_speed']:.1f} m/s", xlabel="time after the AV takes over (s)", xlim=(0, 300), ylim=(0, L))
        ax.grid(False)
    axes[0].set_ylabel("position on the ring (m)")
    cb = fig.colorbar(sc, ax=axes, fraction=0.025, pad=0.015)
    cb.set_label("speed (m/s)"); cb.outline.set_visible(False)
    fig.savefig(out); plt.close(fig)


def main():
    style()
    fig_ring_comparison(os.path.join(HERE, "fig1_ring_comparison.png"))
    fig_realism(os.path.join(HERE, "fig2_realism.png"))
    fig_ramp_sweep(os.path.join(HERE, "fig3_ramp_sweep.png"))
    fig_ramp_spacetime(os.path.join(HERE, "fig4_ramp_spacetime.png"))
    fig_ring_spacetime(os.path.join(HERE, "fig5_ring_spacetime.png"))
    print("figures written to", HERE)


if __name__ == "__main__":
    main()

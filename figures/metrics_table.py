"""Summary of all success metrics on the ring road (from ring/results_compare.csv and
ring/results_realism.csv) and on the on-ramp road (ramp/results_realism.csv), nominal conditions.

    python figures/metrics_table.py     -> figures/metrics_ring.csv, figures/metrics_ramp.csv, printed tables
"""
import csv
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def read(p):
    return list(csv.DictReader(open(os.path.join(ROOT, p))))


def num(x):
    return float(x == "True") if x in ("True", "False") else float(x)


RING_FAMILIES = [
    ("22 human drivers", lambda n: n == "human"),
    ("PI with saturation [Stern et al.]", lambda n: n.startswith("PI saturation")),
    ("FollowerStopper [Stern et al.], told L", lambda n: n.startswith("FollowerStopper")),
    ("fixed 0.8 x uniform-flow speed, told L", lambda n: n.startswith("fixed 0.8")),
    ("PPO (5 training runs)", lambda n: n.startswith("PPO seed")),
    ("PPO, warm-started from the linear rule (3 runs)", lambda n: n.startswith("PPO warm-start")),
    ("PPO ablation: direct acceleration (3 runs)", lambda n: n.startswith("PPO ablation accel")),
    ("PPO ablation: no speed-spread reward (3 runs)", lambda n: n.startswith("PPO ablation nospread")),
    ("linear rule, CMA-ES (3 runs)", lambda n: n.startswith("linear CMA-ES")),
    ("linear rule, robust CMA-ES (3 runs)", lambda n: n.startswith("robust linear")),
]
RAMP_FAMILIES = [
    ("22 human drivers", lambda n: n == "human"),
    ("fixed target 20 m/s", lambda n: n.startswith("fixed target")),
    ("PI with saturation [Stern et al.]", lambda n: n.startswith("PI saturation")),
    ("local rule, CMA-ES (3 runs)", lambda n: n.startswith("local linear")),
    ("merge-aware rule, CMA-ES (5 runs)", lambda n: n.startswith("merge-aware linear")),
    ("merge-aware rule, robust CMA-ES (3 runs)", lambda n: n.startswith("robust merge-aware")),
]


def ring_table(dense, sparse):
    """Crowded rings (dense lengths) and less crowded rings (sparse lengths), nominal conditions."""
    rows = read("ring/results_compare.csv")
    out = []
    for label, test in RING_FAMILIES:
        line = [label]
        for Ls in (dense, sparse):
            sel = [r for r in rows if test(r["controller"]) and int(r["ring_length"]) in Ls]
            if not sel:
                line += ["n/a"] * 6
                continue
            g = lambda k: np.array([num(r[k]) for r in sel])
            td = g("t_dissipation")
            fr = g("filter_rate")
            line += [f"{100 * g('wave_removed').mean():.0f}%",
                     f"{np.nanmedian(td):.0f}" if np.isfinite(td).any() else "-",
                     f"{g('recovery_speed').mean():.2f}", f"{g('mean_speed').mean():.2f}",
                     f"{g('rms_acc').mean():.2f}", "-" if np.isnan(fr).all() else f"{100 * np.nanmean(fr):.0f}%"]
        out.append(line)
    return out


def ramp_table():
    rows = [r for r in read("ramp/results_realism.csv") if r["condition"] == "nominal"]
    out = []
    for label, test in RAMP_FAMILIES:
        sel = [r for r in rows if test(r["controller"])]
        g = lambda k: np.array([num(r[k]) for r in sel])
        fr = g("filter_rate")
        out.append([label, f"{g('outflow_vph').mean():.0f}", f"{g('travel_time').mean():.0f}", f"{g('mean_speed').mean():.1f}",
                    f"{100 * g('frac_slow').mean():.1f}%", f"{g('rms_acc').mean():.2f}",
                    "-" if np.isnan(fr).all() else f"{100 * np.nanmean(fr):.0f}%", f"{int(g('collisions').sum())}"])
    return out


def write(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    widths = [max(len(str(x)) for x in col) for col in zip(header, *rows)]
    for r in [header] + rows:
        print("  ".join(str(x).rjust(w) if i else str(x).ljust(w) for i, (x, w) in enumerate(zip(r, widths))))
    print()


def main():
    dense, sparse = (210, 220, 230, 240), (260, 270, 280, 290)
    sub = ["wave removed", "dissipation time (s, median)", "recovery speed (m/s, first 100 s)", "final speed (m/s, last 100 s)",
           "RMS accel. all vehicles (m/s^2)", "safety filter active"]
    header = ["controller"] + [f"crowded: {s}" for s in sub] + [f"less crowded: {s}" for s in sub]
    print("RING ROAD, nominal conditions; crowded = 210-240 m (92-105 veh/km), less crowded = 260-290 m (76-85 veh/km)")
    write(os.path.join(HERE, "metrics_ring.csv"), header, ring_table(dense, sparse))
    print("ON-RAMP ROAD, nominal conditions, 2000 + 400 veh/h, 10 % AVs, 10 test seeds")
    write(os.path.join(HERE, "metrics_ramp.csv"),
          ["controller", "throughput (veh/h)", "travel time (s)", "mean speed (m/s)", "time below 5 m/s", "RMS accel. (m/s^2)",
           "safety filter active", "collisions"], ramp_table())


if __name__ == "__main__":
    main()

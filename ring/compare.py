"""Compare the PPO policy with simple controllers on test seeds, with the full set of metrics.

    python ring/compare.py                 # 10 test seeds per ring length -> ring/results_compare.csv

Controllers (see ring/controllers.py): human drivers only; PPO (the reported model and the
repeated training runs in models/repeat/); PI with saturation and FollowerStopper from Stern et
al. (2018); a fixed fraction of the uniform-flow speed; a linear controller tuned with CMA-ES.
Metrics are defined in ring/rollout.py.
"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import sim  # noqa: E402
from controllers import FixedFraction, FollowerStopper, Linear, PISaturation, load_ppo  # noqa: E402
from rollout import rollout, warm_up  # noqa: E402

LENGTHS = (210, 220, 230, 240, 250, 260, 270, 280, 290)      # training / tuning range is 220-270 m
KEYS = ["controller", "ring_length", "seed", "collided", "wave_removed", "t_dissipation", "mean_speed", "speed_std",
        "frac_stopped", "flow_vph", "recovery_speed", "ctrl_speed", "rms_acc", "rms_acc_last", "rms_acc_av",
        "filter_rate", "hard_brake_rate"]


def controllers():
    """name -> function(ring_length) -> policy. 'told L' marks controllers that are given the ring length."""
    c = {"human": lambda L: None,
         "PI saturation (Stern et al.)": lambda L: PISaturation(),
         "FollowerStopper (told L)": lambda L: FollowerStopper(sim.equilibrium_speed(L)),
         "fixed 0.8 x ideal (told L)": lambda L: FixedFraction(L)}
    for path in sorted(glob.glob(os.path.join(ROOT, "models", "repeat", "ring_linear_cma_seed*.json"))):
        params = json.load(open(path))["params"]
        c["linear CMA-ES seed " + path[-6]] = lambda L, p=params: Linear(p)
    for path in sorted(glob.glob(os.path.join(ROOT, "models", "robust", "ring_linear_robust_seed*.json"))):
        params = json.load(open(path))["params"]
        c["robust linear CMA-ES seed " + path[-6]] = lambda L, p=params: Linear(p)
    main_model = os.path.join(ROOT, "models", "ring_ppo.zip")
    if os.path.exists(main_model):
        ppo = load_ppo(main_model)
        c["PPO (mid-term model)"] = lambda L, f=ppo: f
    for path in sorted(glob.glob(os.path.join(ROOT, "models", "repeat", "ring_ppo_seed*.zip"))):
        f = load_ppo(path)
        c["PPO seed " + path[-5]] = lambda L, f=f: f
    for path in sorted(glob.glob(os.path.join(ROOT, "models", "warm", "ring_ppo_warm_seed?.zip"))):
        f = load_ppo(path)
        c["PPO warm-start seed " + path[-5]] = lambda L, f=f: f
    for kind in ("accel", "nospread"):                     # ablations of the PPO design
        for path in sorted(glob.glob(os.path.join(ROOT, "models", "ablation", f"ring_ppo_{kind}_seed?.zip"))):
            f = load_ppo(path)
            c[f"PPO ablation {kind} seed " + path[-5]] = lambda L, f=f: f
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--out", default=os.path.join(HERE, "results_compare.csv"))
    args = ap.parse_args()
    ctrl = controllers()
    rows = []
    for L in LENGTHS:
        for seed in range(args.seeds):
            state = warm_up(L, seed)
            for name, make in ctrl.items():
                r = rollout(L, seed, make(L), state=state)
                r["controller"] = name
                rows.append(r)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(KEYS)
        for r in rows:
            w.writerow([r[k] for k in KEYS])

    g = lambda name, L, k: np.array([r[k] for r in rows if r["controller"] == name and r["ring_length"] == L], dtype=float)
    for L in LENGTHS:
        print(f"\nring {L} m ({sim.N_VEH / L * 1000:.0f} veh/km), uniform-flow speed {sim.equilibrium_speed(L):.2f} m/s; {args.seeds} test seeds")
        print(f"  {'controller':30s} {'wave':>6s} {'t_diss':>7s} {'speed':>6s} {'recov.':>6s} {'flow':>6s} {'rmsacc':>6s} {'filter':>6s} {'hardbr':>6s} {'crash':>5s}")
        for name in ctrl:
            td = g(name, L, "t_dissipation")
            td = f"{np.nanmedian(td):6.0f}s" if np.isfinite(td).any() else "      -"
            fr, hb = g(name, L, "filter_rate").mean(), g(name, L, "hard_brake_rate").mean()
            print(f"  {name:30s} {int(g(name, L, 'wave_removed').sum()):>3d}/{args.seeds:<2d} {td} {g(name, L, 'mean_speed').mean():6.2f} "
                  f"{g(name, L, 'recovery_speed').mean():6.2f} {g(name, L, 'flow_vph').mean():6.0f} {g(name, L, 'rms_acc').mean():6.2f} "
                  f"{'     -' if np.isnan(fr) else f'{100 * fr:5.1f}%'} {'     -' if np.isnan(hb) else f'{100 * hb:5.1f}%'} {int(g(name, L, 'collided').sum()):>5d}")
    print("\nwave = runs in which the wave is removed; t_diss = median dissipation time of those runs; speed / flow = last 100 s;"
          "\nrecov. = mean speed in the first 100 s of control; rmsacc = RMS acceleration of all vehicles over the control period;"
          "\nfilter = share of AV steps in which the safety filter reduced the command; hardbr = ... to a braking harder than 1.5 m/s^2")


if __name__ == "__main__":
    main()

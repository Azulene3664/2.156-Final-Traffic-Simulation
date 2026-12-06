"""Run one evaluation episode on the ring and return metrics (and optionally trajectories).

Definitions used throughout the project
---------------------------------------
spread(t)        standard deviation of the speeds of the 22 vehicles at time t, smoothed with a
                 10 s moving average. It is 0 in uniform flow and 2.5-4 m/s in a stop-and-go wave.
wave removed     spread(t) falls below 0.5 m/s and stays below it until the end of the run, and
                 does so at least 30 s before the end.
dissipation time the time after the AV takes over at which spread(t) falls below 0.5 m/s for good.
recovery period  the first 100 s after the AV takes over (the AV may slow traffic down here).
"""
import copy
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim  # noqa: E402
from env import CTRL_EVERY, H_SCALE, HORIZON_S, V_SCALE, WARMUP_S, observe, to_acc  # noqa: E402

WAVE_SPREAD, SMOOTH_S, HOLD_S, RECOVERY_S = 0.5, 10.0, 30.0, 100.0


def warm_up(ring_length, seed, warmup_s=WARMUP_S, real=None):
    """22 human drivers for warmup_s seconds. Identical for every controller, so it can be reused.
    real: realism settings, see ring/sim.py."""
    s = sim.RingSim(ring_length, np.random.default_rng(seed), av_index=0, real=real)
    for _ in range(int(warmup_s / sim.DT)):
        s.step(None)
    return s


def smoothed_spread(sd):
    n = int(SMOOTH_S / sim.DT)
    c = np.cumsum(np.insert(sd, 0, 0.0))
    out = np.empty_like(sd)
    for k in range(len(sd)):                      # trailing window, shorter at the start
        j = max(0, k + 1 - n)
        out[k] = (c[k + 1] - c[j]) / (k + 1 - j)
    return out


def rollout(ring_length, seed, policy=None, record=False, last_s=100.0, warmup_s=WARMUP_S, state=None, real=None):
    """policy: function obs -> action in [-1, 1] (it may have a reset() method), or None for 22
    human drivers. The random stream is identical with and without the AV until control starts.
    state: a simulator returned by warm_up() (it is copied, not modified)."""
    s = copy.deepcopy(state) if state is not None else warm_up(ring_length, seed, warmup_s, real)
    noise = s.real["obs_noise"] * np.array([0.3 / V_SCALE, 0.3 / V_SCALE, 1.0 / H_SCALE, 0.0, 0.0], dtype=np.float32)
    obs_rng = np.random.default_rng([seed, 7])
    if hasattr(policy, "reset"):
        policy.reset()
    n_ctrl = int(HORIZON_S / sim.DT)
    T, X, V = [], [], []
    mean_v, sd_v, acc_all, acc_av = np.zeros(n_ctrl), np.zeros(n_ctrl), np.zeros(n_ctrl), np.zeros(n_ctrl)
    action = None
    n_done = n_ctrl
    for k in range(n_ctrl):
        if policy is not None and k % CTRL_EVERY == 0:
            obs = observe(s)
            if noise.any():
                obs = obs + noise * obs_rng.normal(size=5).astype(np.float32)
            action = policy(obs)
        cmd = to_acc(action, s.v[s.av], getattr(policy, "action_mode", "speed")) if action is not None else None
        v_before = s.v.copy()
        s.step(cmd, tau=sim.DT * CTRL_EVERY)
        a = (s.v - v_before) / sim.DT                      # realised acceleration
        mean_v[k], sd_v[k] = s.v.mean(), s.v.std()
        acc_all[k], acc_av[k] = np.mean(a ** 2), a[s.av] ** 2
        if record or k >= n_ctrl - int(last_s / sim.DT):
            T.append(s.t); X.append(s.x.copy()); V.append(s.v.copy())
        if s.collided:
            n_done = k + 1
            break
    Vl = np.array(V)[-int(last_s / sim.DT):]
    spread = smoothed_spread(sd_v[:n_done])
    above = np.nonzero(spread >= WAVE_SPREAD)[0]
    t_diss = 0.0 if len(above) == 0 else (above[-1] + 1) * sim.DT
    removed = (not s.collided) and t_diss <= HORIZON_S - HOLD_S
    n_rec = int(RECOVERY_S / sim.DT)
    out = dict(
        ring_length=ring_length, seed=seed, collided=bool(s.collided),
        mean_speed=float(Vl.mean()),                 # average speed of all vehicles, last 100 s
        speed_std=float(Vl.std()),                   # over vehicles and time, last 100 s
        min_speed=float(Vl.min()),
        frac_stopped=float((Vl < 0.5).mean()),       # share of vehicle-time (nearly) at standstill
        flow_vph=float(Vl.mean() * sim.N_VEH / ring_length * 3600.0),   # throughput past a fixed point
        wave_removed=bool(removed),
        t_dissipation=float(t_diss) if removed else float("nan"),
        recovery_speed=float(mean_v[:n_rec].mean()),      # average speed in the first 100 s of control
        ctrl_speed=float(mean_v[:n_done].mean()),         # average speed over the whole control period
        ctrl_spread=float(sd_v[:n_done].mean()),
        rms_acc=float(np.sqrt(acc_all[:n_done].mean())),  # comfort, all vehicles, whole control period
        rms_acc_last=float(np.sqrt(acc_all[n_done - int(last_s / sim.DT):n_done].mean())),
        rms_acc_av=float(np.sqrt(acc_av[:n_done].mean())),
        filter_rate=s.n_filtered / s.n_cmd if s.n_cmd else float("nan"),       # share of AV steps changed by the safety filter
        hard_brake_rate=s.n_hard_brake / s.n_cmd if s.n_cmd else float("nan"),
    )
    if record:
        out.update(t=np.array(T), x=np.array(X), v=np.array(V), spread=spread)
    return out

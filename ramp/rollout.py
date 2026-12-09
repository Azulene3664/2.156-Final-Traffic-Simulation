"""Run one on-ramp episode and return metrics. AVs are controlled from the start of the run.

A policy maps the observation of one AV to an action in [-1, 1], which encodes a target speed
between 0 and V_TARGET_MAX. All AVs use the same policy (it is called with a batch of observations).
Observation of an AV (local): own speed, speed difference to the leader, gap to the leader, and the
30 s running averages of its own speed and gap - the same five quantities as on the ring.
"""
import os
import sys

from collections import deque

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim  # noqa: E402

CTRL_EVERY = 5
WARMUP_S, MEASURE_S = 300.0, 900.0
V_TARGET_MAX, K_SPEED = 30.0, 1.0
V_SCALE, H_SCALE = 30.0, 50.0
SLOW = 5.0                                   # vehicles slower than this count as "in a jam"


def observe(s, idx, n_obs=5):
    """n_obs = 5: local observation. n_obs = 7: also the distance to the merge point and whether a
    vehicle is waiting on the ramp (information a roadside unit could broadcast)."""
    h, vl = s.gaps()[idx], s.lead_speeds()[idx]
    cols = [s.v[idx] / V_SCALE, (vl - s.v[idx]) / V_SCALE, np.minimum(h, 2 * H_SCALE) / H_SCALE,
            s.avg_v[idx] / V_SCALE, np.minimum(s.avg_h[idx], 2 * H_SCALE) / H_SCALE]
    if n_obs == 7:
        cols += [(sim.MERGE_X - s.x[idx]) / sim.MERGE_X, np.full(len(idx), min(s.queue_ramp, 3) / 3.0)]
    return np.stack(cols, axis=1).astype(np.float32)


def to_acc(action, v):
    v_target = (np.clip(action, -1.0, 1.0) + 1.0) / 2.0 * V_TARGET_MAX
    return np.clip(K_SPEED * (v_target - v), sim.AV_ACC_MIN, sim.AV_ACC_MAX)


def rollout(seed, policy=None, av_every=10, q_main=2000.0, q_ramp=100.0, record=False, real=None):
    """policy: function (n, 5) observations -> n actions, or None (all vehicles driven by IDM).
    real: realism settings (see ring/sim.py): actuation delay, sensor noise, mixed drivers, weak AV."""
    s = sim.RampSim(seed, q_main, q_ramp, av_every if policy is not None else 0, real=real)
    n_delay = int(round(s.real["delay_s"] / sim.DT))
    pending = deque()                                        # (time step at which it takes effect, targets)
    obs_rng = np.random.default_rng([seed, 7])
    noise_scale = s.real["obs_noise"] * np.array([0.3 / V_SCALE, 0.3 / V_SCALE, 1.0 / H_SCALE, 0, 0, 0, 0])
    n_warm, n_meas = int(WARMUP_S / sim.DT), int(MEASURE_S / sim.DT)
    target = {}                                              # entry time of an AV -> its current action
    sum_v = sum_v2 = n_vt = n_slow = sum_a2 = sys_speed = 0.0
    exited0 = entered0 = 0
    rec = []
    for k in range(n_warm + n_meas):
        if k == n_warm:
            exited0, entered0, s.travel_times = s.n_exited, s.n_entered + s.n_merged, []
            s.n_cmd = s.n_filtered = s.n_hard_brake = 0
            coll0 = s.n_collisions
        cmd = None
        if policy is not None and s.av.any():
            idx = np.nonzero(s.av)[0]
            if k % CTRL_EVERY == 0:
                obs = observe(s, idx, getattr(policy, 'n_obs', 5))
                if noise_scale.any():
                    obs = obs + (noise_scale[:obs.shape[1]] * obs_rng.normal(size=obs.shape)).astype(np.float32)
                act = np.asarray(policy(obs), dtype=float).reshape(-1)
                pending.append((k + n_delay, dict(zip(s.t_in[idx].tolist(), act))))
            while pending and pending[0][0] <= k:
                target = pending.popleft()[1]
            cmd = np.zeros(len(s.x))
            a = np.array([target.get(t, np.nan) for t in s.t_in[idx].tolist()])
            c = to_acc(np.nan_to_num(a), s.v[idx])
            cmd[idx] = np.where(np.isnan(a), sim.AV_ACC_MAX, c)   # AVs that just entered: no command yet
        v_before, ids_before = s.v, s.t_in
        s.step(cmd, tau=sim.DT * CTRL_EVERY)
        if k >= n_warm and len(s.x):
            sys_speed += s.v.sum() / ((len(s.v) + s.queue_main + s.queue_ramp) * sim.V0)
            sum_v += s.v.sum(); sum_v2 += (s.v ** 2).sum(); n_vt += len(s.v); n_slow += (s.v < SLOW).sum()
            if len(s.v) == len(v_before) and np.array_equal(s.t_in, ids_before):
                sum_a2 += (((s.v - v_before) / sim.DT) ** 2).mean()
        if record and k % 5 == 0:
            rec.append((s.t, s.x.copy(), s.v.copy(), s.av.copy(), s.n_exited))
    mean_v = sum_v / max(n_vt, 1)
    out = dict(
        seed=seed, q_main=q_main, q_ramp=q_ramp,
        outflow_vph=(s.n_exited - exited0) / MEASURE_S * 3600.0,            # throughput
        inflow_vph=(s.n_entered + s.n_merged - entered0) / MEASURE_S * 3600.0,
        waiting=s.queue_main + s.queue_ramp,                               # vehicles that could not enter by the end
        mean_speed=mean_v,
        system_speed=sys_speed / n_meas,          # mean speed / 30 m/s, counting vehicles that wait to enter as standing
        speed_std=float(np.sqrt(max(sum_v2 / max(n_vt, 1) - mean_v ** 2, 0.0))),
        frac_slow=n_slow / max(n_vt, 1),                                    # share of vehicle-time below 5 m/s
        travel_time=float(np.mean(s.travel_times)) if s.travel_times else float("nan"),
        rms_acc=float(np.sqrt(sum_a2 / n_meas)),
        filter_rate=s.n_filtered / s.n_cmd if s.n_cmd else float("nan"),
        hard_brake_rate=s.n_hard_brake / s.n_cmd if s.n_cmd else float("nan"),
        collisions=s.n_collisions - coll0,
    )
    if record:
        out["rec"] = rec
    return out

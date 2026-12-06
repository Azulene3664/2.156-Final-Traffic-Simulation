"""Run one two-lane on-ramp episode and return metrics (warm-up 300 s, then 900 s of measurement).

    python ramp2lane/rollout.py        # human-only baseline, with and without lane changing

policy: function (sim, idx) -> actions in [-1, 1] for the AVs with row numbers idx (called every 0.5 s), or None.
The action is a target speed between 0 and V_TARGET_MAX, turned into an acceleration as on the single-lane ramp.
The policy gets the whole simulator, so it can use sim.neighbour_table() (what every vehicle sees around it)
and look up other AVs: this is where information sharing between AVs will go.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim  # noqa: E402

CTRL_EVERY = 5
WARMUP_S, MEASURE_S = 300.0, 900.0
V_TARGET_MAX, K_SPEED = 30.0, 1.0
SLOW = 5.0                                   # vehicles slower than this count as "in a jam"


def to_acc(action, v):
    v_target = (np.clip(action, -1.0, 1.0) + 1.0) / 2.0 * V_TARGET_MAX
    return np.clip(K_SPEED * (v_target - v), sim.AV_ACC_MIN, sim.AV_ACC_MAX)


def rollout(seed, policy=None, av_every=10, q_main=2000.0, q_ramp=600.0, lane_change="mobil", record=False):
    s = sim.TwoLaneSim(seed, q_main, q_ramp, av_every if policy is not None else 0, lane_change)
    n_warm, n_meas = int(WARMUP_S / sim.DT), int(MEASURE_S / sim.DT)
    target = {}                                              # vehicle id -> current action
    sum_v = sum_v2 = n_vt = n_slow = sys_speed = 0.0
    lane_v, lane_n = np.zeros(sim.N_LANES), np.zeros(sim.N_LANES)
    exited0 = entered0 = lc0 = coll0 = 0
    rec = []
    for k in range(n_warm + n_meas):
        if k == n_warm:
            exited0, entered0, s.travel_times = s.n_exited, s.n_entered + s.n_merged, []
            s.n_cmd = s.n_filtered = s.n_hard_brake = 0
            coll0, lc0 = s.n_collisions, s.n_lane_changes
        cmd = None
        if policy is not None and s.av.any():
            idx = np.nonzero(s.av)[0]
            if k % CTRL_EVERY == 0:
                target = dict(zip(s.id[idx].tolist(), np.asarray(policy(s, idx), dtype=float).reshape(-1)))
            a = np.array([target.get(i, np.nan) for i in s.id[idx].tolist()])
            cmd = np.zeros(len(s.x))
            cmd[idx] = np.where(np.isnan(a), sim.AV_ACC_MAX, to_acc(np.nan_to_num(a), s.v[idx]))
        s.step(cmd, tau=sim.DT * CTRL_EVERY)
        if k >= n_warm and len(s.x):
            sys_speed += s.v.sum() / ((len(s.v) + sum(s.queue_main) + s.queue_ramp) * sim.V0)
            sum_v += s.v.sum(); sum_v2 += (s.v ** 2).sum(); n_vt += len(s.v); n_slow += (s.v < SLOW).sum()
            for l in range(sim.N_LANES):
                m = s.lane == l
                lane_v[l] += s.v[m].sum(); lane_n[l] += m.sum()
        if record and k % 5 == 0:
            rec.append((s.t, s.x.copy(), s.v.copy(), s.lane.copy(), s.av.copy()))
    mean_v = sum_v / max(n_vt, 1)
    out = dict(
        seed=seed, q_main=q_main, q_ramp=q_ramp,
        outflow_vph=(s.n_exited - exited0) / MEASURE_S * 3600.0,
        inflow_vph=(s.n_entered + s.n_merged - entered0) / MEASURE_S * 3600.0,
        waiting=sum(s.queue_main) + s.queue_ramp,
        mean_speed=mean_v,
        system_speed=sys_speed / n_meas,          # mean speed / 30 m/s, counting vehicles that wait to enter as standing
        mean_speed_right=lane_v[0] / max(lane_n[0], 1), mean_speed_left=lane_v[1] / max(lane_n[1], 1),
        speed_std=float(np.sqrt(max(sum_v2 / max(n_vt, 1) - mean_v ** 2, 0.0))),
        frac_slow=n_slow / max(n_vt, 1),
        travel_time=float(np.mean(s.travel_times)) if s.travel_times else float("nan"),
        lane_changes_per_h=(s.n_lane_changes - lc0) / MEASURE_S * 3600.0,
        filter_rate=s.n_filtered / s.n_cmd if s.n_cmd else float("nan"),
        hard_brake_rate=s.n_hard_brake / s.n_cmd if s.n_cmd else float("nan"),
        collisions=s.n_collisions - coll0,
    )
    if record:
        out["rec"] = rec
    return out


if __name__ == "__main__":
    keys = ["outflow_vph", "waiting", "mean_speed", "mean_speed_right", "mean_speed_left", "frac_slow", "travel_time",
            "lane_changes_per_h", "collisions"]
    print("human drivers only, 5 seeds, demand 2000 veh/h per lane + 600 veh/h on-ramp")
    print(f"  {'lane change':12s}" + "".join(f"{k:>19s}" for k in keys))
    for lc in (None, "mobil"):
        rs = [rollout(sd, None, lane_change=lc) for sd in range(5)]
        print(f"  {str(lc):12s}" + "".join(f"{np.mean([r[k] for r in rs]):19.2f}" for k in keys))

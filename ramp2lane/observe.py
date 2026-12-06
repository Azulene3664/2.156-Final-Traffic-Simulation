"""Observation of the AVs on the two-lane on-ramp road: what an AV measures itself, and what other AVs tell it.

observe(sim, idx, comm_radius) -> array (len(idx), N_OBS), all entries roughly in [-1, 1] (gaps in 50 m, speeds in 30 m/s).

  OWN (17)      own speed; gap / relative speed to the leader and to the follower in the own lane;
                gap / relative speed of the vehicles that would be ahead / behind after a lane change (other lane);
                whether leader and follower are AVs; 30 s running averages of own speed and gap;
                distance to the merge point; vehicles waiting on the ramp; own lane; number of vehicles on the road.
  MESSAGE (2 x 9 + 1 = 19)
                what the nearest AV ahead and the nearest AV behind (in any lane, within comm_radius metres)
                send: present?, position and speed relative to the receiver, the sender's own gap / relative speed to its
                leader and to its follower, and whether it is in the same lane; plus the number of AVs in range.
                comm_radius = 0 switches the messages off (all zeros): the ablation "no information sharing".

The messages have a fixed size, so linear / small-network controllers tuned by CMA-ES can use them directly. For PPO
the same raw quantities can be fed to a Deep-Sets / attention encoder instead (see sim.neighbour_table()).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim  # noqa: E402

V_SCALE, H_SCALE = 30.0, 50.0
N_OWN, N_MSG = 17, 9
N_OBS = N_OWN + 2 * N_MSG + 1
GAP_CAP = 2 * H_SCALE


def _gap(g):
    return np.minimum(g, GAP_CAP) / H_SCALE


def own_features(s, idx, tab):
    return np.stack([
        s.v[idx] / V_SCALE,
        _gap(tab["lead_gap"][idx]), tab["lead_dv"][idx] / V_SCALE,
        _gap(tab["foll_gap"][idx]), tab["foll_dv"][idx] / V_SCALE,
        _gap(tab["lead_o_gap"][idx]), tab["lead_o_dv"][idx] / V_SCALE,
        _gap(tab["foll_o_gap"][idx]), tab["foll_o_dv"][idx] / V_SCALE,
        tab["lead_is_av"][idx].astype(float), tab["foll_is_av"][idx].astype(float),
        s.avg_v[idx] / V_SCALE, _gap(s.avg_h[idx]),
        (sim.MERGE_X - s.x[idx]) / sim.MERGE_X,
        np.full(len(idx), min(s.queue_ramp, 3) / 3.0),
        s.lane[idx].astype(float),
        np.full(len(idx), len(s.x) / 100.0),                 # how many vehicles are on the road (crowding)
    ], axis=1)


def message_features(s, idx, tab, comm_radius):
    n = len(idx)
    msg = np.zeros((n, 2 * N_MSG + 1))
    if comm_radius <= 0 or n < 2:
        return msg
    ax, av_ = s.x[idx], s.v[idx]
    dx = ax[None, :] - ax[:, None]                           # dx[i, j] = position of AV j relative to AV i
    in_range = (np.abs(dx) <= comm_radius) & ~np.eye(n, dtype=bool)
    msg[:, -1] = in_range.sum(1) / 5.0
    for half, sign in enumerate((+1, -1)):                   # 0: nearest AV ahead, 1: nearest AV behind
        cand = in_range & (sign * dx > 0)
        d = np.where(cand, np.abs(dx), np.inf)
        j = d.argmin(1)
        has = cand.any(1)
        rows = np.nonzero(has)[0]
        if not len(rows):
            continue
        jj = j[rows]
        g = idx[jj]                                          # row numbers of the senders in the simulator
        c = half * N_MSG
        msg[rows, c + 0] = 1.0
        msg[rows, c + 1] = dx[rows, jj] / comm_radius
        msg[rows, c + 2] = (av_[jj] - av_[rows]) / V_SCALE
        msg[rows, c + 3] = _gap(tab["lead_gap"][g])
        msg[rows, c + 4] = tab["lead_dv"][g] / V_SCALE
        msg[rows, c + 5] = _gap(tab["foll_gap"][g])
        msg[rows, c + 6] = tab["foll_dv"][g] / V_SCALE
        msg[rows, c + 7] = (s.lane[g] == s.lane[idx[rows]]).astype(float)
        msg[rows, c + 8] = av_[jj] / V_SCALE
    return msg


def observe(s, idx, comm_radius=200.0):
    tab = s.neighbour_table()
    return np.concatenate([own_features(s, idx, tab), message_features(s, idx, tab, comm_radius)], axis=1).astype(np.float32)


if __name__ == "__main__":                                   # quick self-test
    s = sim.TwoLaneSim(0, av_every=5)
    for _ in range(3000):
        s.step()
    idx = np.nonzero(s.av)[0]
    for R in (0.0, 200.0):
        o = observe(s, idx, R)
        print(f"comm_radius {R:5.0f}: {len(idx)} AVs on the road, observation {o.shape}, "
              f"message part nonzero in {int((np.abs(o[:, N_OWN:]).sum(1) > 0).sum())} rows, max |value| {np.abs(o).max():.2f}")
    print("own features of the first AV:", np.round(observe(s, idx, 200.0)[0, :N_OWN], 2))

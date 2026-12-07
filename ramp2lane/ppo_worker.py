"""Worker-side code of the quick PPO (ramp2lane/ppo_quick.py): runs episodes with a numpy copy of the policy.

Kept free of torch on purpose: every worker process imports this module, and torch costs several hundred MB each.

Policy (numpy copy of the torch Net in ppo_quick.py):  mean action = lin_w . obs + lin_b + MLP(obs)   (before clipping to [-1, 1])
All AVs share one policy. During the recorded part of an episode every AV samples its action, so all of them produce data.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import sim  # noqa: E402
from observe import observe  # noqa: E402
from rollout import CTRL_EVERY, rollout, to_acc  # noqa: E402

LOG_2PI_HALF = 0.9189385332
COLLISION_PENALTY = 1.0          # in units of the scaled reward (see REWARD_SCALE)


def mean_np(P, obs):
    x = obs.astype(np.float64)
    m = x @ P["lin_w"] + P["lin_b"]
    h = np.tanh(x @ P["W1"].T + P["b1"])
    h = np.tanh(h @ P["W2"].T + P["b2"])
    return m + (h @ P["W3"].T + P["b3"])[:, 0]


class NumpyPolicy:
    """Deterministic policy for rollout(): (sim, idx) -> actions in [-1, 1]."""

    def __init__(self, P, comm):
        self.P, self.comm, self.n_in = P, float(comm), len(P["lin_w"])

    def __call__(self, s, idx):
        return np.clip(mean_np(self.P, observe(s, idx, self.comm)[:, :self.n_in]), -1.0, 1.0)


def episode(task):
    """One training episode. Returns the transitions of all AVs during the recorded window.
    reward of a decision = mean over its 5 simulation steps of (sum of speeds / ((cars on road + cars waiting) * 30 m/s)),
    shared by all AVs, times reward_scale; minus COLLISION_PENALTY if a collision happened in that interval."""
    P, comm, seed, av_every, warm_s, horizon_s, std, reward_scale = task
    n_in = len(P["lin_w"])
    s = sim.TwoLaneSim(seed, 2000.0, 600.0, av_every)
    rng = np.random.default_rng([seed, 99])
    n_warm, n_hor = int(warm_s / sim.DT), int(horizon_s / sim.DT)
    O, A, LP, R, AID, DEC = [], [], [], [], [], []
    target, cur, r_acc, coll0, sys_sum, coll_total = {}, [], 0.0, 0, 0.0, 0
    for k in range(n_warm + n_hor):
        rec = k >= n_warm
        cmd = None
        if s.av.any():
            idx = np.nonzero(s.av)[0]
            ids = s.id[idx].tolist()
            if k % CTRL_EVERY == 0:
                obs = observe(s, idx, comm)[:, :n_in]
                mu = mean_np(P, obs)
                if rec:
                    a = mu + std * rng.standard_normal(len(mu))
                    lp = -0.5 * ((a - mu) / std) ** 2 - np.log(std) - LOG_2PI_HALF
                    cur = list(range(len(O), len(O) + len(ids)))
                    O.extend(obs.astype(np.float32)); A.extend(a); LP.extend(lp); R.extend([0.0] * len(ids))
                    AID.extend(ids); DEC.extend([(k - n_warm) // CTRL_EVERY] * len(ids))
                else:
                    a, cur = mu, []
                target = dict(zip(ids, a))
            a_arr = np.array([target.get(i, np.nan) for i in ids])
            cmd = np.zeros(len(s.x))
            cmd[idx] = np.where(np.isnan(a_arr), sim.AV_ACC_MAX, to_acc(np.nan_to_num(a_arr), s.v[idx]))
        elif k % CTRL_EVERY == 0:
            cur = []
        if k == n_warm:
            coll0 = s.n_collisions
        s.step(cmd, tau=sim.DT * CTRL_EVERY)
        if rec and len(s.x):
            step_speed = s.v.sum() / ((len(s.v) + sum(s.queue_main) + s.queue_ramp) * sim.V0)
            r_acc += step_speed
            sys_sum += step_speed
        if rec and k % CTRL_EVERY == CTRL_EVERY - 1 and cur:
            r = reward_scale * r_acc / CTRL_EVERY - (COLLISION_PENALTY if s.n_collisions > coll0 else 0.0)
            for i in cur:
                R[i] = r
        if rec and k % CTRL_EVERY == CTRL_EVERY - 1:
            coll_total += s.n_collisions - coll0
            r_acc, coll0 = 0.0, s.n_collisions
    return dict(obs=np.array(O, dtype=np.float32).reshape(-1, n_in), act=np.array(A), logp=np.array(LP), rew=np.array(R),
                aid=np.array(AID, dtype=np.int64), dec=np.array(DEC, dtype=np.int64), sys=sys_sum / n_hor,
                collisions=coll_total)


def eval_one(task):
    """Deterministic evaluation with the standard rollout() (same protocol as compare.py)."""
    P, comm, seed, av_every = task
    r = rollout(seed, NumpyPolicy(P, comm), av_every=av_every)
    return dict(seed=seed, system_speed=r["system_speed"], mean_speed=r["mean_speed"], outflow_vph=r["outflow_vph"],
                waiting=r["waiting"], collisions=r["collisions"])

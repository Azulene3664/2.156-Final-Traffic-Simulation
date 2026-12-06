"""Simple (learning-free or lightly tuned) controllers for the ring-road AV.

All of them use the same interface as the PPO policy: they read the 5 local observations of
ring/env.py and return a target speed, encoded as an action in [-1, 1]. The target speed goes
through the same speed controller and the same safety filter as the PPO policy.

  PISaturation      "PI with saturation" controller of Stern et al. (2018), constants as in the
                    Flow implementation (flow/controllers/velocity_controllers.py). Local information only.
  FollowerStopper   FollowerStopper of Stern et al. (2018), same source. Needs a desired speed U,
                    which we set from the ring length (so it has more information than the others).
  FixedFraction     holds a fixed fraction of the uniform-flow speed (told the ring length).
  Linear            target speed = linear function of the 5 observations; the 6 weights are tuned
                    with CMA-ES (ring/tune_cma.py). Same information as the PPO policy.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim  # noqa: E402
from env import CTRL_EVERY, H_SCALE, V_SCALE, V_TARGET_MAX  # noqa: E402

DT_CTRL = sim.DT * CTRL_EVERY


def speed_to_action(v_cmd):
    return float(np.clip(2.0 * v_cmd / V_TARGET_MAX - 1.0, -1.0, 1.0))


def unpack(obs):
    v = obs[0] * V_SCALE
    return v, v + obs[1] * V_SCALE, obs[2] * H_SCALE          # own speed, leader speed, gap


class PISaturation:
    def __init__(self, gamma=2.0, g_l=7.0, g_u=30.0, v_catch=1.0, window_s=38.0):
        self.gamma, self.g_l, self.g_u, self.v_catch = gamma, g_l, g_u, v_catch
        self.n_hist = int(window_s / DT_CTRL)
        self.reset()

    def reset(self):
        self.hist, self.v_cmd = [], None

    def __call__(self, obs):
        v, v_lead, dx = unpack(obs)
        if self.v_cmd is None:
            self.v_cmd = v
        self.hist.append(v)
        if len(self.hist) > self.n_hist:
            del self.hist[0]
        dx_s = max(2.0 * (v_lead - v), 4.0)
        v_target = np.mean(self.hist) + self.v_catch * min(max((dx - self.g_l) / (self.g_u - self.g_l), 0.0), 1.0)
        alpha = min(max((dx - dx_s) / self.gamma, 0.0), 1.0)
        beta = 1.0 - 0.5 * alpha
        self.v_cmd = beta * (alpha * v_target + (1.0 - alpha) * v_lead) + (1.0 - beta) * self.v_cmd
        return speed_to_action(self.v_cmd)


class FollowerStopper:
    def __init__(self, v_des):
        self.v_des = v_des

    def __call__(self, obs):
        v, v_lead, dx = unpack(obs)
        dv_minus = min(v_lead - v, 0.0)
        dx_1 = 4.5 + dv_minus ** 2 / (2 * 1.5)
        dx_2 = 5.25 + dv_minus ** 2 / (2 * 1.0)
        dx_3 = 6.0 + dv_minus ** 2 / (2 * 0.5)
        vl = min(max(v_lead, 0.0), self.v_des)
        if dx <= dx_1:
            v_cmd = 0.0
        elif dx <= dx_2:
            v_cmd = vl * (dx - dx_1) / (dx_2 - dx_1)
        elif dx <= dx_3:
            v_cmd = vl + (self.v_des - v) * (dx - dx_2) / (dx_3 - dx_2)
        else:
            v_cmd = self.v_des
        return speed_to_action(v_cmd)


class FixedFraction:
    def __init__(self, ring_length, fraction=0.8):
        self.action = speed_to_action(fraction * sim.equilibrium_speed(ring_length))

    def __call__(self, obs):
        return self.action


class Linear:
    """action = clip(w . obs + b); params = [w1..w5, b]."""
    N_PARAMS = 6

    def __init__(self, params):
        self.p = np.asarray(params, dtype=float)

    def __call__(self, obs):
        return float(np.clip(self.p[:5] @ obs + self.p[5], -1.0, 1.0))


def load_ppo(path):
    """Load a trained PPO policy as a function obs -> action. The schedules stored in the file are
    replaced, so that a model saved under one Python version can be loaded under another."""
    from stable_baselines3 import PPO
    model = PPO.load(path, device="cpu", custom_objects=dict(
        learning_rate=0.0, lr_schedule=lambda _: 0.0, clip_range=lambda _: 0.2))
    f = lambda obs: model.predict(obs, deterministic=True)[0][0]
    cfg = path.replace(".zip", "_config.json")
    if os.path.exists(cfg):                       # ablation runs record their action mode
        import json
        f.action_mode = json.load(open(cfg)).get("action_mode", "speed")
    return f

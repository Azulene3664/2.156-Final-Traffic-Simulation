"""Controllers for the AVs on the on-ramp road. Each maps a batch of observations (n, 5) to n actions
in [-1, 1] (target speed between 0 and V_TARGET_MAX); all AVs share one controller.

  pi_saturation   "PI with saturation" of Stern et al. (2018) with the constants of the Flow
                  implementation. Stateless variant: the 38 s speed history is replaced by the 30 s
                  running average in the observation, and the previous command by the current speed.
  Linear          target speed = linear function of the 5 observations (6 weights, tuned with CMA-ES).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rollout import H_SCALE, V_SCALE, V_TARGET_MAX  # noqa: E402


def speed_to_action(v_cmd):
    return np.clip(2.0 * v_cmd / V_TARGET_MAX - 1.0, -1.0, 1.0)


def pi_saturation(obs, gamma=2.0, g_l=7.0, g_u=30.0, v_catch=1.0):
    v, v_lead, dx, v_avg = obs[:, 0] * V_SCALE, (obs[:, 0] + obs[:, 1]) * V_SCALE, obs[:, 2] * H_SCALE, obs[:, 3] * V_SCALE
    dx_s = np.maximum(2.0 * (v_lead - v), 4.0)
    v_target = v_avg + v_catch * np.clip((dx - g_l) / (g_u - g_l), 0.0, 1.0)
    alpha = np.clip((dx - dx_s) / gamma, 0.0, 1.0)
    beta = 1.0 - 0.5 * alpha
    return speed_to_action(beta * (alpha * v_target + (1.0 - alpha) * v_lead) + (1.0 - beta) * v)


class Linear:
    """action = clip(w . obs + b). 6 parameters with the local observation, 8 with the merge-aware one."""

    def __init__(self, params):
        self.p = np.asarray(params, dtype=float)
        self.n_obs = len(self.p) - 1

    def __call__(self, obs):
        return np.clip(obs @ self.p[:-1] + self.p[-1], -1.0, 1.0)


class SmallNet:
    """One hidden layer of HIDDEN tanh units; all weights are tuned with CMA-ES (no gradients)."""
    HIDDEN = 8

    def __init__(self, params, n_obs=None):
        p = np.asarray(params, dtype=float)
        H = self.HIDDEN
        self.n_obs = n_obs or (len(p) - 2 * H - 1) // H
        n = self.n_obs
        self.W1, self.b1 = p[:n * H].reshape(H, n), p[n * H:n * H + H]
        self.w2, self.b2 = p[n * H + H:n * H + 2 * H], p[-1]

    @classmethod
    def n_params(cls, n_obs):
        return n_obs * cls.HIDDEN + 2 * cls.HIDDEN + 1

    def __call__(self, obs):
        return np.clip(np.tanh(obs @ self.W1.T + self.b1) @ self.w2 + self.b2, -1.0, 1.0)


def make(kind, params):
    return SmallNet(params) if kind == "net" else Linear(params)

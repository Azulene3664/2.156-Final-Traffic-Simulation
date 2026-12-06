"""Controllers for the AVs on the two-lane on-ramp road. A controller is a callable (sim, idx) -> actions in [-1, 1]
(target speed between 0 and V_TARGET_MAX), called for all AVs at once (row numbers idx). All AVs share one controller.

  fixed_target    constant target speed
  pi_saturation   "PI with saturation" of Stern et al. (2018), stateless variant (as in ramp/controllers.py);
                  uses only the leader in the own lane
  Linear          target speed = linear function of the observation (observe.py). comm_radius = 0: only the 17 own
                  features (18 weights); comm_radius > 0: own features + messages from other AVs (37 weights)
  SmallNet        one hidden layer of 8 tanh units on the same inputs, weights tuned with CMA-ES
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from observe import H_SCALE, N_OBS, N_OWN, V_SCALE, observe  # noqa: E402
from rollout import V_TARGET_MAX  # noqa: E402


def speed_to_action(v_cmd):
    return np.clip(2.0 * v_cmd / V_TARGET_MAX - 1.0, -1.0, 1.0)


def fixed_target(v_target=20.0):
    return lambda sim, idx: np.full(len(idx), speed_to_action(v_target))


def pi_saturation(gamma=2.0, g_l=7.0, g_u=30.0, v_catch=1.0):
    def policy(sim, idx):
        obs = observe(sim, idx, 0.0)
        v, dx, v_avg = obs[:, 0] * V_SCALE, obs[:, 1] * H_SCALE, obs[:, 11] * V_SCALE
        v_lead = v + obs[:, 2] * V_SCALE
        dx_s = np.maximum(2.0 * (v_lead - v), 4.0)
        v_target = v_avg + v_catch * np.clip((dx - g_l) / (g_u - g_l), 0.0, 1.0)
        alpha = np.clip((dx - dx_s) / gamma, 0.0, 1.0)
        beta = 1.0 - 0.5 * alpha
        return speed_to_action(beta * (alpha * v_target + (1.0 - alpha) * v_lead) + (1.0 - beta) * v)
    return policy


def n_inputs(comm_radius):
    return N_OBS if comm_radius > 0 else N_OWN


class Linear:
    def __init__(self, params, comm_radius):
        self.p, self.comm_radius = np.asarray(params, dtype=float), float(comm_radius)
        assert len(self.p) == n_inputs(comm_radius) + 1

    def __call__(self, sim, idx):
        obs = observe(sim, idx, self.comm_radius)[:, :n_inputs(self.comm_radius)]
        return np.clip(obs @ self.p[:-1] + self.p[-1], -1.0, 1.0)


class SmallNet:
    HIDDEN = 8

    def __init__(self, params, comm_radius):
        p, H, n = np.asarray(params, dtype=float), self.HIDDEN, n_inputs(comm_radius)
        assert len(p) == self.n_params(comm_radius)
        self.comm_radius = float(comm_radius)
        self.W1, self.b1 = p[:n * H].reshape(H, n), p[n * H:n * H + H]
        self.w2, self.b2 = p[n * H + H:n * H + 2 * H], p[-1]

    @classmethod
    def n_params(cls, comm_radius):
        return n_inputs(comm_radius) * cls.HIDDEN + 2 * cls.HIDDEN + 1

    def __call__(self, sim, idx):
        obs = observe(sim, idx, self.comm_radius)[:, :n_inputs(self.comm_radius)]
        return np.clip(np.tanh(obs @ self.W1.T + self.b1) @ self.w2 + self.b2, -1.0, 1.0)


def n_params(kind, comm_radius):
    return SmallNet.n_params(comm_radius) if kind == "net" else n_inputs(comm_radius) + 1


def make(kind, params, comm_radius):
    return (SmallNet if kind == "net" else Linear)(params, comm_radius)

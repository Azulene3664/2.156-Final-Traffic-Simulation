"""Gymnasium environment for the on-ramp road: PPO with one policy shared by all AVs.

The learner controls one AV (the "ego", the AV that entered most recently; when it leaves the road
the next one takes over). All other AVs are driven by a copy of the current policy, which the
training script refreshes after every policy update. Observation and action are those of
ramp/rollout.py. Reward: the system speed (mean speed of all vehicles, vehicles waiting to enter
count as standing), so it is shared by all AVs and holding traffic back at the entrance does not pay.
Episode: a warm-up of random length (0-600 s, so that both free flow and the congested state are
seen), then 300 s.
"""
import os
import sys

import gymnasium as gym
import numpy as np
from gymnasium import spaces

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim  # noqa: E402
from rollout import CTRL_EVERY, V_TARGET_MAX, observe, to_acc  # noqa: E402

HORIZON_S, WARMUP_RANGE = 300.0, (0.0, 600.0)


class MLP:
    """Numpy copy of the actor of a Stable-Baselines3 MlpPolicy (tanh layers, mean action)."""

    def __init__(self, weights):
        self.w = weights
        self.n_obs = weights[0][0].shape[1]

    def __call__(self, obs):
        x = obs
        for W, b in self.w[:-1]:
            x = np.tanh(x @ W.T + b)
        W, b = self.w[-1]
        return np.clip(x @ W.T + b, -1.0, 1.0).reshape(-1)


def actor_weights(model):
    sd = {k: v.detach().cpu().numpy() for k, v in model.policy.state_dict().items()}
    layers = sorted({k.split(".")[2] for k in sd if k.startswith("mlp_extractor.policy_net")}, key=int)
    w = [(sd[f"mlp_extractor.policy_net.{i}.weight"], sd[f"mlp_extractor.policy_net.{i}.bias"]) for i in layers]
    return w + [(sd["action_net.weight"], sd["action_net.bias"])]


class RampEnv(gym.Env):
    def __init__(self, seed=None, q_main=2000.0, q_ramp=400.0, av_every=10, n_obs=5):
        super().__init__()
        self.rng = np.random.default_rng(seed)
        self.cfg = dict(q_main=q_main, q_ramp=q_ramp, av_every=av_every)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(-5.0, 5.0, shape=(n_obs,), dtype=np.float32)
        self.n_obs = n_obs
        self.n_decisions = int(HORIZON_S / (sim.DT * CTRL_EVERY))
        self.others = None

    def set_weights(self, weights):
        self.others = MLP(weights)

    def _advance(self, ego_action=None):
        """One decision interval for all AVs. Returns the mean system speed."""
        s = self.sim
        idx = np.nonzero(s.av)[0]
        ids = s.t_in[idx]
        act = np.zeros(0)
        if len(idx):
            act = self.others(observe(s, idx, self.n_obs)) if self.others is not None else np.full(len(idx), 1.0 / 3.0)
            if ego_action is not None and self.ego in ids:
                act[np.nonzero(ids == self.ego)[0][0]] = ego_action
        target = dict(zip(ids.tolist(), act))
        r = 0.0
        for _ in range(CTRL_EVERY):
            cmd = None
            if s.av.any():
                j = np.nonzero(s.av)[0]
                a = np.array([target.get(t, np.nan) for t in s.t_in[j].tolist()])
                cmd = np.zeros(len(s.x))
                cmd[j] = np.where(np.isnan(a), sim.AV_ACC_MAX, to_acc(np.nan_to_num(a), s.v[j]))
            s.step(cmd, tau=sim.DT * CTRL_EVERY)
            r += s.v.sum() / (max(len(s.v) + s.queue_main + s.queue_ramp, 1) * sim.V0)
        return r / CTRL_EVERY

    def _obs(self):
        s = self.sim
        idx = np.nonzero(s.av)[0]
        if len(idx) == 0:
            self.ego = None
            return np.zeros(self.n_obs, dtype=np.float32)
        if self.ego not in s.t_in[idx]:
            self.ego = s.t_in[idx[-1]]                       # the AV that entered most recently
        return observe(s, idx[s.t_in[idx] == self.ego], self.n_obs)[0]

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.sim = sim.RampSim(int(self.rng.integers(1 << 30)), **self.cfg)
        self.ego = None
        for _ in range(int(self.rng.uniform(*WARMUP_RANGE) / (sim.DT * CTRL_EVERY))):
            self._advance()
        self.k = 0
        return self._obs(), {}

    def step(self, action):
        reward = self._advance(float(action[0]))
        self.k += 1
        collided = self.sim.n_collisions > 0
        return self._obs(), 0.0 if collided else float(reward), collided, self.k >= self.n_decisions, {}

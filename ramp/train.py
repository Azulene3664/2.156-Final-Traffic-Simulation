"""Train the shared AV policy for the on-ramp road with PPO.

    python ramp/train.py --steps 3000000 --seed 1 --out models/ramp/ppo_seed1
"""
import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor  # noqa: E402

from env import MLP, RampEnv, actor_weights  # noqa: E402
from rollout import V_TARGET_MAX, rollout  # noqa: E402


class Sync(BaseCallback):
    """Copies the current policy to the other AVs before every rollout, and writes the training log."""

    def __init__(self, path):
        super().__init__()
        self.path, self.rows = path, []

    def _on_step(self):
        return True

    def _on_rollout_start(self):
        self.training_env.env_method("set_weights", actor_weights(self.model))

    def _on_rollout_end(self):
        buf = self.model.ep_info_buffer
        if buf:
            self.rows.append((self.num_timesteps, float(np.mean([e["r"] for e in buf]))))
            with open(self.path, "w", newline="") as f:
                w = csv.writer(f); w.writerow(["timesteps", "ep_rew_mean"]); w.writerows(self.rows)


def make_env(rank, seed, cfg, n_obs):
    return lambda: RampEnv(seed=seed * 1000 + rank, n_obs=n_obs, **cfg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3_000_000)
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--q_main", type=float, default=2000.0)
    ap.add_argument("--q_ramp", type=float, default=400.0)
    ap.add_argument("--av_every", type=int, default=10)
    ap.add_argument("--n_obs", type=int, choices=[5, 7], default=5, help="7 = merge-aware observation")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "models", "ramp", "ppo"))
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    cfg = dict(q_main=args.q_main, q_ramp=args.q_ramp, av_every=args.av_every)

    venv = VecMonitor(SubprocVecEnv([make_env(i, args.seed, cfg, args.n_obs) for i in range(args.envs)]))
    model = PPO("MlpPolicy", venv, learning_rate=lambda frac: args.lr * max(frac, 0.1), n_steps=1200, batch_size=1200, n_epochs=10,
                gamma=0.999, gae_lambda=0.97, ent_coef=0.0,
                policy_kwargs=dict(net_arch=[32, 32], log_std_init=-2.0), seed=args.seed, verbose=0)
    import torch
    with torch.no_grad():                                   # same start as the CMA-ES search: target speed 20 m/s
        model.policy.action_net.bias.fill_(2.0 * 20.0 / V_TARGET_MAX - 1.0)
    log = Sync(args.out + "_trainlog.csv")
    model.learn(total_timesteps=args.steps, callback=log)
    model.save(args.out)
    venv.close()
    print(f"trained {log.rows[-1][0]} decisions | mean episode return {log.rows[0][1]:.1f} -> {log.rows[-1][1]:.1f} | saved {args.out}.zip")
    policy = MLP(actor_weights(model))
    hum = [rollout(1000 + s, None, **cfg) for s in range(5)]
    av = [rollout(1000 + s, policy, **cfg) for s in range(5)]
    m = lambda rs, k: np.mean([r[k] for r in rs])
    print("validation (seeds 1000-1004), human -> AVs: " + " | ".join(
        f"{k} {m(hum, k):.2f} -> {m(av, k):.2f}" for k in ("system_speed", "outflow_vph", "mean_speed", "travel_time", "collisions")))


if __name__ == "__main__":
    main()

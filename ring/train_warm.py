"""PPO on the ring, warm-started from the CMA-ES-tuned linear controller.

    python ring/train_warm.py --linear models/repeat/ring_linear_cma_seed1.json --seed 1 --out models/warm/ring_ppo_warm_seed1

Three stages:
  1. imitation: the policy network is fitted to the actions of the linear controller on states
     visited by that controller (with exploration noise) -> saved as <out>_imitation.zip
  2. critic warm-up: PPO runs with the policy frozen, so that the value function is learned first
  3. fine-tuning: ordinary PPO with a small learning rate and small exploration noise -> <out>.zip
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor  # noqa: E402

import sim  # noqa: E402
from controllers import Linear  # noqa: E402
from env import CTRL_EVERY, HORIZON_S, RingEnv, observe, to_acc  # noqa: E402
from rollout import rollout, warm_up  # noqa: E402
from train import Log, make_env  # noqa: E402


def imitation_data(linear, rng, n_runs=60):
    """States visited when the AV follows the linear controller with random perturbations."""
    obs = []
    for _ in range(n_runs):
        s = warm_up(rng.uniform(205, 295), int(rng.integers(1 << 30)), warmup_s=rng.uniform(50, 400))
        noise = rng.choice([0.0, 0.1, 0.3])
        for k in range(int(HORIZON_S / sim.DT)):
            if k % CTRL_EVERY == 0:
                o = observe(s)
                obs.append(o)
                action = float(np.clip(linear(o) + noise * rng.normal(), -1, 1))
            s.step(to_acc(action, s.v[s.av]), tau=sim.DT * CTRL_EVERY)
    obs = np.array(obs, dtype=np.float32)
    return obs, np.array([linear(o) for o in obs], dtype=np.float32)


def actor_params(model):
    p = model.policy
    return list(p.mlp_extractor.policy_net.parameters()) + list(p.action_net.parameters()) + [p.log_std]


def validate(model, label):
    policy = lambda obs: model.predict(obs, deterministic=True)[0][0]
    rows = []
    for L in (220, 230, 240, 250, 260, 270):
        rs = [rollout(L, 1000 + s, policy) for s in range(5)]
        rows.append(f"{L}: {np.mean([r['mean_speed'] for r in rs]):.2f} ({sum(r['wave_removed'] for r in rs)}/5)")
    print(f"{label} | validation seeds 1000-1004, mean speed (waves removed): " + " | ".join(rows), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--linear", default=os.path.join(ROOT, "models", "repeat", "ring_linear_cma_seed1.json"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--critic_steps", type=int, default=300_000)
    ap.add_argument("--steps", type=int, default=2_000_000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--log_std", type=float, default=-2.5)
    ap.add_argument("--out", default=os.path.join(ROOT, "models", "warm", "ring_ppo_warm"))
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.manual_seed(args.seed)

    venv = VecMonitor(SubprocVecEnv([make_env(i, args.seed, 0.5) for i in range(args.envs)]))
    model = PPO("MlpPolicy", venv, learning_rate=args.lr, n_steps=1200, batch_size=1200, n_epochs=10,
                gamma=0.999, gae_lambda=0.97, ent_coef=0.0,
                policy_kwargs=dict(net_arch=[32, 32], log_std_init=args.log_std), seed=args.seed, verbose=0)

    # 1. imitation
    linear = Linear(json.load(open(args.linear))["params"])
    X, Y = imitation_data(linear, np.random.default_rng(args.seed))
    X, Y = torch.as_tensor(X), torch.as_tensor(Y)
    net = lambda x: model.policy.action_net(model.policy.mlp_extractor.policy_net(x)).squeeze(-1)
    opt = torch.optim.Adam(list(model.policy.mlp_extractor.policy_net.parameters()) + list(model.policy.action_net.parameters()), lr=3e-3)
    for it in range(3000):
        idx = torch.randint(0, len(X), (512,))
        loss = ((net(X[idx]) - Y[idx]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    print(f"imitation: {len(X)} states, final loss {loss.item():.5f}", flush=True)
    model.save(args.out + "_imitation")
    validate(model, "after imitation ")

    # 2. critic warm-up (policy frozen)
    for p in actor_params(model):
        p.requires_grad_(False)
    model.learn(total_timesteps=args.critic_steps)
    for p in actor_params(model):
        p.requires_grad_(True)

    # 3. fine-tuning
    log = Log(args.out + "_trainlog.csv")
    model.learn(total_timesteps=args.steps, callback=log, reset_num_timesteps=True)
    model.save(args.out)
    venv.close()
    print(f"fine-tuning: mean episode return {log.rows[0][1]:.0f} -> {log.rows[-1][1]:.0f} (max {max(r[1] for r in log.rows):.0f})")
    validate(model, "after fine-tuning")


if __name__ == "__main__":
    main()

"""A quick PPO for the two-lane on-ramp road, started from the CMA-ES solution.

    python ramp2lane/ppo_quick.py --comm 0   --init models/ramp2lane_av20/linear_comm0_seed1.json   --av_every 5 --out models/ramp2lane_av20/ppo_comm0_seed1
    python ramp2lane/ppo_quick.py --comm 200 --init models/ramp2lane_av20/linear_comm200_seed1.json --av_every 5 --out models/ramp2lane_av20/ppo_comm200_seed1

Why it is quicker than a PPO from scratch:
  * the policy is  linear rule (initialised to the CMA-ES weights) + small MLP correction (last layer initialised to 0),
    so training starts at the CMA-ES score and PPO only has to find what is still missing;
  * every AV on the road produces training data (about 7 AVs at 20 % share), all with one shared policy and a shared
    reward (system speed), instead of a single "ego" vehicle;
  * short episodes (random warm-up 100-300 s, then 150 s recorded), several processes, numpy-only workers.
--comm 0 and --comm 200 start from the linear rules of the same tuning seed, so the only difference between them is
whether the network sees the messages of other AVs.

Critic: its own MLP on the AV's observation (decentralised). GAE along every AV's own trajectory; where a trajectory ends
(AV left the road / end of episode) the value of its last observation is used as the bootstrap (truncation).
"""
import argparse
import csv
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from ppo_worker import episode, eval_one  # noqa: E402  (numpy only)


def build(n_in, lin, hidden=32):
    import torch
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(n_in, 1)
            self.mlp = nn.Sequential(nn.Linear(n_in, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))
            self.value = nn.Sequential(nn.Linear(n_in, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
            with torch.no_grad():
                self.lin.weight.copy_(torch.tensor(lin[:-1], dtype=torch.float32).reshape(1, -1))
                self.lin.bias.fill_(float(lin[-1]))
                self.mlp[-1].weight.zero_(); self.mlp[-1].bias.zero_()

        def mean(self, x):
            return (self.lin(x) + self.mlp(x)).squeeze(-1)

    return Net()


def to_numpy(net):
    sd = {k: v.detach().cpu().numpy().astype(np.float64) for k, v in net.state_dict().items()}
    return dict(lin_w=sd["lin.weight"][0], lin_b=float(sd["lin.bias"][0]), W1=sd["mlp.0.weight"], b1=sd["mlp.0.bias"],
                W2=sd["mlp.2.weight"], b2=sd["mlp.2.bias"], W3=sd["mlp.4.weight"], b3=sd["mlp.4.bias"])


def gae(batch, values, gamma, lam):
    """Advantages and returns, computed along every AV's own trajectory."""
    n = len(values)
    adv, ret = np.zeros(n), np.zeros(n)
    order = np.lexsort((batch["dec"], batch["aid_global"]))          # sort by AV, then by decision
    aid, dec = batch["aid_global"][order], batch["dec"][order]
    r, v = batch["rew"][order], values[order]
    a_s = np.zeros(n)
    i = n - 1
    while i >= 0:
        j = i                                                        # last sample of this trajectory
        last_gae, next_v = 0.0, v[j]                                 # bootstrap: value of the last observation
        while j >= 0 and aid[j] == aid[i]:
            if j < i and dec[j + 1] != dec[j] + 1:                   # gap (AV not controlled for a while): restart
                last_gae, next_v = 0.0, v[j + 1]
            delta = r[j] + gamma * next_v - v[j]
            last_gae = delta + gamma * lam * last_gae
            a_s[j], next_v = last_gae, v[j]
            j -= 1
        i = j
    adv[order] = a_s
    ret = adv + values
    return adv, ret


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--comm", type=float, default=0.0)
    ap.add_argument("--init", required=True, help="json of the CMA-ES linear controller (same --comm) to start from")
    ap.add_argument("--av_every", type=int, default=5)
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--episodes", type=int, default=16, help="episodes per iteration")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3, help="learning rate of the MLP and the critic")
    ap.add_argument("--lin_lr", type=float, default=1e-4, help="learning rate of the linear part (small: it is already tuned)")
    ap.add_argument("--std", type=float, default=0.15)
    ap.add_argument("--std_end", type=float, default=0.05)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--warm", type=float, nargs=2, default=(100.0, 300.0))
    ap.add_argument("--horizon", type=float, default=150.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--eval_every", type=int, default=10)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    rng = np.random.default_rng(args.seed)

    d = json.load(open(args.init))
    assert float(d["comm_radius"]) == args.comm, "init file was tuned with a different communication radius"
    lin = np.array(d["params"])
    n_in = len(lin) - 1
    net = build(n_in, lin)
    opt = torch.optim.Adam([dict(params=list(net.lin.parameters()), lr=args.lin_lr),
                            dict(params=list(net.mlp.parameters()) + list(net.value.parameters()), lr=args.lr)])
    log, t0, best, best_P = [], time.time(), -1.0, None
    EVAL_SEEDS = list(range(1000, 1005))

    with Pool(args.procs) as pool:
        def evaluate(P):
            r = pool.map(eval_one, [(P, args.comm, s, args.av_every) for s in EVAL_SEEDS])
            return float(np.mean([x["system_speed"] if not x["collisions"] else 0.0 for x in r]))

        v0 = evaluate(to_numpy(net))
        print(f"iter   0  validation system speed {v0:.3f}  (the CMA-ES starting point)", flush=True)
        best, best_P = v0, to_numpy(net)
        for it in range(1, args.iters + 1):
            frac = (it - 1) / max(args.iters - 1, 1)
            std = args.std + (args.std_end - args.std) * frac
            P = to_numpy(net)
            tasks = [(P, args.comm, int(rng.integers(1 << 30)), args.av_every, float(rng.uniform(*args.warm)), args.horizon, std, 1.0)
                     for _ in range(args.episodes)]
            eps = pool.map(episode, tasks)
            batch = {k: np.concatenate([e[k] for e in eps]) for k in ("obs", "act", "logp", "rew", "dec")}
            batch["aid_global"] = np.concatenate([e["aid"] + 100000 * i for i, e in enumerate(eps)])
            obs, act, old_lp = (torch.tensor(batch[k], dtype=torch.float32) for k in ("obs", "act", "logp"))
            with torch.no_grad():
                values = net.value(obs).squeeze(-1).numpy().astype(np.float64)
            adv, ret = gae(batch, values, args.gamma, args.lam)
            adv_t = torch.tensor((adv - adv.mean()) / (adv.std() + 1e-8), dtype=torch.float32)
            ret_t = torch.tensor(ret, dtype=torch.float32)
            n = len(obs)
            for _ in range(8):                                       # PPO epochs
                perm = torch.randperm(n)
                for mb in perm.split(2048):
                    mu = net.mean(obs[mb])
                    lp = -0.5 * ((act[mb] - mu) / std) ** 2 - np.log(std) - 0.9189385
                    ratio = torch.exp(lp - old_lp[mb])
                    pg = -torch.min(ratio * adv_t[mb], torch.clamp(ratio, 0.8, 1.2) * adv_t[mb]).mean()
                    vf = 0.5 * ((net.value(obs[mb]).squeeze(-1) - ret_t[mb]) ** 2).mean()
                    opt.zero_grad(); (pg + vf).backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                    opt.step()
            tr = float(np.mean([e["sys"] for e in eps]))
            row = dict(iter=it, samples=n, train_sys=tr, collisions=int(sum(e["collisions"] for e in eps)), val=np.nan, std=std,
                       seconds=time.time() - t0)
            if it % args.eval_every == 0 or it == args.iters:
                row["val"] = evaluate(to_numpy(net))
                if row["val"] > best:
                    best, best_P = row["val"], to_numpy(net)
            log.append(row)
            print(f"iter {it:3d}  samples {n:6d}  train system speed {tr:.3f}  coll {row['collisions']}"
                  + (f"  validation {row['val']:.3f}  (best {best:.3f})" if not np.isnan(row["val"]) else "") + f"  [{row['seconds']:.0f} s]", flush=True)

    P_final = to_numpy(net)
    out = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in best_P.items()}
    json.dump(dict(policy=out, comm_radius=args.comm, init=args.init, av_every=args.av_every, validation_best=best, validation_start=v0,
                   iters=args.iters, episodes=args.episodes, seed=args.seed,
                   final_policy={k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in P_final.items()}), open(args.out + ".json", "w"), indent=1)
    with open(args.out + "_trainlog.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0])); w.writeheader(); w.writerows(log)
    print(f"saved {args.out}.json | validation {v0:.3f} (start) -> best {best:.3f} | {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()

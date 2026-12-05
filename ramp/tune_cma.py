"""Tune the linear AV controller for the on-ramp road with CMA-ES.

    python ramp/tune_cma.py --seed 1 --out models/ramp/linear_cma_seed1.json

Objective: "system speed" = mean speed of all vehicles, counting vehicles that are waiting to enter
as standing (so that holding traffic back at the entrance does not pay). Training seeds 2000+,
validation seeds 1000-1004, test seeds 0-9.
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from controllers import SmallNet, make  # noqa: E402
from rollout import V_TARGET_MAX, rollout  # noqa: E402

TRAIN_SEEDS = (2000, 2001, 2002, 2003, 2004, 2005)
CFG = {}
KIND = ["linear"]


def score_one(args):
    params, seed = args
    r = rollout(seed, make(KIND[0], params), **CFG)
    return 0.0 if r["collisions"] else r["system_speed"]


def init(cfg, kind):
    CFG.update(cfg)
    KIND[0] = kind


def main():
    import cma
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--gens", type=int, default=50)
    ap.add_argument("--popsize", type=int, default=16)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--q_main", type=float, default=2000.0)
    ap.add_argument("--q_ramp", type=float, default=400.0)
    ap.add_argument("--av_every", type=int, default=10)
    ap.add_argument("--kind", choices=["linear", "net"], default="linear")
    ap.add_argument("--n_obs", type=int, choices=[5, 7], default=5)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "models", "ramp", "linear_cma.json"))
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    cfg = dict(q_main=args.q_main, q_ramp=args.q_ramp, av_every=args.av_every)

    n = SmallNet.n_params(args.n_obs) if args.kind == "net" else args.n_obs + 1
    x0 = [0.0] * (n - 1) + [2.0 * 20.0 / V_TARGET_MAX - 1.0]     # start: constant target speed of 20 m/s
    es = cma.CMAEvolutionStrategy(x0, 0.3, dict(seed=args.seed, popsize=args.popsize, verbose=-9))
    log = []
    with Pool(args.procs, initializer=init, initargs=(cfg, args.kind)) as pool:
        for g in range(args.gens):
            xs = es.ask()
            f = np.array(pool.map(score_one, [(x, s) for x in xs for s in TRAIN_SEEDS])).reshape(len(xs), -1).mean(1)
            es.tell(xs, list(-f))
            log.append((g, float(f.max()), float(f.mean())))
            if g % 10 == 0 or g == args.gens - 1:
                print(f"gen {g:3d}  best {f.max():.3f}  mean {f.mean():.3f}", flush=True)
        best = es.result.xfavorite
        val = pool.map(score_one, [(best, 1000 + s) for s in range(5)])
    n = args.gens * args.popsize * len(TRAIN_SEEDS)
    json.dump(dict(params=list(map(float, best)), kind=args.kind, n_obs=args.n_obs, seed=args.seed, rollouts=n, validation_score=float(np.mean(val)), log=log, **cfg),
              open(args.out, "w"), indent=1)
    print(f"saved {args.out} | {n} rollouts | validation {np.mean(val):.3f} | params {np.round(best, 3)}")


if __name__ == "__main__":
    main()

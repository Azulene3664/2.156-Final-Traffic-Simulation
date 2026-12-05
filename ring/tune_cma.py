"""Tune the 6 weights of the linear controller (ring/controllers.py) with CMA-ES.

    python ring/tune_cma.py --seed 1 --out models/ring_linear_cma_seed1.json

Objective: the PPO reward without the acceleration term, i.e. (mean speed - 0.5 x spread of speeds)
divided by the uniform-flow speed, averaged over the 300 s control period and over ring lengths
220-270 m (the PPO training range). Training seeds are 2000+, validation seeds 1000-1004; the
report uses test seeds 0-9.
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import sim  # noqa: E402
from controllers import Linear  # noqa: E402
from env import V_TARGET_MAX  # noqa: E402
from rollout import rollout, warm_up  # noqa: E402

LENGTHS = (220, 230, 240, 250, 260, 270)
TRAIN_SEEDS = (2000, 2001)
_cache = {}


def score_one(args):
    params, L, seed = args
    if (L, seed) not in _cache:
        _cache[(L, seed)] = warm_up(L, seed)
    r = rollout(L, seed, Linear(params), state=_cache[(L, seed)])
    if r["collided"]:
        return 0.0
    return (r["ctrl_speed"] - 0.5 * r["ctrl_spread"]) / sim.equilibrium_speed(L)


def main():
    import cma
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--gens", type=int, default=60)
    ap.add_argument("--popsize", type=int, default=16)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "models", "ring_linear_cma.json"))
    args = ap.parse_args()

    x0 = [0, 0, 0, 0, 0, 2.0 * 2.5 / V_TARGET_MAX - 1.0]        # same cautious start as PPO: target 2.5 m/s
    es = cma.CMAEvolutionStrategy(x0, 0.3, dict(seed=args.seed, popsize=args.popsize, verbose=-9))
    tasks = [(L, s) for L in LENGTHS for s in TRAIN_SEEDS]
    log = []
    with Pool(args.procs) as pool:
        for g in range(args.gens):
            xs = es.ask()
            scores = pool.map(score_one, [(x, L, s) for x in xs for (L, s) in tasks])
            f = np.array(scores).reshape(len(xs), len(tasks)).mean(1)
            es.tell(xs, list(-f))
            log.append((g, float(f.max()), float(f.mean())))
            if g % 10 == 0 or g == args.gens - 1:
                print(f"gen {g:3d}  best {f.max():.3f}  mean {f.mean():.3f}", flush=True)
        best = es.result.xfavorite                               # mean of the search distribution
        val = pool.map(score_one, [(best, L, 1000 + s) for L in LENGTHS for s in range(5)])
    n_evals = args.gens * args.popsize * len(tasks)
    json.dump(dict(params=list(map(float, best)), seed=args.seed, rollouts=n_evals,
                   decisions=n_evals * 600, validation_score=float(np.mean(val)), log=log), open(args.out, "w"), indent=1)
    print(f"saved {args.out} | {n_evals} rollouts | validation score {np.mean(val):.3f} | params {np.round(best, 3)}")


if __name__ == "__main__":
    main()

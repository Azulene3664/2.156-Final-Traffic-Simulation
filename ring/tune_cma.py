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
# --robust: tune over several realism conditions (see ring/sim.py); the score counts first whether the
# wave is removed (like counting completed courses), then the speed
ROBUST_CONDITIONS = ({}, dict(delay_s=1.0), dict(obs_noise=1.0, driver_spread=0.25),
                     dict(delay_s=0.5, obs_noise=1.0, driver_spread=0.25, weak_av=True))
ROBUST = [False]


def score_one(args):
    params, L, seed, c = args
    real = ROBUST_CONDITIONS[c]
    if (L, seed, c) not in _cache:
        _cache[(L, seed, c)] = warm_up(L, seed, real=real)
    r = rollout(L, seed, Linear(params), state=_cache[(L, seed, c)], real=real)
    if r["collided"]:
        return 0.0
    quality = (r["ctrl_speed"] - 0.5 * r["ctrl_spread"]) / sim.equilibrium_speed(L)
    return float(r["wave_removed"]) + quality if ROBUST[0] else quality


def init(robust):
    ROBUST[0] = robust


def main():
    import cma
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--gens", type=int, default=60)
    ap.add_argument("--popsize", type=int, default=16)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--robust", action="store_true", help="tune over several realism conditions")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "models", "ring_linear_cma.json"))
    args = ap.parse_args()

    x0 = [0, 0, 0, 0, 0, 2.0 * 2.5 / V_TARGET_MAX - 1.0]        # same cautious start as PPO: target 2.5 m/s
    es = cma.CMAEvolutionStrategy(x0, 0.3, dict(seed=args.seed, popsize=args.popsize, verbose=-9))
    conds = range(len(ROBUST_CONDITIONS)) if args.robust else [0]
    tasks = [(L, s, c) for L in LENGTHS for s in TRAIN_SEEDS for c in conds]
    log = []
    with Pool(args.procs, initializer=init, initargs=(args.robust,)) as pool:
        for g in range(args.gens):
            xs = es.ask()
            scores = pool.map(score_one, [(x, L, s, c) for x in xs for (L, s, c) in tasks])
            f = np.array(scores).reshape(len(xs), len(tasks)).mean(1)
            es.tell(xs, list(-f))
            log.append((g, float(f.max()), float(f.mean())))
            if g % 10 == 0 or g == args.gens - 1:
                print(f"gen {g:3d}  best {f.max():.3f}  mean {f.mean():.3f}", flush=True)
        best = es.result.xfavorite                               # mean of the search distribution
        val = pool.map(score_one, [(best, L, 1000 + s, c) for L in LENGTHS for s in range(5) for c in conds])
    n_evals = args.gens * args.popsize * len(tasks)
    json.dump(dict(params=list(map(float, best)), robust=args.robust, seed=args.seed, rollouts=n_evals,
                   decisions=n_evals * 600, validation_score=float(np.mean(val)), log=log), open(args.out, "w"), indent=1)
    print(f"saved {args.out} | {n_evals} rollouts | validation score {np.mean(val):.3f} | params {np.round(best, 3)}")


if __name__ == "__main__":
    main()

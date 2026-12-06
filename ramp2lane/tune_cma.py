"""Tune the AV controller of the two-lane on-ramp road with CMA-ES.

    python ramp2lane/tune_cma.py --comm 0   --seed 1 --out models/ramp2lane/linear_comm0_seed1.json   # no information sharing
    python ramp2lane/tune_cma.py --comm 200 --seed 1 --out models/ramp2lane/linear_comm200_seed1.json # AVs share information
    python ramp2lane/tune_cma.py --comm 200 --seed 1 --init models/ramp2lane/linear_comm0_seed1.json  # start from the no-sharing optimum

Objective: "system speed" = mean speed of all vehicles, counting vehicles that are waiting to enter as standing.
A rollout with a collision scores 0. Training seeds 2000+, validation seeds 1000-1004, test seeds 0-9 (compare.py).
Both settings (comm 0 / comm 200) use the same seeds, the same demand and the same CMA-ES settings, so the only
difference between them is whether the AVs get the messages of other AVs.
"""
import argparse
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from controllers import make, n_params  # noqa: E402
from observe import N_OWN  # noqa: E402
from rollout import V_TARGET_MAX, rollout  # noqa: E402

TRAIN_SEEDS = (2000, 2001, 2002, 2003)
CFG, SETUP = {}, {}


def init(cfg, kind, comm):
    CFG.update(cfg)
    SETUP.update(kind=kind, comm=comm)


def score_one(args):
    params, seed = args
    r = rollout(seed, make(SETUP["kind"], params, SETUP["comm"]), **CFG)
    return 0.0 if r["collisions"] else r["system_speed"]


def main():
    import cma
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--comm", type=float, default=200.0, help="communication radius in m (0 = no information sharing)")
    ap.add_argument("--kind", choices=["linear", "net"], default="linear")
    ap.add_argument("--gens", type=int, default=40)
    ap.add_argument("--popsize", type=int, default=16)
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--q_main", type=float, default=2000.0)
    ap.add_argument("--q_ramp", type=float, default=600.0)
    ap.add_argument("--av_every", type=int, default=10)
    ap.add_argument("--init", default=None, help="json of a tuned comm-0 controller: start from its weights, message weights = 0")
    ap.add_argument("--sigma", type=float, default=0.3, help="initial CMA-ES step size (use ~0.1 with --init)")
    ap.add_argument("--models", default="ramp2lane", help="sub-folder of models/ for the output (e.g. ramp2lane_av20)")
    ap.add_argument("--tag", default="", help="added to the default file name")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or os.path.join(os.path.dirname(HERE), "models", args.models, f"{args.kind}_comm{args.comm:.0f}{args.tag}_seed{args.seed}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    cfg = dict(q_main=args.q_main, q_ramp=args.q_ramp, av_every=args.av_every)

    n = n_params(args.kind, args.comm)
    x0 = [0.0] * (n - 1) + [2.0 * 20.0 / V_TARGET_MAX - 1.0]     # start: constant target speed of 20 m/s
    if args.init:                                               # no-sharing optimum + zero weights for the message features
        p0 = np.asarray(json.load(open(args.init))["params"])
        assert args.kind == "linear" and args.comm > 0 and len(p0) == N_OWN + 1
        x0 = list(p0[:-1]) + [0.0] * (n - 1 - N_OWN) + [p0[-1]]
    es = cma.CMAEvolutionStrategy(x0, args.sigma, dict(seed=args.seed, popsize=args.popsize, verbose=-9))
    log, t0, g0 = [], time.time(), 0
    ckpt = out + ".ckpt"                                        # saved after every generation: a stopped run can be resumed
    if os.path.exists(ckpt):
        es, log, g0 = pickle.load(open(ckpt, "rb"))
        print(f"resuming from generation {g0}", flush=True)
    with Pool(args.procs, initializer=init, initargs=(cfg, args.kind, args.comm)) as pool:
        for g in range(g0, args.gens):
            xs = es.ask()
            f = np.array(pool.map(score_one, [(x, s) for x in xs for s in TRAIN_SEEDS])).reshape(len(xs), -1).mean(1)
            es.tell(xs, list(-f))
            log.append((g, float(f.max()), float(f.mean())))
            pickle.dump((es, log, g + 1), open(ckpt + ".tmp", "wb"))
            os.replace(ckpt + ".tmp", ckpt)
            if g % 5 == 0 or g == args.gens - 1:
                print(f"gen {g:3d}  best {f.max():.3f}  mean {f.mean():.3f}  [{time.time() - t0:.0f} s]", flush=True)
        best = es.result.xfavorite
        val = pool.map(score_one, [(best, 1000 + s) for s in range(5)])
    json.dump(dict(params=list(map(float, best)), kind=args.kind, comm_radius=args.comm, seed=args.seed, init=args.init,
                   rollouts=args.gens * args.popsize * len(TRAIN_SEEDS), validation_score=float(np.mean(val)), log=log, **cfg),
              open(out, "w"), indent=1)
    if os.path.exists(ckpt):
        os.remove(ckpt)
    print(f"saved {out} | validation {np.mean(val):.3f} | {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()

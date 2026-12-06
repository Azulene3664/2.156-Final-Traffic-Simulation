"""Do the tuned controllers actually use the messages of other AVs?  -> ramp2lane/results_ablate.csv

    python ramp2lane/ablate.py --procs 4

For every tuned sharing controller (comm > 0) the same test rollouts (seeds 0-9) are run twice:
  as tuned            the controller gets the messages of the other AVs
  messages zeroed     the message weights are set to 0 (crude: the message features are not zero on average, so this
                      also shifts the controller's average target speed - it measures how much the controller is broken)
  messages at mean    every message feature is replaced by its average over reference rollouts (seeds 1000-1004), i.e.
                      the controller keeps its average behaviour but loses all information in the messages (FAIR TEST)
If the system speed does not change with 'messages at mean', the controller ignores the information in the messages.
"""
import argparse
import csv
import glob
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from controllers import make  # noqa: E402
from observe import N_OWN, observe  # noqa: E402
from rollout import rollout  # noqa: E402


def mean_messages(params, comm, av_every=10):
    """Average message features seen by the controller in reference rollouts (seeds 1000-1004)."""
    seen = []
    ctrl = make("linear", params, comm)

    def spy(sim, idx):
        seen.append(observe(sim, idx, comm)[:, N_OWN:])
        return ctrl(sim, idx)
    for sd in range(1000, 1005):
        rollout(sd, spy, av_every=av_every)
    return np.concatenate(seen).mean(0)


def run(task):
    name, variant, params, comm, seed, msg_mean, av_every = task
    p = np.array(params)
    if variant == "messages zeroed":
        p[N_OWN:-1] = 0.0
    elif variant == "messages at mean":
        p[-1] += float(p[N_OWN:-1] @ msg_mean)                    # same average target speed ...
        p[N_OWN:-1] = 0.0                                    # ... but no information from the messages
    r = rollout(seed, make("linear", p, comm), av_every=av_every)
    return dict(controller=name, variant=variant, seed=seed, system_speed=r["system_speed"], mean_speed=r["mean_speed"],
                outflow_vph=r["outflow_vph"], waiting=r["waiting"], collisions=r["collisions"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--models", default="ramp2lane", help="sub-folder of models/ with the tuned controllers")
    ap.add_argument("--av_every", type=int, default=10, help="AV share used in the test rollouts")
    args = ap.parse_args()
    files = sorted(f for f in glob.glob(os.path.join(ROOT, "models", args.models, "linear_comm*_seed*.json"))
                   if json.load(open(f))["comm_radius"] > 0)
    tasks, w, means = [], {}, {}
    for f in files:
        d = json.load(open(f))
        name = os.path.basename(f)[:-5]
        w[name] = np.array(d["params"])
        means[name] = None
        for variant in ("as tuned", "messages at mean", "messages zeroed"):
            tasks += [(name, variant, d["params"], d["comm_radius"], s, name) for s in range(args.seeds)]
    with Pool(args.procs) as pool:
        names = list(means)                                  # average message features: once per controller
        for n, m in zip(names, pool.starmap(mean_messages, [(w[n].tolist(), json.load(open(os.path.join(ROOT, "models", args.models, n + ".json")))["comm_radius"], args.av_every) for n in names])):
            means[n] = m
        rows = pool.map(run, [t[:5] + (means[t[5]], args.av_every) for t in tasks])
    with open(os.path.join(HERE, "results_ablate.csv" if args.models == "ramp2lane" else f"results_ablate_{args.models}.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    print(f"{'controller':28s} {'as tuned':>9s} {'msg@mean':>9s} {'diff':>7s} {'seeds worse':>12s} {'msg zeroed':>11s} | {'|w| own':>8s} {'|w| msg':>8s}")
    for name in w:
        g = lambda v: np.array([r["system_speed"] for r in rows if r["controller"] == name and r["variant"] == v])
        a, m, z = g("as tuned"), g("messages at mean"), g("messages zeroed")
        print(f"{name:28s} {a.mean():9.3f} {m.mean():9.3f} {a.mean() - m.mean():+7.3f} {int((m < a).sum()):>9d}/{len(a):<2d} {z.mean():11.3f} | "
              f"{np.abs(w[name][:N_OWN]).mean():8.2f} {np.abs(w[name][N_OWN:-1]).mean():8.2f}")
    print("diff = as tuned - messages at mean; > 0 means the information in the messages helps. 'seeds worse' = test seeds where removing it lowers the system speed.")


if __name__ == "__main__":
    main()

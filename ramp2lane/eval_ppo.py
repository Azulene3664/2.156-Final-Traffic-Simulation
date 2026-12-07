"""Test-set evaluation of the quick PPO policies (10 test seeds, same protocol as compare.py) -> ramp2lane/results_ppo_av20.csv

    python ramp2lane/eval_ppo.py --procs 3
Compares, at 20 % AVs: the CMA-ES start point, the best PPO policy (by validation score) and the final PPO policy.
"""
import argparse
import csv
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from ppo_worker import eval_one  # noqa: E402


def as_np(P):
    return {k: (np.array(v) if isinstance(v, list) else v) for k, v in P.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--models", default="ramp2lane_av20")
    args = ap.parse_args()
    md = os.path.join(ROOT, "models", args.models)
    jobs = []
    for c in (0, 200):                                      # the CMA-ES start point, as a "policy" with a zero MLP part
        lin = np.array(json.load(open(os.path.join(md, f"linear_comm{c}_seed1.json")))["params"])
        n = len(lin) - 1
        jobs.append((f"CMA-ES linear rule, comm {c} (start of PPO)", dict(lin_w=lin[:-1], lin_b=float(lin[-1]), W1=np.zeros((1, n)), b1=np.zeros(1),
                                                                      W2=np.zeros((1, 1)), b2=np.zeros(1), W3=np.zeros((1, 1)), b3=np.zeros(1)), c))
    for tag in ("ppo", "ppo_long"):
        for c in (0, 200):
            p = os.path.join(md, f"{tag}_comm{c}_seed1.json")
            if not os.path.exists(p):
                continue
            d = json.load(open(p))
            jobs += [(f"{tag}, comm {c}: best PPO policy", as_np(d["policy"]), c),
                     (f"{tag}, comm {c}: final PPO policy", as_np(d["final_policy"]), c)]
    tasks = [(name, P, c, s) for name, P, c in jobs for s in range(10)]
    with Pool(args.procs) as pool:
        res = pool.map(run, tasks)
    rows = [dict(controller=n, **r) for (n, _, _, _), r in zip(tasks, res)]
    with open(os.path.join(HERE, "results_ppo_av20.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for n in dict.fromkeys(r["controller"] for r in rows):
        v = [r["system_speed"] for r in rows if r["controller"] == n]
        print(f"{n:55s} system speed {np.mean(v):.3f} ± {np.std(v):.3f}   collisions {sum(r['collisions'] for r in rows if r['controller'] == n)}")


def run(t):
    name, P, c, s = t
    return eval_one((P, c, s, 5))


if __name__ == "__main__":
    main()

"""Record three on-ramp runs (test seed 0, 2000 + 400 veh/h, 10 % AVs) for the presentation demo.

    python demo/export_ramp_runs.py      -> demo/ramp_runs.js

Human drivers only, the local learned rule, and the merge-aware learned rule (robust CMA-ES).
Frames every 0.5 s of simulated time; positions in 0.1 m, speeds in 0.1 m/s.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "ramp"))

from controllers import make  # noqa: E402
from rollout import rollout  # noqa: E402
import sim  # noqa: E402

SEED = 0
RUNS = {
    "human": None,
    "local": make("linear", json.load(open(os.path.join(ROOT, "models", "ramp", "linear_cma_seed3.json")))["params"]),
    "aware": make("linear", json.load(open(os.path.join(ROOT, "models", "robust", "ramp_linear7_robust_seed3.json")))["params"]),
}

out = {"length": sim.LENGTH, "merge": sim.MERGE_X, "dt": 0.5, "seed": SEED, "runs": {}}
for name, pol in RUNS.items():
    r = rollout(SEED, pol, q_main=2000.0, q_ramp=400.0, record=True)
    frames = []
    for t, x, v, av, n_out in r["rec"]:
        frames.append([np.round(x * 10).astype(int).tolist(), np.round(v * 10).astype(int).tolist(),
                       np.nonzero(av)[0].tolist(), int(n_out)])
    out["runs"][name] = dict(frames=frames, outflow=round(r["outflow_vph"]), travel=round(r["travel_time"]),
                             mean_speed=round(r["mean_speed"], 1))
    print(name, len(frames), "frames", round(r["outflow_vph"]), "veh/h", round(r["travel_time"]), "s")
with open(os.path.join(HERE, "ramp_runs.js"), "w") as f:
    f.write("window.RAMP_RUNS = " + json.dumps(out, separators=(",", ":")) + ";\n")
print("size", os.path.getsize(os.path.join(HERE, "ramp_runs.js")) // 1024, "KB")

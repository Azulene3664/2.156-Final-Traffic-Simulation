Ring-road experiment (main result of the mid-term report)

  python ring/train.py --steps 3000000 --lr 1e-3 --seed 1 --out models/ring_ppo   # trains the policy (PPO is unstable here: results vary between runs)
  python ring/evaluate.py                                                         # Table 1 and figures -> ring/figures

Comparison with simple controllers and repeated training (after the mid-term feedback)

  for s in 1 2 3 4 5; do python ring/train.py --steps 3000000 --lr 1e-3 --seed $s --out models/repeat/ring_ppo_seed$s; done
  for s in 1 2 3; do python ring/tune_cma.py --seed $s --out models/repeat/ring_linear_cma_seed$s.json; done
  python ring/compare.py          # all controllers, all metrics -> ring/results_compare.csv

  Metric definitions (wave removed, dissipation time, recovery period, safety-filter share): ring/rollout.py
  Baseline controllers (PI with saturation, FollowerStopper, linear + CMA-ES): ring/controllers.py

On-ramp road (800 m, vehicles merge at 600 m, demand 2000 + 400 veh/h, every 10th vehicle an AV)

  for s in 1 2 3; do python ramp/tune_cma.py --seed $s --out models/ramp/linear_cma_seed$s.json; done
  for s in 1 2 3; do python ramp/train.py --steps 3000000 --seed $s --envs 4 --out models/ramp/ppo_seed$s; done
  python ramp/compare.py          # human / fixed target / PI saturation / CMA-ES / PPO -> ramp/results_compare.csv

Open-road experiments (first attempt, described in the report)

  python training/train.py        # PPO v2 on the open road
  python evaluation/evaluate.py   # 30-seed comparison of all open-road controllers

Dependencies: evaluation/requirements.txt
              cma (only for ring/tune_cma.py)

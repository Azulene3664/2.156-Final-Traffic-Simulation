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

Realism tests and robust tuning (actuation delay, sensor noise, mixed drivers, weaker AV; see ring/sim.py)

  python ring/realism.py          # existing ring controllers under each condition -> ring/results_realism.csv
  python ramp/realism.py          # same on the on-ramp road -> ramp/results_realism.csv
  for s in 1 2 3; do python ring/tune_cma.py --robust --seed $s --out models/robust/ring_linear_robust_seed$s.json; done
  for s in 1 2 3; do python ramp/tune_cma.py --kind linear --n_obs 7 --robust --seed $s --out models/robust/ramp_linear7_robust_seed$s.json; done
  (rerun the two realism scripts afterwards to include the robust controllers)

Figures for the final report

  python ramp/sweep.py            # demand / AV-share sweep incl. robust controllers -> ramp/results_sweep.csv
  python figures/make_figures.py  # figures/fig1-fig4 from the saved result files

PPO ablations (ring) and the summary table of all metrics

  for s in 1 2 3; do python ring/train.py --steps 3000000 --lr 1e-3 --seed $s --action_mode accel --out models/ablation/ring_ppo_accel_seed$s; done
  for s in 1 2 3; do python ring/train.py --steps 3000000 --lr 1e-3 --seed $s --spread_penalty 0 --out models/ablation/ring_ppo_nospread_seed$s; done
  python ring/compare.py          # now also includes the robust, warm-started and ablation models
  python figures/metrics_table.py # -> figures/metrics_ring.csv, figures/metrics_ramp.csv

Final report and poster

  python evaluation/build_final_report.py Final_report.docx    # report from figures/ and the metrics tables (PDF exported with Word)
  python poster/make_scenarios.py                              # scenario sketch used on the poster
  (poster/poster.html is printed to a 36 x 48 in PDF with Chrome: Poster_Senpeng_Lin_Shengtao_Shen.pdf)

Open-road experiments (first attempt, described in the report)

  python training/train.py        # PPO v2 on the open road
  python evaluation/evaluate.py   # 30-seed comparison of all open-road controllers

Dependencies: evaluation/requirements.txt
              cma (only for ring/tune_cma.py)

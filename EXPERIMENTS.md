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

Two-lane on-ramp road (ramp2lane/): 2 lanes, ramp merges into the right lane at 600 m, demand 2000 veh/h per lane + 600 on the ramp,
human drivers IDM + MOBIL lane changes, AVs control speed only. Does information sharing between AVs help?

  # linear controller tuned with CMA-ES; --comm 0 = no messages from other AVs, --comm 200 = messages from AVs within 200 m
  for s in 1 2 3; do for c in 0 200; do python ramp2lane/tune_cma.py --comm $c --seed $s --gens 30 --popsize 15 --procs 4; done; done            # 10 % AVs -> models/ramp2lane/
  for s in 1 2 3; do for c in 0 200; do python ramp2lane/tune_cma.py --comm $c --seed $s --gens 30 --popsize 15 --procs 4       --av_every 5 --models ramp2lane_av20; done; done                                                                                          # 20 % AVs -> models/ramp2lane_av20/
  python ramp2lane/tune_cma.py --comm 200 --seed 1 --tag _warm --sigma 0.1 --init models/ramp2lane/linear_comm0_seed1.json                       # warm start from the no-sharing optimum
  python ramp2lane/compare.py                                                  # 10 % AVs -> ramp2lane/results_compare.csv
  python ramp2lane/compare.py --models ramp2lane_av20 --av_every 5             # 20 % AVs -> ramp2lane/results_compare_ramp2lane_av20.csv
  python ramp2lane/ablate.py                                                   # do the tuned controllers use the messages? (messages replaced by their mean)
  python ramp2lane/ablate.py --models ramp2lane_av20 --av_every 5
  python ramp2lane/plot_results.py                                             # -> ramp2lane/figures/results.png
  Demos: demo/ramp_demo.html (single-lane ramp), demo/ramp2lane_demo.html (two lanes, 20 % AVs); open in a browser.
  Quick PPO, started from the CMA-ES solution (linear rule + small MLP correction, all AVs share data; 20 % AVs, tuning run 1):
  python ramp2lane/ppo_quick.py --comm 0   --init models/ramp2lane_av20/linear_comm0_seed1.json   --av_every 5 --out models/ramp2lane_av20/ppo_comm0_seed1      # 60 iterations, ~5 min
  python ramp2lane/ppo_quick.py --comm 200 --init models/ramp2lane_av20/linear_comm200_seed1.json --av_every 5 --out models/ramp2lane_av20/ppo_comm200_seed1
  python ramp2lane/ppo_quick.py --comm 0 --init models/ramp2lane_av20/linear_comm0_seed1.json --av_every 5 --iters 300 --episodes 32 --std 0.30       --out models/ramp2lane_av20/ppo_long_comm0_seed1                                                                                           # ~70 min (comm 200 was stopped at iteration 60)
  python ramp2lane/eval_ppo.py                                                 # 10 test seeds -> ramp2lane/results_ppo_av20.csv
  Result: PPO did not beat its CMA-ES starting point (system speed 0.690 -> 0.679 / 0.697 best, 0.58 final policy); one seed each, so only a rough look.
  Not done: the third warm-start run (seed 3), small-network CMA-ES, a PPO trained from scratch on the two-lane road, the "purely local" control
  (own features without the ramp information, so that the messages are the only non-local input).

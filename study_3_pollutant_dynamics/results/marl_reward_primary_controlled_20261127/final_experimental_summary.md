# Study 3 v2 Initial MARL Summary

## Scope and environment

This initial phase resolved the environmental blockers needed to study decentralized agents. The revised environment remains a synthetic simulator, not a regional forecast. Study 1 and Study 2 were not modified, and PPO/MAPPO/QMIX were not trained.

The v2 CO2 transition is

`C_t = 425.62 + (1/7.78) * sum_j [(E_regional,j + E_external,j + E_catastrophe,j) * R(t-j)]`,

using the existing response `R(a)=0.2173 + 0.2240 exp(-a/394.4) + 0.2824 exp(-a/36.54) + 0.2763 exp(-a/4.304)`. The observed initial state already contains pre-simulation history; only future emission cohorts are added. The fixed ppm/year background trend and a separate explicit natural sink are absent. Regional, external, and catastrophe sources are recorded separately.

The four external pathways are synthetic. Their year-zero external emissions are 38.2808 Gt CO2/year, set to eight times the four-region 4.7851 Gt/year reference sum. This ratio is an experimental assumption, not an inventory estimate. By year 200, regional decisions shift concentration by about 55.6 ppm between zero and maintain regional emissions. Current maximum feasible project effects (15% prevention plus 1% reference-flow cleanup) lower concentration by about 8.9 ppm relative to maintain. Under extreme external forcing, CO2 reaches 870.4 ppm at year 200 even with zero regional emissions; under the favorable pathway, zero regional emissions yields 460.0 ppm at year 200.

The initial noisy-OR candidate remains, with global regional weights 0.40 and global critical threshold 0.65. It permits a regional-only collapse case (regional risk 0.80, global risk 0.32), combined regional pollution (four risks of 0.60, global risk 0.666), and CO2-only collapse (CO2 score 0.65, global risk 0.65). Solving `1 - (1 - 0.6w)^4 >= 0.65` gives a minimum weight of about 0.3846; the selected 0.40 is a rounded value with a modest margin.

Catastrophe production disruption and pollutant releases are separate. A forced moderate West Wildfire adds 2,500 tons PM2.5 and 0.018148 Gt CO2 while lowering production activity. Nitrate denitrification is multiplied by 0.75 for the event year only. West EDI loses 3 points permanently. Temporary income factors are 0.85 in the event year, 0.925 in recovery year one, and 1.0 in recovery year two; the reduced income does not overwrite the persistent income base. Nitrate and lead mass balances close to numerical precision.

Nitrate and lead sector intensities without observations continue to use flagged, synthetic known-sector medians with multiplier 1.0. These substitutes are not interpreted as zero. Sector parameters were not expanded. Existing deterministic audit 05 found Services can dominate under neutral synthetic sector growth assumptions; this remains a known action-dominance limitation.

## Deterministic environment validation

The primary MARL challenge was frozen before trained-policy evaluation: reference local pollutant settings, adverse external CO2 pathway, four regions, 40-year episodes. Long-horizon integrated checks found:

| External pathway | Maintain collapse | Balanced mitigation collapse | Threshold policy collapse |
|---|---:|---:|---:|
| Favorable | 119 years | Not by year 200 | Not by year 200 |
| Reference | 44 years | 106 years | 78 years |
| Adverse | 37 years | 59 years | 52 years |
| Extreme | 37 years | 58 years | 51 years |

All listed collapses are global; no region collapsed first in these runs. The favorable path has a 200-year sustainable balanced policy. Reference conditions require substantial mitigation to complete 100 years but still fail shortly after. Adverse conditions can complete the 40-year challenge under prevention, cleanup, balanced, or threshold policies but fail on longer horizons. Extreme external emissions force eventual collapse from CO2 alone, even with zero regional emissions.

## Reward comparison

The reward equations were held constant across algorithms and evaluation conditions. Let

`L_i = Delta EDI_i - Delta regional_risk_i - 10 * new_regional_collapse_i - 20 * global_collapse`.

Then local reward is `L_i`; global reward is `mean_i(L_i) - Delta global_risk`; mixed reward is `0.7 * L_i + 0.3 * global_reward`. These coefficients were carried forward as experimental candidates, not claimed to be calibrated.

Both IQL and IDQN used the same 20 discrete actions and decentralized execution. IQL used binned observations; IDQN used scaled numerical observations. Each algorithm/reward pair was trained for 100 episodes under three independent seeds (11, 23, 37) and evaluated greedily on separate matched seeds (100011, 100023, 100037). Training and evaluation did not overlap. All six deterministic baselines used those evaluation seeds. Saved models, exact settings, episode histories, summaries, and year/region trajectories are in this directory.

| Algorithm | Reward | Mean final EDI (SD) | Mean EDI Gini | Mean years to collapse | Mean mitigation spend | Mean development spend |
|---|---|---:|---:|---:|---:|---:|
| IQL | Local | 86.11 (1.32) | 0.0507 | 28.67 | 363 | 3,532 |
| IQL | Global | 79.85 (2.24) | 0.0539 | 31.33 | 327 | 2,547 |
| IQL | Mixed | 84.86 (1.52) | 0.0565 | 29.00 | 120 | 3,496 |
| IDQN | Local | 89.61 (0.48) | 0.0477 | 28.67 | 0 | 4,532 |
| IDQN | Global | 89.67 (0.82) | 0.0492 | 29.00 | 107 | 4,261 |
| IDQN | Mixed | 89.89 (0.002) | 0.0476 | 29.00 | 0 | 3,527 |

The seed-level time-to-collapse standard deviations were 0.58, 0.58, and 0 years for IQL local/global/mixed, and 0.58, 1.00, and 0 years for IDQN local/global/mixed. Per-seed values and standard deviations for other reported metrics are in `reward_structure_summary.csv` and `learned_policy_evaluations.csv`.

Every learned-policy cell collapsed in all three seeds before the 40-year horizon (18/18 episodes; mean completion 28.7–31.3 years). Mean final global risk by IQL reward was 0.659 local, 0.673 global, and 0.672 mixed; for IDQN it was 0.678, 0.677, and 0.679. Mean peak risk ranged from 0.663 to 0.679. No regional collapse preceded global termination. Mean final CO2 ranged from 536.8 to 545.6 ppm; termination was caused by aggregated global risk before CO2 alone reached its critical score. Final regional pollutant concentrations, peak values, regional collapse timing, currency, income, spending, and assistance ledger totals are in `evaluation_outcomes_extended.csv` and `evaluation_trajectories.csv`. The raw cumulative rewards are not compared across reward definitions.

Deterministic baselines provided a clear contrast: maintain collapsed at year 37 and development-only at year 30. Prevention-only, cleanup-only, balanced mitigation, and threshold-based policies completed 40 years in all three seeds. Balanced mitigation spent 6,400 currency units, completed the horizon, and peaked at global risk 0.625. Threshold-based policy completed the horizon with mean final EDI 82.40, 4,000 mitigation spending, 973 development spending, and peak risk 0.655.

Development actions dominated learned action selections. IDQN used virtually no mitigation and no assistance in its evaluations; it achieved higher EDI but not longer survival. IQL-global made 59 accepted assistance transactions across three evaluations (5,416 transferred, 4,875 credited, 542 transaction fees), compared with 25 under local rewards and 19 under mixed rewards. IDQN made none. Global IQL's average survival was 2.7 years longer than local IQL, but it had lower final EDI and did not avoid collapse. These transfer attempts do not demonstrate effective cooperation.

## Forced catastrophe evaluation

Each saved learned policy and deterministic baseline was reevaluated on its matched evaluation seed with one forced moderate Wildfire in the West at year 10. All forced events were observed and emitted the configured 2,500 tons PM2.5. Learned policies still collapsed in 28–32 years; prevention-only, cleanup-only, balanced, and threshold baselines completed 40 years. This one hazard/region/severity event is a controlled stress test, not a general disaster-resilience estimate.

## Training behavior and limitations

Mean training time per 100-episode run was 4.5–5.5 seconds for IQL and 15.4–19.2 seconds for IDQN on the available CPU. Training rewards tended to improve between the first and last 10 episodes, but 100 episodes and three seeds do not establish convergence. The limited evaluation has one environmental condition, one greedy evaluation per training seed, a synthetic emissions accounting scheme, and provisional collapse/reward weights. No statistical-significance claim is made.

The important negative finding is that these independently trained policies did not discover a sustainable joint strategy in the adverse challenge configuration, even though deterministic mitigation policies did. Local/global/mixed rewards changed development, mitigation spending, inequality, and assistance choices, but none yielded a survival-rate difference within the three-seed sample. Do not claim cooperation from assistance counts alone.

## Remaining work and future directions

The priority reward comparison is complete. Heterogeneous regional objectives, observation-availability ablations, and financial-assistance ablations remain pending. Before those runs, document additional reward components and weights, implement and verify observation profiles, and preserve matched seeds and budgets. The 1,000-episode reward extension is complete. Further training should be guided by action/state visitation and learning-curve diagnostics; do not change environment parameters in response to the observed RL outcomes.

An earlier separate 100-episode run used the high local-pollutant scenario together with adverse external CO2 and was excluded after review found that the control conditions were unintentionally changed together. It remains in `results/marl_reward_primary_20261127/` for auditability and is not pooled with the controlled primary experiment.


## Longer-training extension (1,000 episodes)

To test whether the initial 100-episode failures reflected only a very short budget, the same IQL/IDQN local/global/mixed comparison was run for 1,000 episodes per seed (11, 23, 37), under the frozen reference-local/adverse-CO2 environment and the same held-out evaluation seeds. These runs were trained from scratch in a separate folder; the original runs are preserved. The same algorithms, reward equations, actions, and evaluation configuration were used. Epsilon decayed to the same 0.05 floor across the longer schedule. The earlier IDQN replay buffer and optimizer state were not checkpointed, so this is a fresh longer-budget comparison, not continuation from saved weights.

| Algorithm | Reward | Collapse at 100 episodes | Collapse at 1,000 episodes | Mean collapse year (100 to 1,000) | Mean final EDI (100 to 1,000) | Mean mitigation spend at 1,000 | Mean development spend at 1,000 |
|---|---|---:|---:|---:|---:|---:|---:|
| IQL | Local | 3/3 | 3/3 | 28.67 to 29.33 | 86.11 to 87.66 | 463 | 3,844 |
| IQL | Global | 3/3 | 3/3 | 31.33 to 30.33 | 79.85 to 83.26 | 520 | 3,138 |
| IQL | Mixed | 3/3 | 3/3 | 29.00 to 29.33 | 84.86 to 86.51 | 273 | 3,492 |
| IDQN | Local | 3/3 | 3/3 | 28.67 to 28.33 | 89.61 to 89.32 | 0 | 4,683 |
| IDQN | Global | 3/3 | 3/3 | 29.00 to 29.00 | 89.67 to 88.72 | 283 | 3,624 |
| IDQN | Mixed | 3/3 | 3/3 | 29.00 to 29.00 | 89.89 to 89.47 | 50 | 4,360 |

All 18 learned policies still collapsed globally before year 40 after 1,000 episodes; none had a regional collapse first. Training rewards rose from the first 100 to the last 100 episodes for every seed and reward cell, while held-out collapse time remained nearly unchanged. This weakens a simple explanation that the initial 100-episode budget alone caused the failures, but it does not establish convergence or prove a coordination failure. Return trends show continued learning; decentralized non-stationarity, exploration, reward credit, observation limits, and action incentives remain plausible explanations. Development actions still dominated; IDQN spent little or nothing on mitigation. IQL-global selected transfers 53 times in its three evaluations, but these did not prevent collapse. Deterministic balanced and threshold policies still completed the same 40-year evaluation horizon.

Mean 1,000-episode training time was about 45-50 seconds per IQL run and 171-174 seconds per IDQN run on the available CPU. The run is exploratory (three seeds, one greedy evaluation per seed) and does not support significance claims. Training histories, full trajectories, saved models, evaluation summaries, and the reproducible extension notebook are in [the extended run folder](../marl_reward_extended_1000_20261127/) and [the reproducible extension notebook](../../notebooks/marl_experiments/02_reward_training_extension.ipynb).

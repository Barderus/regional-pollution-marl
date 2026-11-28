# Study 3: Pollutant Dynamics

## Research question and scope

Study 3 explores how economic development, pollutant dynamics, mitigation, and environmental damage interact across four U.S. Census regions: Northeast, Midwest, South, and West. It is a synthetic annual simulation, not a forecast of real regional environmental or economic outcomes. Census regions are broad groupings and are not modeled as actual airsheds, watersheds, or soil parcels.

The four pollutants are PM2.5, atmospheric CO2, nitrate-N in water, and lead in soil. Their physical units and environmental processes differ, so the implementation models each separately. A shared CO2 concentration is exposed to all four regions. See [source and parameter specification](source_and_parameter_specification.md) for the evidence review and parameter classifications.

## Current environment

The pollutant-only model in `environment.py` uses the equations implemented in `pollutant_models.py`. PM2.5 is calculated as annual exposure from regional emissions through a source-receptor approximation. CO2 is a shared atmospheric concentration path with regional emissions deviations represented using the Joos et al. multi-timescale impulse response. Nitrate-N is represented as mass in a well-mixed receiving-water compartment with flow and denitrification. Soil lead is tracked as persistent total mass with a mobile fraction and export. The model supports configurable scenario parameters; its simplifications and assumptions are documented in `scenario_parameters.py` and `source_and_parameter_specification.md`.

The integrated model in `integrated_environment.py` combines those pollutant processes with regional EDI, currency, income, environmental damage, and mitigation project purchases. Regions choose among eight actions, including maintaining, developing, prevention, and investment-package combinations. Development and project costs are charged against available currency; a retained share of post-damage income is added afterward. Environmental damage reduces current income and can carry forward into the income base. Development costs can be constant, linear, or quadratic. Damage rates, income assumptions, regional starting conditions, mitigation costs, and project effectiveness are scenario choices, not calibrated regional estimates.

| Pollutant | Modeled quantity | Current process representation |
|---|---|---|
| PM2.5 | Annual exposure (micrograms/m³) | Background exposure plus emissions mapped to receptor regions; recalculated annually rather than carried as a mass stock. |
| CO2 | Shared atmospheric concentration (ppm) | Observed starting concentration and background path, plus regional emissions deviations convolved with a published impulse-response function. |
| Nitrate-N | Water concentration (mg N/L) and mass (kg N) | A simplified water compartment with annual loading, discharge flushing, denitrification, and mitigation removal. |
| Lead | Total soil mass (kg Pb) and mobile concentration | Persistent soil mass with assumed mobile partition and export; cleanup removes mass and containment changes mobility. |

There are no environmental failure thresholds in the current integrated baseline. Episodes end at the configured horizon. The current environment does not include irreversible regional or global collapse, sector-specific development, transfers between regions, catastrophe events, or disaster preparedness.

## Experiments and current findings

| Notebook | What it examines | Status / interpretation |
|---|---|---|
| 00 to 05 | Study overview; pollutant specification, equation audits, parameter ranges, and integrated pollutant trajectories | Pollutant equations have been implemented and checked for expected mathematical behavior under hypothetical scenarios. Notebook 05 compares reference and increased-emissions paths over 40 years. These checks are not empirical validation. |
| 06 | Regional income and emissions activity assumptions | Tests provisional regional economic equations; regional values are synthetic and emissions indices are not physical loads. |
| 07, 11 to 13 | Pollution damage to income, income persistence and retention, and development cost curves | Sensitivity analyses of synthetic damage and economic assumptions. They do not estimate a causal regional damage function. |
| 08 to 10 | Mitigation projects, integrated fixed-policy baselines, and development cost functions | Tests deterministic policies and transition accounting. Project prices, capacities, effectiveness, and lifetimes remain assumptions. |
| 14 to 17 | Tabular Q-learning formulation, training coverage and duration, mixed-condition training, and observation variants | RL pilots and saved evaluations exist. Each region uses an independent tabular agent with local observations and local, global, or mixed rewards. These exploratory runs do not establish a selected reward or robust optimal policy. |

The integrated model is a reviewable synthetic baseline with pollutant, economic, damage, and mitigation components. Data sources provide some starting anchors, but they do not calibrate all regional parameters or model relationships. Findings from fixed policies and RL pilots are conditional on the chosen equations, assumptions, observations, and training settings. Consult notebook outputs and saved settings before reusing any result.

## Environmental redesign status

The redesigned environment is implemented as the separate, versioned `Study3IntegratedEnvironmentV2`; the legacy environment and its historical results remain available. The design and progress records are [study3_environment_design.md](study3_environment_design.md), [environmental_changes_checklist.md](environmental_changes_checklist.md), and [environmental changes.md](environmental%20changes.md).

Study 3 v2 includes pollutant severity scores, noisy-OR regional/global aggregation, exposure-memory damage to EDI growth, separate regional/global collapse countdowns, sector-share development, transfers, catastrophe plans, preparedness, mitigation projects, and decentralized action masks. The v2 CO2 mechanism replaces the fixed positive concentration trend with a shared emissions-driven atmospheric state. It retains the existing impulse-response function and adds regional, explicitly synthetic external, and catastrophe emission cohorts to the observed 425.62 ppm initial state. The favorable/reference/adverse/extreme external pathways are controlled experimental conditions, not climate forecasts. The legacy pollutant-only path still uses its original regional-emissions-deviation equation.

Catastrophe production disruption, pollutant releases, one-year nitrate recovery disruption, temporary income recovery, and permanent EDI loss are represented separately. Temporary income multipliers no longer compound into the persistent income base. Missing nitrate and lead sector intensities remain flagged; their current median-based substitutes with multiplier 1.0 are synthetic, not zero-pollution assumptions. Existing sector inputs are retained; the prior audit found Services mathematically dominates some alternatives under the neutral synthetic growth assumptions, which remains a limitation.

The environment was audited deterministically before the initial MARL comparison. Noisy-OR remains in use with candidate global region weights of 0.40 and threshold 0.65. This choice permits regional collapse without global collapse, combined regional pollution to trigger global risk, and CO2-only global collapse. It is a synthetic design calibration, not an empirical estimate. A favorable pathway with balanced mitigation completes 200 years; under reference external emissions, balanced mitigation crosses global collapse at year 106; under the adverse path it completes 40 years but collapses by year 59. The extreme path reaches 870.4 ppm at year 200 even with zero regional emissions and makes eventual CO2-only global collapse unavoidable under the retained permanent IRF fraction.

The priority local/global/mixed reward comparison uses reference local pollutant settings with the adverse synthetic external CO2 pathway and a 40-year horizon. The exact environment and algorithm settings, per-seed artifacts, baseline comparisons, forced-catastrophe evaluations, and outcomes are in the [initial reward notebook](notebooks/marl_experiments/01_reward_structures.ipynb) and [100-episode results](results/marl_reward_primary_controlled_20261127/). To test the short-training concern, the same comparison was extended to 1,000 episodes per seed; see the [training extension notebook](notebooks/marl_experiments/02_reward_training_extension.ipynb) and [extended results](results/marl_reward_extended_1000_20261127/). All learned evaluations still collapsed before year 40 at both budgets, while deterministic prevention-only, cleanup-only, balanced mitigation, and threshold-based policies completed the horizon. Training returns continued to rise, so this does not establish convergence or prove coordination failure. Findings are exploratory and do not establish statistical significance or cooperation. PPO was not trained during this phase. A fuller account is in the [final experimental summary](results/marl_reward_primary_controlled_20261127/final_experimental_summary.md).

The environmental equations and long-horizon tables are in [audit 19](notebooks/v2_audits/19_environment_freeze_audit.ipynb) and its [reproducible script](notebooks/v2_audits/19_environment_freeze_audit.py). The environment is frozen for the initial reward-structure experiment. Heterogeneous objectives, observation ablations, and financial-assistance experiments remain pending; the reward experiment takes priority over partial runs of those questions.

## Limitations

- Regional processes use stylized compartments and connectivity; they do not resolve actual airsheds, watersheds, soil conditions, or within-region variation.
- Scenario assumptions and derived proxies are not equivalent to calibrated model parameters. The annual time step and several spatial conversions are modeling choices.
- PM2.5 source-receptor coefficients, nitrate hydrology, lead soil parcel and mobility assumptions, and regional economic relationships remain limited or assumed.
- Damage functions and mitigation project attributes are synthetic sensitivity parameters. EDI is not GDP.
- Fixed-policy and RL outcomes depend on the implemented reward, state discretization, action set, and training conditions. They are exploratory model comparisons, not policy recommendations.

## Code, notebooks, and outputs

- `config.py`, `scenario_parameters.py`, `co2_pathways.py`, and parameter modules define legacy inputs, synthetic external CO2 pathways, and versioned design settings.
- `severity.py`, `pollution_indices.py`, `growth_damage.py`, `collapse.py`, `sector_economics.py`, `financial_assistance.py`, `catastrophes.py`, `catastrophe_impacts.py`, `preparedness.py`, `environment_v2_parameters.py`, and `integrated_environment_v2.py`: modular v2 candidate mechanisms and their annual integration.
- `pollutant_models.py`, `environment.py`: pollutant dynamics and the pollutant-only environment.
- `regional_economics.py`, `environmental_damage.py`, `mitigation.py`, `integrated_environment.py`: economic processes, damage, projects, and integrated transitions.
- `agents.py`, `train.py`, `evaluation.py`, `rl_formulation.py`, `dqn_agent.py`, `dqn_training.py`, `ppo_agent.py`, `ppo_training.py`, `rl_experiments.py`: tabular Q-learning, DQN, PPO, experiment helpers, and evaluation. The interactive `run_training.py` entry point offers each as an independent-region training option. Adding PPO support makes it available for experiments; it does not select PPO for the environmental redesign.
- `marl_reward_experiment.py`, `marl_forced_catastrophe_audit.py`, and `summarize_marl_results.py`: reproducible IQL/IDQN reward comparisons, saved-policy forced-event evaluations, and extended metrics from annual trajectories.
- `notebooks/`: sequential mechanism audits, fixed-policy analyses, MARL experiment notebooks, and reward-structure results.
- `data/`, `research_package/`: source datasets and research-package material; check source definitions and units before using values.
- `results/`: preserved legacy pilots plus new environment-freeze audits, MARL reward pilots, and primary IQL/IDQN outputs. Match each artifact to its settings and model version before interpreting or reusing it.

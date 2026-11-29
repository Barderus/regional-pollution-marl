# Regional Pollution Coordination with Multi-Agent RL

## Motivation

Pollution can cross regional boundaries, while economic choices and mitigation costs are often handled locally. This project uses synthetic simulations to study how independent agents respond when their actions affect both their own region and a shared environmental outcome. The studies compare individual and collective objectives, development and mitigation trade-offs, and limits on coordination.

The models are experimental. Their parameters are not fully calibrated to real regional environmental or economic systems, so the results are not forecasts or policy recommendations.

## Method

The project develops three related studies. Each adds a different set of economic and environmental mechanisms and asks a different question.

### Study 1: Regional Emissions Coordination

[Study 1](study_1_emissions_coordination/README.md) uses four regions in a connected network. Each region chooses low, medium, or high mitigation. Independent tabular Q-learning agents are trained with local, global, or mixed rewards and compared with simple fixed and threshold policies. The experiments test pollution spillovers and whether changing rewards affects the balance between pollution and cost.

### Study 2: Economic Development and Environmental Sustainability

[Study 2](study_2_economic_sustainability/README.md) adds regional currency and development, with separate air, water, soil, and noise pollution stocks. Agents choose among maintaining, developing, preventing new pollution, and cleaning existing pollution. The study compares learned policies under different reward modes and tests how outcomes change when emissions rise.

### Study 3: Pollutant Dynamics and Multi-Agent Decisions

[Study 3](study_3_pollutant_dynamics/README.md) models PM2.5, shared atmospheric CO2, nitrate-N in water, and lead in soil across four regions. Agents can develop, mitigate, prepare for catastrophes, and provide financial assistance. The experiments compare independent Q-learning, DQN, IPPO, and MAPPO, with attention to reward design, information access, regional objectives, and long-term environmental risk.

## Results

### Study 1

With spillover set to 0.2, global-reward agents averaged 24.97 regional pollution and a mitigation cost of 757 simulation units per episode. Local-reward agents averaged 26.18 pollution and cost 527. Fixed-medium mitigation had the lowest pollution in this sample (23.88) and cost 800. Global reward reduced pollution in 18 of 20 paired runs, but cost more in all 20. Simple threshold policies matched or improved on learned policies at similar costs. Learning did not consistently outperform these baselines.

### Study 2

In 100 standard-emissions evaluations per reward mode, all episodes survived. Mixed reward reached EDI 100 in every region most often (99%); local reward did so in 97%, and global reward in 72%. Global reward had the lowest mean pollution index (GPI 9.02), but the highest mitigation spending (28,065). Under a 20% emissions increase, global-reward policies had the lowest failure rate: 37%, compared with 71% for local and 73% for mixed. These outcomes apply to the saved policies and tested conditions; they do not establish a universally best reward.

### Study 3

P95 reward normalization improved 40-year survival for the tested IPPO and MAPPO policies under adverse external emissions. IPPO survived all 9 evaluations in each reward condition. MAPPO survived 9 of 9 evaluations with local and mixed rewards and 6 of 9 with global rewards. In longer evaluations, all groups eventually collapsed, around years 41 to 43. Deterministic balanced mitigation delayed collapse to about year 59 but did not stabilize the adverse scenario over 100 years. Additional actor information and financial assistance did not produce consistent collective improvements. Transfers occurred in 30 of 108 enabled-policy episodes, all from IPPO global- or mixed-reward policies.

## Limitations

- The studies use different environments, action spaces, reward definitions, and time scales. Their raw reward totals and pollution measures are not directly comparable.
- Regional networks and environmental processes are simplified, and many model parameters remain synthetic assumptions.
- Results describe the tested policies, training runs, and evaluation seeds. They do not establish convergence, statistical significance, or performance in real regional systems.
- Study 3 has not demonstrated durable sustainability under its main adverse condition. Short-term survival and mitigation activity alone do not establish long-term sustainability or cooperation.

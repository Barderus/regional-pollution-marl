# Study 3: Regional Pollution and Multi-Agent Decisions

Study 3 is a multi-agent simulation about four regions that share environmental risks but make their own economic and mitigation decisions. It explores a practical coordination problem: each region benefits from development, while pollution created across regions can damage everyone.

The project combines an environmental model, a regional economy, deterministic policies, and independent reinforcement-learning agents. Its scenarios are designed for controlled experiments. They are synthetic and are not forecasts of real environmental or economic outcomes.

## Start here

The episode viewer is the quickest way to see the project in action. Browse 12 saved 40-year episodes: six IPPO and MAPPO policies with local, global, or mixed rewards, and six deterministic policies. Step through years to see how regional development, mitigation, pollution, disasters, and collapse risk change over time. The recordings use the same held-out evaluation seed, making their trajectories easier to compare.

To open the [interactive episode viewer](visualization/index.html), start a local server from the repository root:

```powershell
uv run python -m http.server 8000 --directory study_3_pollutant_dynamics/visualization
```

Then visit `http://localhost:8000` in a browser. The viewer plays recorded episodes; it does not train agents or recalculate the environment.

## Current environment

The simulation advances one year at a time. Four agents represent the Northeast, Midwest, South, and West. Each agent controls its own region, while the regions share atmospheric CO2 and contribute to shared global pollution risk. Their choices affect regional economic development, pollution, and one another's exposure to environmental damage.

### Pollutants

| Pollutant | What the model tracks | How it changes |
|---|---|---|
| PM2.5 | Regional annual exposure, in micrograms per cubic meter | Regional emissions contribute to exposure through a simplified source-to-region relationship. |
| Atmospheric CO2 | One shared global concentration, in parts per million | External, regional, and catastrophe emissions affect the atmosphere. A carbon-cycle impulse response represents persistence and natural absorption. The four external emissions pathways are synthetic experimental conditions, not climate forecasts. |
| Nitrate-N | Water concentration and mass | Inputs add nitrate to a simplified water system; river flow and denitrification remove it over time. |
| Lead | Total soil mass and a mobile fraction | Lead persists in soil. Export can remove mobile lead, while containment changes how much can move. |

Each pollutant keeps its own units and environmental process. The model converts pollutant levels into unitless severity scores before combining them into regional and global risk. These risk scores make it possible to compare trends in the simulation; they do not make the pollutants physically equivalent.

### Economy and regional actions

Each region has an Economic Development Index (EDI), income, and currency. Development can raise EDI by shifting investment among five sectors: agriculture, manufacturing, energy, technology, and services. Pollution damage can reduce income and slow later development. Regions use currency to pay for development, mitigation, preparedness, and assistance.

Each agent has 20 discrete action choices, subject to an action mask that removes choices unavailable in the current state:

| Action group | Choices and effects |
|---|---|
| Maintain | Preserve the current sector mix and take no new investment action. |
| Develop | Invest in one of the five sectors. Sector choices have different development and pollution profiles. |
| Mitigate | Invest in prevention, cleanup, containment, or a balanced project. These actions reduce emissions, pollutant stocks, or pollutant mobility in different ways. |
| Prepare | Invest in small or large disaster preparedness. Preparedness can reduce some catastrophe damage. |
| Assist | Send a small or large transfer to another region. Transfers move currency and can support another region's choices. |

Agents act from their available observations rather than a shared central controller. Experiments vary whether agents see local information, shared global pollution information, or limited information about neighboring regions. They also compare local, global, and mixed rewards. The reward choice changes what an agent is encouraged to value; it does not change the environmental equations.

### Risk, collapse, and catastrophes

High pollutant severity raises regional and global risk. The environment uses a noisy-OR aggregation so several moderate sources can create a larger combined risk. Sustained critical risk advances regional or global collapse countdowns. A region can collapse without the whole system collapsing, and global collapse can arise from combined regional pollution or shared atmospheric CO2.

Catastrophes are uncommon events in ordinary episodes, so their resilience effects are also examined with forced-event scenarios. Their effects are separated: a catastrophe can disrupt production, release pollutants, slow some natural recovery, and cause a lasting EDI loss. Temporary income reductions recover over time; lost EDI must be recovered through development.

## What the project investigates

The central question is how decentralized agents behave when regional interests and shared environmental outcomes do not fully align. The project compares independent Q-learning, DQN, IPPO, and MAPPO policies with deterministic baselines. MAPPO uses a centralized critic during training but keeps regional actors decentralized when choosing actions.

The experiments examine how reward design, different regional priorities, observation limits, and financial assistance affect development, mitigation, inequality, and collective risk. Mitigation or transfers alone are not treated as proof of cooperation; the outcomes for both the contributing regions and the group matter.

## Current findings

- P95 reward normalization improved 40-year survival for some IPPO and MAPPO policies in the tested adverse scenario.
- Longer-horizon evaluations show that stronger 40-year survival can delay collapse without preventing it. Durable sustainability under the main adverse condition has not been demonstrated.
- Providing more information, assigning different regional objectives, and enabling financial assistance have not produced consistent collective improvements in the tested runs.
- Deterministic mitigation policies remain useful comparison points. Their outcomes also depend on the synthetic external emissions condition and the economic cost of mitigation.

These are findings about the tested configurations and seeds. They do not establish convergence, universal algorithm performance, or real-world policy effectiveness.

## Limitations

- The four regions are broad Census groupings, not actual airsheds, watersheds, or soil parcels.
- Environmental processes use simplified compartments and spatial relationships. Several pollutant and economic parameters remain synthetic or incomplete.
- Scenario outcomes depend on the chosen emissions paths, risk thresholds, rewards, observations, action set, and training conditions.
- EDI is a model development index, not GDP. The simulation is for studying agent decisions and trade-offs, not making regional policy forecasts.

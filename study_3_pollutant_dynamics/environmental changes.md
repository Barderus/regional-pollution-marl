## 1. Required preparation

Before modifying any code, review:

- The existing Study 3 implementation.
- Its configuration and parameter files.
- Existing mathematical equations.
- Previous mathematical audits and baseline experiments.
- Existing notebooks and their findings.
- The complete `study3_research_package` directory.

Within the research package, prioritize:

- `outputs/study3_final_research_report.md`
- `outputs/master_parameter_reference.csv`
- `outputs/normalized_simulation_parameters.csv`
- `outputs/remaining_data_gaps.csv`

Use the remaining datasets to understand how the numerical values were obtained.
Do not assume every value in the research package is suitable for direct implementation. Distinguish between empirical observations, derived proxies, and synthetic parameters.

## 2. Environment changes

### 2.1 Pollutant severity

Retain the four existing pollutants:

- PM2.5.
- CO₂.
- Nitrate-N.
- Lead.

Introduce five operational severity categories:

| Severity | PM2.5 (µg/m³) | CO₂ (ppm) | Nitrate-N (mg N/L) | Total soil lead (mg/kg) |
|---|---:|---:|---:|---:|
| Normal | ≤5 | ≤350 | ≤1 | ≤18.1 |
| Moderate | >5–9 | >350–420 | >1–3 | >18.1–44.5 |
| High | >9–15 | >420–560 | >3–10 | >44.5–200 |
| Critical | >15–35 | >560–840 | >10–30 | >200–600 |
| Extreme | >35 | >840 | >30 | >600 |

These are initial evidence-informed candidate boundaries, not scientifically established collapse thresholds.

Requirements:

- Preserve pollutant-specific physical units.
- Develop continuous severity functions in addition to categorical severity labels.
- Account for pollutant-specific persistence, transport, and environmental recovery.
- Do not compare annual concentrations directly with daily exposure standards.
- Do not apply total soil lead thresholds directly to mobile lead concentrations.
- Keep CO₂ as a single shared atmospheric state.

Review the initial concentrations and existing pollutant trajectories before finalizing the severity functions.

### 2.2 Regional pollution and Global Pollution Index

Introduce normalized, dimensionless pollution severity scores.

Investigate suitable aggregation functions for:

- Regional pollution risk.
- Global Pollution Index (GPI).

Regional risk must account for local pollutants and shared atmospheric CO₂.

Global risk must account for the combined environmental conditions of all four regions.

Requirements:

- Do not aggregate raw concentrations with incompatible units.
- Count shared atmospheric CO₂ only once in the global calculation.
- Allow combinations of pollutants to create greater environmental stress.
- Prevent severe individual pollutants from being concealed by averaging.
- Include environmental conditions from collapsed regions.
- Do not determine global collapse solely from the number of collapsed regions.

Compare weighted additive, multiplicative, nonlinear, and maximum-based aggregation functions before selecting the final formulation.

### 2.3 Regional collapse

Introduce irreversible regional collapse.

A region can collapse when its combined environmental conditions remain sufficiently severe for an extended period.

After regional collapse:

- The regional agent becomes permanently inactive.
- The agent cannot perform development, mitigation, preparedness, or financial assistance actions.
- Other regions cannot restore the collapsed region.
- Reduced residual economic emissions continue.
- Existing pollutant stocks remain in the environment.
- Pollutant transport and natural recovery continue.
- Other active regions continue operating.

Residual emission rates should be pollutant-specific and informed by the research on economic disruptions.

Do not confuse reduced new emissions with the removal of accumulated pollution.

### 2.4 Global collapse

Introduce a separate global collapse mechanism.

Global collapse should occur when combined environmental conditions become unsustainable at the system level.

Requirements:

- Global collapse terminates the episode for all agents.
- Sufficiently severe atmospheric CO₂ must be capable of causing global collapse independently.
- Combined regional and global pollution must also be capable of causing collapse.
- Regional collapse must not automatically terminate the entire episode.

### 2.5 Doom countdown and permanent damage

Introduce an environmental collapse countdown for regional and global critical conditions.

The intended behavior is:

1. Environmental risk enters the critical zone.
2. A countdown toward irreversible collapse begins.
3. Remaining in the critical zone advances the countdown.
4. Leaving the critical zone resets the consecutive-exposure countdown.
5. Entering the critical zone adds a permanent environmental damage point.
6. Accumulated permanent damage reduces the time available during future critical events.
7. Reaching the end of the countdown causes irreversible collapse.

The initial countdown duration, minimum duration, and permanent damage relationship are synthetic design parameters.

Propose mathematical formulations that support repeated environmental crises without making collapse either trivial to avoid or impossible to prevent.

Do not independently finalize whether extreme conditions should accelerate the countdown or cause immediate collapse. Present this as a design option.

### 2.6 Environmental damage and economic growth

Replace the current direct pollution-related income reduction with environmental damage applied to economic development.

The intended feedback is:

Economic development increases production.

Production increases pollutant emissions.

Pollution reduces future economic growth.

Severe environmental damage can cause economic regression.

Economic regression reduces production and new emissions.

Requirements:

- Environmental damage should continuously affect development.
- Damage should reduce the effectiveness of development investments.
- Severe environmental conditions should be capable of producing negative EDI growth, even when a region invests in development.
- Maintain EDI within its defined bounds.
- Income should remain connected to economic development.
- Avoid applying the same environmental damage twice through both income and EDI.
- Consider pollutant-specific damage functions and exposure histories.

Use the existing damage equations and the quantitative economic damage evidence as starting points.

Do not equate EDI directly with GDP or assume published GDP loss percentages are equivalent to EDI-point losses.

### 2.7 Sector-based economic development

Replace generic development with sector-specific development opportunities.

Initial sectors:

- Agriculture.
- Manufacturing.
- Energy.
- Technology.
- Services.

Each sector should have its own:

- Investment cost.
- Economic growth contribution.
- Production characteristics.
- PM2.5 emission intensity.
- CO₂ emission intensity.
- Nitrate-N loading intensity.
- Lead release intensity.

Use the research datasets:

- `sector_emission_intensity_comparable.csv`
- `sector_investment_intensity.csv`
- `sector_economic_profiles.csv`
- `regional_gdp_by_industry_2025.csv`
- `lead_sector_release_2017.csv`
- `normalized_simulation_parameters.csv`

The reported national capital expenditure-to-value-added ratios are:

| Sector | Investment intensity |
|---|---:|
| Agriculture | 19.4% |
| Manufacturing | 11.8% |
| Energy | 33.2% |
| Technology | 18.4% |
| Services | 5.7% |

Use these as relative investment-intensity proxies rather than direct action costs.

Important constraints:

- Agricultural nitrate loading must account for diffuse runoff and leaching, not only reported industrial point-source releases.
- Nitrate-compound mass must not be treated as nitrate-N mass without conversion.
- Elemental lead and lead-compound masses must remain distinct.
- Validate the unusually large reported energy-sector lead-compound releases before using them.
- Missing emission values must not automatically become zero.
- Avoid double-counting electricity generation emissions.
- No sector should become universally optimal because it has unrealistically low emissions or excessively high growth.

Use the regional economic data to investigate differences in initial sector composition and regional specialization.

Propose whether each sector should maintain its own development state or contribute to a single regional EDI.

### 2.8 Financial assistance

Introduce financial assistance between active regions.

An agent may transfer part of its available currency to another active region.

Requirements:

- The donor must have sufficient available currency.
- The recipient receives 90% of the transferred amount.
- The remaining 10% is lost as a transaction cost.
- Collapsed regions cannot send or receive assistance.
- Transfers must not create currency.
- Assistance must remain voluntary.
- Do not explicitly program agents to assist other regions.

Propose fixed, proportional, or discretized transfer amounts while considering action-space complexity.

This mechanism represents financial assistance, not commodity trading.

### 2.9 Catastrophic events

Introduce a 1% probability of a catastrophic event per episode.

This is not a 1% probability per step or per year.

When triggered, the event should occur at a randomly selected step within the episode.

Include the following catastrophe types:

- Volcanic eruption.
- Tsunami.
- Tornado.
- Earthquake.
- Wildfire.
- Flood.
- Drought.
- Hurricane.
- Winter storm.

Each catastrophe should have:

- Conditional occurrence probability.
- Geographic scope.
- Severity.
- Immediate effects.
- Persistent effects.
- Recovery duration.

Possible effects supported by the research include:

| Catastrophe | Potential affected mechanisms |
|---|---|
| Volcanic eruption | PM2.5 and CO₂ emissions, economic disruption, watershed disturbance |
| Tsunami | Economic development, infrastructure, coastal contamination |
| Tornado | Economic development, infrastructure damage |
| Earthquake | Economic development, mitigation infrastructure, pollutant releases |
| Wildfire | PM2.5 and CO₂ emissions, natural carbon absorption, nitrate transport |
| Flood | Pollutant transport, infrastructure, water contamination |
| Drought | Agricultural development, water availability, pollutant concentration |
| Hurricane | Economic development, infrastructure, flooding and pollutant releases |
| Winter storm | Economic development, energy and transportation disruption |

Use the historical catastrophe datasets and event-specific evidence.

Do not assign a large global environmental effect to every regional disaster.

Account for the spatial scale and duration of documented effects before applying them to the annual regional model.

### 2.10 Regional catastrophe probabilities

Catastrophe likelihood should differ between the Northeast, Midwest, South, and West.

Use:

- `regional_catastrophe_frequencies.csv`
- `regional_catastrophe_probabilities.csv`
- `catastrophe_type_probabilities.csv`
- `catastrophe_joint_probabilities.csv`
- `historical_geophysical_counts_1900_2025.csv`

The existing NOAA probability matrices cover six weather-related hazards. The geophysical hazard records use different event-selection criteria and observation windows.

Do not directly combine their raw counts into a supposedly empirical nine-hazard probability distribution.

Propose a documented, evidence-informed conditional probability distribution covering all nine catastrophe types and four regions.

Distinguish empirical distributions from synthetic adjustments.

Allow for multi-region and global effects where appropriate.

The overall catastrophe probability must remain 1% per episode regardless of the conditional distribution.

### 2.11 Disaster Preparedness Index

Introduce a Disaster Preparedness Index (DPI) for each region.

The DPI ranges from 0 to 100.

Agents may invest financial resources into disaster preparedness.

Requirements:

- Preparedness deteriorates over time without maintenance or reinvestment.
- Higher preparedness reduces applicable catastrophe damage and/or recovery duration.
- Preparedness does not prevent catastrophe occurrence.
- Preparedness effectiveness may differ by catastrophe type.
- Preparedness should have diminishing returns.
- Maximum preparedness must not eliminate all catastrophe consequences.
- Preparedness cannot reverse regional collapse.

Use the disaster preparedness research as a basis for candidate functions and parameter ranges.

Do not treat published lifetime benefit-cost ratios as direct damage-reduction percentages.

Investigate whether preparedness investment can be economically justified under the 1% per-episode catastrophe probability.

## 3. Phase 1 — Environment design proposal

Your first assignment is to produce a complete design proposal before modifying the environment.

For each mechanism, provide:

- Current implementation.
- Proposed changes.
- Mathematical equations.
- Variable definitions and units.
- Candidate parameter values and ranges.
- Relevant research references.
- Parameter classification: empirical, derived, or synthetic.
- Dependencies on other mechanisms.
- Potential mathematical or behavioral problems.
- Recommended validation procedures.

Also provide:

- Proposed regional state representation.
- Proposed global state representation.
- Proposed agent observation space.
- Proposed action space.
- Proposed reward structure alternatives.
- Proposed annual environment transition order.
- Proposed file and module organization.
- Estimated changes to state and action-space complexity.

Preserve decentralized decision-making and limited agent information. Do not automatically expose every new environmental variable to every agent.

Create a design decision table identifying unresolved questions and recommended alternatives.

Document the proposal in `study3_environment_design.md`.

Stop after completing the design proposal and present it for review. Do not begin Phase 2 until explicitly authorized.

## 4. Phase 2 — Incremental implementation

After the design proposal is approved, implement the environment in the following stages:

1. Pollutant severity functions.
2. Regional and global pollution indices.
3. Environmental damage to economic growth.
4. Regional and global collapse mechanics.
5. Sector-based economic development.
6. Financial assistance.
7. Catastrophic events and regional probabilities.
8. Disaster preparedness.
9. Full environment integration.

Preserve the previous environment and experimental results.

Do not overwrite previous notebooks, trained models, results, or baseline configurations.

Keep the new mechanisms modular so they can be independently enabled, disabled, and tested.

For every new parameter, document its source, unit, interpretation, and classification.

Maintain straightforward Python code consistent with the existing repository style. Avoid unnecessary abstractions or excessive engineering.

## 5. Phase 3 — Mathematical audits and baseline experiments

Do not train reinforcement learning agents during this phase.

For every newly introduced mechanism, conduct isolated mathematical audits before testing the integrated environment.

Investigate:

- Extreme parameter values.
- Boundary conditions.
- Long-term environmental trajectories.
- Pollution accumulation and recovery.
- Currency conservation and affordability.
- Sector dominance.
- Economic growth and regression.
- Collapse countdown behavior.
- Residual emissions after collapse.
- Catastrophe probabilities.
- Disaster preparedness effectiveness.
- Interactions between mechanisms.

Follow the project's existing calibration approach:

1. Establish a scenario where sustainable development is relatively easy.
2. Establish a scenario where sustainable development is extremely difficult or impossible.
3. Adjust parameters between these extremes.
4. Identify intermediate conditions where development and environmental protection create meaningful competing objectives.

Use deterministic baseline policies and forced catastrophe scenarios before relying on random events.

Test development-only, mitigation-only, no-action, sector-specific, threshold-based, financial assistance, and preparedness strategies.

Do not assume that a balanced environment requires exactly a 50% success rate unless we explicitly define the relevant metric.

Document the results in notebooks with clear tables, plots, and concise observations.

## 6. Implementation constraints

- Do not modify Study 1 or Study 2.
- Do not retrain existing agents.
- Do not select a new RL algorithm yet.
- Do not finalize reward coefficients without review.
- Do not fabricate scientific parameters.
- Do not silently replace missing data with zero.
- Do not present synthetic design choices as empirical findings.
- Do not introduce unrelated features.
- Preserve reproducibility and random-seed control.
- Do not treat the environment as a real-world forecasting model.

## 7. Expected deliverables

The completed work should eventually include:

- Environment design document.
- Design decision table.
- Mathematical equation reference.
- Parameter configuration files.
- Source and parameter documentation.
- Modular environment implementation.
- Unit and integration tests.
- Mathematical audit notebooks.
- Baseline experiment notebooks.
- Updated environment documentation.
- Summary of limitations and unresolved questions.
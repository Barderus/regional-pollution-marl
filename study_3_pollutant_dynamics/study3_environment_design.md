# Study 3 Environmental Redesign — Design Proposal

**Status:** Phase 1 proposal completed and used to guide the user-authorized, versioned v2 prototype. Candidate equations and parameters remain provisional pending mathematical audits and review.

This proposal follows `environmental changes.md` and the supporting Study 3 research package. It preserves the existing synthetic environment and saved results as a legacy baseline. A new versioned environment should carry the redesign so prior notebooks, Q-tables, and evaluations remain reproducible.

All proposed collapse thresholds, aggregation weights, economic damage coefficients, action costs, event shocks, and preparedness parameters are synthetic design choices unless explicitly identified otherwise. The proposed severity bands are operational labels; they are not scientifically established tipping points.

## 1. Current model and evidence review

The source environment has four regions and annual steps. The pollutant-only implementation uses different state meanings and update equations:

| Pollutant | Current state and equation | Unit and key limitation |
|---|---|---|
| PM2.5 | Baseline annual exposure plus a static source-receptor mapping of annual emissions deviations. | µg/m³; coefficients and cross-region transfer are scenario assumptions. Exposure is recalculated, not stored as a mass stock. |
| CO2 | One global concentration path plus regional emissions deviations convolved with a multi-timescale impulse response. | ppm and Gt CO2/year; the observed background path and reference-emission deviations must not count the same emissions twice. |
| Nitrate-N | Regional water mass with continuous discharge flushing and denitrification, converted to concentration using a stylized water volume. | kg N and mg N/L; the water boxes and replicated regional parameters are assumptions. |
| Lead | Regional persistent total soil mass; mobile fraction and export are modeled separately. | kg Pb and derived mg/kg; mobile mass is not an exposure dose or bioavailability estimate. |

The integrated model adds regional EDI, currency, income, damage to income, mitigation projects, and eight bundled actions. Damage coefficients, economic values, project costs/effects, and regional profile multipliers are exploratory assumptions. Its baseline has no environmental terminal failure and does not model sector development, transfers, catastrophes, preparedness, or collapse.

Notebooks 00–13 document pollutant equations, empirical parameter ranges, regional economic assumptions, damage, mitigation, and deterministic fixed-policy baselines. Notebooks 14–17 contain tabular Q-learning pilots, scenario coverage and duration comparisons, and observation-space comparisons. The existing RL observations are local pollutant/economic values plus shared CO2 and year. Existing agents use independent region-level policies and local, global, or mixed rewards. The current saved RL results apply to the old environment and must not be silently reinterpreted as results for the redesign.

The main evidence limitations are recorded in `research_package/study3_final_research_report.md`, `research_package/study3_research_package/outputs/remaining_data_gaps.csv`, and the parameter and sector tables in that output directory:

- WHO/EPA PM2.5 values, EPA nitrate drinking-water limit, USGS soil-lead percentiles, and EPA lead action levels are comparison anchors, not ecological or collapse thresholds.
- CO2 concentration and its impulse response are supported as global atmospheric quantities; there is no evidence-backed ppm collapse threshold.
- Sector intensities combine inventories with different scopes and units. The first-pass table reports kg emitted/released per $1 million of 2017 value added and is a proxy, not a harmonized regional production function.
- The agricultural nitrate dataset estimates yield-scaled leaching (about 0.6–9 kg N per tonne of crop output for the cited Midwest analysis); this is not surface runoff. TRI nitrate compounds are not nitrate-N.
- Elemental lead releases and lead-compound mass must remain separate. The reported 2017 energy-sector lead-compound release is exceptionally large and requires facility-level validation. Missing inventory cells mean unknown, not zero.
- NOAA hazard weights cover six weather types and use thresholded 2000–2024 records. Earthquake, tsunami, and volcano catalog criteria differ. The catalogs cannot be pooled as an empirical nine-hazard probability distribution.
- FEMA/NIBS benefit-cost ratios and hazard case studies do not provide a universal DPI effect, direct EDI loss, or recovery coefficient.

## 2. Recommended state and severity model

### 2.1 Pollutant severity functions

Retain the existing four pollutant state variables and physical units. First convert total lead stock to the model's soil concentration proxy using the declared soil parcel mass; never apply a soil threshold to mobile lead mass. For categorical labels, use the candidate boundaries specified in `environmental changes.md`:

| Level | PM2.5 (µg/m³, annual) | CO2 (ppm, shared) | Nitrate-N (mg N/L) | Total soil Pb (mg/kg) |
|---|---:|---:|---:|---:|
| Normal | ≤5 | ≤350 | ≤1 | ≤18.1 |
| Moderate | >5–9 | >350–420 | >1–3 | >18.1–44.5 |
| High | >9–15 | >420–560 | >3–10 | >44.5–200 |
| Critical | >15–35 | >560–840 | >10–30 | >200–600 |
| Extreme | >35 | >840 | >30 | >600 |

These are candidate operational categories. PM2.5 annual model values must not be compared directly with daily limits or treated as equivalent to a three-year regulatory design value. The lead bands refer to total soil concentration in the modeled parcel, not to mobile concentration or human dose.

Use an additional continuous dimensionless severity `s_i∈[0,1]` for each pollutant. Recommended initial mapping is piecewise linear through synthetic ordinal anchors at the categorical boundaries: `s=0` at the upper Normal boundary, then `0.2`, `0.45`, `0.75` at the upper Moderate, High, and Critical boundaries, respectively, and `1` at a synthetic upper Extreme reference. Candidate upper Extreme references for sensitivity runs are twice the Critical upper bound: PM2.5 70 µg/m³, CO2 1,680 ppm, nitrate-N 60 mg N/L, and soil Pb 1,200 mg/kg. Above that reference, clamp to one. Interpolate linearly between knots. The anchor scores and upper Extreme references are synthetic; repeat analyses with smooth saturating alternatives such as `s_i=1−exp(−θ_i max(0,c_i−b_i))` and with different knot values.

For PM2.5 exposure, nitrate concentration, and lead concentration, evaluate severity on their own current exposures. CO2 severity uses the shared atmospheric ppm state once. Retain raw concentration, stock, pollutant-specific category, and score in environment diagnostics. Severity is not a replacement for physical transport, persistence, or recovery equations.

### 2.2 Regional and global risk aggregation

Do not combine raw concentrations or stocks. The first candidate to implement and audit is an unweighted noisy-OR over the three local pollutants:

```text
R_r = 1 − (1 − s_PM,r)(1 − s_N,r)(1 − s_Pb,r)
```

`R_r∈[0,1]` is a dimensionless regional risk score. It rises when multiple pollutants co-occur and a sufficiently severe single pollutant cannot be averaged away. The equal component treatment is a synthetic starting point, not a valuation claim. Compare it against a weighted additive mean, weighted geometric mean, nonlinear power mean, and maximum-based form. Report all pollutant components alongside each aggregate.

For global risk, count shared CO2 once and aggregate the four regional risks with equal regional contributions:

```text
G = 1 − (1 − s_CO2) × ∏_r (1 − 0.25 R_r)
```

`G∈[0,1]` is dimensionless. The equal 0.25 regional weights are synthetic. With this form, CO2 alone can put the global system into a critical state; high risk across several regions can also do so. A single collapsed region does not, by itself, force global collapse. Use alternative weights and aggregators in sensitivity analyses before fixing thresholds. The global calculation includes all regions, active or collapsed.

## 3. Collapse, countdown, and permanent damage

Implement regional and global collapse as distinct irreversible state machines. Proposed initial behavior:

1. A region enters critical conditions when `R_r ≥ τ_R`; the global system enters critical conditions when `G ≥ τ_G`. Candidate values are `τ_R=0.75` and `τ_G=0.65`, both synthetic and subject to grid search.
2. On a transition from noncritical to critical, increment an integer permanent-damage counter `P` by one. The counter never decreases.
3. On the first critical-zone entry, start with the full base duration; on later entries use `T_eff=max(T_min,T_0−d(P−1))`, where `P` is the permanent-damage count and `d` is countdown shortening per accumulated point. Candidate values are `T_0=6` consecutive annual steps, `T_min=1`, and `d=1`. Sweep `T_0=3…10`, `T_min=1…3`, and alternative damage shortening (e.g. one year per one or two accumulated points).
4. Each year that the corresponding risk remains critical, decrement the countdown by one. When it reaches zero, collapse occurs.
5. If the risk falls below critical before collapse, clear the active countdown. On a later re-entry, add another permanent-damage point and compute a shorter countdown. This reset rule preserves consecutive exposure while making repeated crises matter.

The counters, thresholds, and durations are game-design parameters, not estimates. Consider a documented grace band/hysteresis as an alternative to avoid countdown toggling from tiny numeric changes; if used, leaving critical could require risk to fall below `τ−δ` for one full year, with `δ` swept as a sensitivity parameter. Do not silently change the requested reset semantics.

After regional collapse, set the region inactive permanently. Its agent cannot develop, mitigate, prepare, or transfer assistance; no active region can restore it. Freeze the collapsed region's EDI and discretionary currency. Apply a pollutant-specific residual-production/emission fraction to its pre-collapse production flow (candidate sensitivity 0.1–0.5 by pollutant, entirely synthetic); keep this flow separate from accumulated stocks. Continue pollutant transport, persistence, and natural recovery. Include the collapsed region's environmental state in `G`.

Global collapse has its own permanent-damage counter and countdown. When its countdown expires, terminate the episode for all regions. With the proposed global aggregator, `G` can cross the global critical level due to shared CO2 alone or due to simultaneous regional environmental stresses. Regional collapse events alone are not a global terminal condition.

Do not decide in this proposal whether Extreme conditions accelerate countdowns or cause immediate collapse. The baseline design should not assume immediate collapse; compare (a) no extra acceleration and (b) one extra countdown decrement per Extreme year. Immediate collapse should remain a separately reviewed option.

## 4. Environmental damage and economic growth

Remove the current direct pollution multiplier on income if environmental damage is applied to EDI growth. Retain the income/EDI relation as an economic mapping, not as a second pollution-damage channel. For each pollutant, maintain an optional lagged severity state:

```text
ŝ_i,r,t = λ_i s_i,r,t + (1−λ_i) ŝ_i,r,t−1
λ_i = 1 − exp(−1 / L_i)
q_r,t = max(q_min, exp(−Σ_i θ_i ŝ_i,r,t))
```

`L_i` is a response time in years; `θ_i` is a dimensionless synthetic damage weight; `q_min` bounds the development effectiveness factor away from zero. PM2.5 and nitrate can begin with current-year exposure (no assumed lag); CO2 and lead histories can be compared using the existing lag mechanism. Candidate sensitivity grids: `L_CO2=5–20 years`, `L_Pb=2–10 years`, `θ_i=0–1.5`, `q_min=0.25–0.75`. No coefficient is empirically established for EDI. The ranges are experimental sweep bounds, not calibration results.

Let `g_s` be the potential EDI gain for a chosen sector development action, in EDI points/year, and `m_r=max(0,R_r−τ_D)` be excess regional stress above a synthetic damage reference. Apply:

```text
ΔEDI_r = g_s q_r,t − β m_r² − L_event,r,t
EDI_next = clip(EDI_r + ΔEDI_r, 0, 100)
```

For `maintain` and non-development actions set `g_s=0`. `β` is a synthetic regression coefficient in EDI points/year; `L_event` is a distinct event-related EDI point shock/recovery effect, not pollutant damage. Sweep `β` from 0 to 12, and `τ_D` around 0.5–0.8. Severe pollution can then cause negative EDI growth even while a region invests, while the environmental productivity factor also reduces investment effectiveness. EDI remains bounded. Income continues to depend on EDI and the existing economic income process; environmental damage affects it through EDI only. This avoids applying the same pollution loss once to income and again to EDI.

## 5. Sector-based development

Use one regional EDI as the aggregate development outcome plus five sector activity/capital shares `x_r,s` summing to one. Do not create five independent EDI scores: sector-level GDP-like states would add unsupported outcomes and a larger observation burden. A development action invests in one sector and adjusts its activity share with a bounded update (e.g. investable share `x'_s = x_s + a(1−x_s)`, with `a` a synthetic action tier); renormalize the remaining shares proportionally. Sector mix influences emissions and future growth, while the region has one EDI.

Use the BEA 2025 regional industry value-added totals only to form initial relative mix proxies through a documented, mutually exclusive NAICS crosswalk. Candidate mapping: Agriculture to NAICS 11; Manufacturing to 31–33; Energy to mining plus utilities; Technology to Information; Services to the private-sector residual after removing the other four mapped sectors. Verify no overlap and record unassigned activities. Nominal value added is not real growth, investment, or future sector potential.

Use `sector_investment_intensity.csv` as a relative cost prior only: Agriculture 19.4%, Manufacturing 11.8%, Energy 33.2%, Technology 18.4%, Services 5.7%. A candidate relative action cost is `c_s = c_0 (I_s/I_ref)^η`, where `I_s` is the ratio, `η∈[0.5,1]` is a synthetic curvature, and `c_0` is the current abstract cost scale tested over 10–100 currency units. This is not a dollar action cost or measured marginal capital requirement. Sector growth gains `g_s` should initially be equal across sectors or narrowly bounded around a shared base (e.g. 0.75–1.25×); test dominance and do not set growth rates from nominal sector GDP changes.

For annual sector flows, use `activity_r,s = production_r,s × x_r,s` and emissions `E_r,i = Σ_s activity_r,s I_s,i κ_i`, where `I_s,i` is a source-specific intensity proxy and `κ_i` is a transparent scale bridge to the existing annual pollutant inputs. Calibrate only the bridge needed to match the current reference scenario; do not claim the resulting annual regional flux is empirically calibrated. Keep the original observed/background and reference flows intact so the redesign does not double-count them.

The supplied national intensity table is in kg per $1 million of 2017 current-dollar value added, with different pollutant scopes. Use it only to rank or scale relative scenarios until activity is consistently expressed in the matching value-added basis. Required safeguards:

- For agricultural nitrate, use a separate yield-scaled nitrate-N leaching pathway (0.6–9 kg N per tonne as a sensitivity range) and a distinct, lower surface-runoff case. Do not derive farm nitrate solely from TRI point releases or treat compound mass as nitrate-N.
- Use elemental lead only for a Pb mass flow. Keep lead compounds separate, do not apply a molecular conversion without compound identities, and exclude the unusual energy-sector compound total pending facility-level validation.
- Missing sector pollutant data remain explicitly missing. Use a documented uncertainty interval or a sector-specific unknown flag; do not substitute zero.
- Assign electricity generation emissions to Energy once. Do not also add them as indirect emissions to Manufacturing, Technology, or Services unless a separate scope-2 channel is defined and removed from Energy to avoid double counting.
- Keep legacy lead soil stock and diffuse resuspension distinct from current sector production flows.

## 6. Financial assistance, catastrophes, and preparedness

### 6.1 Assistance

Make transfers voluntary, active-region-only discrete actions. A donor selects one active recipient and one amount tier (candidate 5% or 20% of the donor's available currency). Deduct the full amount before recipient credits; credit 90% and destroy 10% as transaction cost. This guarantees no currency creation and no negative donor balance. Transfers resolve simultaneously from start-of-year balances, with at most one outgoing transfer per donor and one selected action per agent. The recipient can be selected without access to its full balance; expose only other-region active/inactive status and optionally a coarse public distress bin. Collapsed regions cannot send or receive.

The tier fractions, amount discretization, and any distress signal are design choices. Compare them against fixed amounts tied to a small share of the existing annual income, while keeping abstract currency units distinct from USD.

### 6.2 Episode-level catastrophe trigger and conditional mix

At reset, draw one Bernoulli trigger `Z~Bernoulli(0.01)` for the episode. If triggered, draw one step uniformly from `1…episode_steps`; this is a 1% chance per episode, not per step or year. At that step draw hazard type and a spatial footprint. Base recommendation for a documented *synthetic* prior:

- Reserve 90% of the conditional hazard-type mass for the six NOAA weather categories and retain their published normalized 2000–2024 conditional mix: drought .019440, flood .352487, hurricane .041738, tornado .133791, wildfire .046598, winter storm .405946.
- Reserve 10% for the three geophysical types and assign equal conditional weights (1/3 each) to earthquake, tsunami, and volcanic eruption because their record criteria and observation windows are not comparable. The 90/10 allocation and equal geophysical split are explicitly synthetic. Sensitivity alternatives should allocate 75/25 and 95/5; do not describe any nine-hazard mix as empirical.
- For weather location, start with `regional_catastrophe_probabilities.csv`, applying a small symmetric pseudocount (candidate 0.5 qualifying record per region) so no region has a literal zero probability from incomplete records. For earthquake, tsunami, and volcano, use their region-coded historical counts with the same smoothing only as a rough conditional prior; regional probabilities remain synthetic due to incompatible catalogs, selection rules, and exposure. Consider coastal/volcano/seismic scope masks as a separate optional spatial model, not as evidence of zero risk elsewhere.
- Sample a hazard-specific footprint, not four independent disasters. A footprint may cover one or several regions, or have a shared/global pathway only for event types and mechanisms that justify it. This prevents a regional event from being copied as a large global shock.

At event onset, sample severity from low/medium/high scenario quantiles when suitable source distributions exist. Where the data do not provide comparable severity, use an explicit scenario tier, not invented probability distributions. Event module outputs should separate direct production disruption, physical pollutant-flow pulse, infrastructure/recovery state, and any direct EDI shock. The historical studies provide event-specific examples (e.g. wildfire nutrient export, hazard recovery periods, selected loss anchors), not universal pollutant or GDP multipliers. Keep all direct coefficients synthetic until an event/asset mapping is defined.

### 6.3 Disaster Preparedness Index

Each region has DPI in `[0,100]`. Without investment or maintenance:

```text
DPI_next = max(0, DPI_t − δ)
```

Candidate `δ=2–10` DPI points/year is a synthetic sweep; the research package does not support a universal decay rate. Offer two discrete investment tiers which add a bounded DPI amount and cost abstract currency. Candidate increments are +5 and +15 points; candidate costs are 1–5 currency units per point, all synthetic. Apply diminishing returns through:

```text
p(DPI) = DPI / (DPI + k),  k in [20,60]
reduction_h = η_h p(DPI),  0 ≤ η_h ≤ 0.7
```

`η_h` varies by hazard and must remain below one so preparedness cannot eliminate consequences. Candidate values/ranges require evidence for a named asset/intervention before calibration. DPI cannot reverse regional collapse and does not affect event occurrence. Evaluate economic justification per episode using `0.01 × conditional avoided loss`, the event-specific effectiveness, and the simulated episode horizon; do not annualize 1% or treat a lifetime benefit-cost ratio as a per-event reduction.

## 7. Proposed state, observation, action, and reward interfaces

### Regional environment state

Keep continuous physical/economic values in the environment state. Add only what transitions require:

- existing pollutant values and stock/flow ledgers;
- pollutant severity categories and continuous scores, regional `R_r`, global `G`;
- EDI, cash, income base, five sector shares and production/activity;
- lagged severity/exposure history used in damage;
- regional active/collapsed flag, countdown remaining, permanent-damage counter;
- DPI;
- event trigger/selected step/hazard/footprint and persistent recovery state;
- pre/post-transfer balances and recipient credits for conservation audit.

Global state holds shared CO2 concentration and its response cohorts, `G`, global countdown and permanent damage, episode catastrophe draw, and episode termination flag. Do not duplicate CO2 as four physical states; regional observations may each read the same value.

### Agent observation

Preserve decentralized policies. Provide each active agent its current local observation: existing EDI, currency bin, local PM2.5/nitrate/total-soil-lead information, shared CO2, year, a compact sector-mix category, local risk bin, countdown phase (inactive / early / late critical), permanent-damage bin, DPI bin, and its local recovery/stress indicator. Give each agent only public peer active/inactive flags needed to avoid targeting collapsed regions; consider a single coarse distress bin only after documenting why transfers require it. Expose a small public global-risk/countdown indicator only if the decision review agrees it is needed. Do not expose every region's pollution, income, cash, DPI, and countdown by default.

The state encoder must provide the same ordered categorical fields to all algorithms. Tabular Q-learning stores sparse tuples; DQN and PPO receive the same bins normalized to `[0,1]` (or documented one-hot encoding if scaling audits favor it). Store feature names and bin edges in run settings and model metadata.

Approximate complexity: the current eight encoded features yield 54,432 possible tuples per region. Adding roughly 6–8 compact feature groups (3–6 categories each) gives a theoretical product in the tens to hundreds of millions of tuples per agent before peer-status flags. Q-learning remains sparse but faces worse coverage; DQN/PPO share an 8+ feature neural input and can generalize but still need coverage diagnostics. Keep observations at the minimum compact set and compare current, compact, and expanded versions in baseline experiments.

### Discrete action space

Use one discrete action per active region per year for all three algorithms. Recommended first v2 action set (18 nominal actions):

| Action family | Count | Initial choices |
|---|---:|---|
| Maintain | 1 | No discretionary investment or transfer. |
| Sector development | 5 | Invest in Agriculture, Manufacturing, Energy, Technology, or Services. |
| Environmental mitigation | 4 | Prevention package, cleanup package, lead containment, balanced package. |
| Preparedness | 2 | Small or large DPI investment. |
| Financial assistance | 6 | Small or large transfer to each of the other three regions. |

Use a shared validity/action-mask interface. For collapsed agents, only `maintain` is valid and the environment skips learning/action execution for that inactive agent. For an unaffordable investment or transfer, execute no purchase/transfer, record it as an invalid/unaffordable choice, and apply the same explicit transition/reward handling for every algorithm. Do not let an invalid action create currency or unintended negative balances. Keep action order and mappings stable and save them with checkpoints.

Tabular Q-learning must explore and select only valid actions; DQN must mask invalid action values for selection and bootstrap targets; PPO must mask invalid logits in both collection and likelihood evaluation. These interfaces are required before the new environment is enabled for any algorithm. Preserve a legacy 8-action adapter for existing models; do not reinterpret its saved action indices.

### Reward alternatives (coefficients unresolved)

No final reward coefficients are proposed. Compare:

1. **Local progress:** local EDI change, local pollution-risk change, development/mitigation cost and local collapse outcomes.
2. **Shared global objective:** mean regional EDI progress, global risk change, and system collapse outcome; explicitly account for collapsed regions rather than dropping them from means.
3. **Mixed objective:** `r_r = λ r_local,r + (1−λ) r_global`, with `λ` swept, not fixed.
4. **Potential-based shaping alternative:** use changes in a bounded environmental/economic potential with terminal collapse penalty, preserving the declared base objective as far as the selected formulation permits.

Reward should distinguish step change from level, avoid rewarding emissions simply because a region is already collapsed, and avoid giving repeated transfer rewards for currency merely moving between agents. Report reward components and policy outcomes separately. Do not finalize the coefficients until design review and deterministic baseline analysis.

## 8. Annual transition order

Recommended order for a deterministic annual step (with the preselected event applied at its selected annual index):

1. Build current observations and action masks; collect one action for each active agent.
2. Validate actions against the start-of-year state. Resolve simultaneous transfers from donor start balances; debit donors, credit recipients at 90%, destroy the 10% fee, and record the ledger.
3. Pay sector, mitigation, and preparedness costs from remaining available currency. Activate project delays/persistence consistently with existing project semantics. Failed purchases create no project.
4. Update sector composition and production activity from start EDI, chosen sector investment, and current recovery state. Calculate pollutant-specific flows, then apply prevention and collapsed-region residual-emission factors. Keep reference/baseline CO2 accounting distinct from the background trajectory.
5. If this is the selected catastrophe step, apply its footprint, severity, event-specific pollutant flow or stock pulses, disruption and recovery-state changes. Do not replace existing stocks with emissions reductions.
6. Advance pollutant processes using existing pollutant-specific equations, mitigation removal, physical flows, and explicit regional transport. Audit mass balance per pollutant. Compute annual concentration and soil proxy in their declared units.
7. Convert concentrations/stocks to categorical severity and continuous scores; compute every regional `R_r` and once-only global `G` including collapsed regions.
8. Update exposure-history states, DPI decay/investment, recovery stocks, permanent-damage counters, and critical countdowns. Apply irreversible regional/global collapse conditions.
9. Calculate environmental development factor and EDI changes, including pollution regression and event shock, then clip EDI to `[0,100]`. Calculate income once from the economic model and the resulting development state; credit income after action costs. Do not apply the old pollution income haircut on top of EDI damage.
10. Calculate local/global/mixed reward components, terminal/truncation flags, next observations, and a complete transition ledger. Global collapse terminates all agents; regional collapse only deactivates that region.

The event year can be selected at reset while its details remain hidden from agents until event onset. Seeds must reproduce episode trigger, year, type, region footprint, and severity draws.

## 9. Module organization and staged implementation

Keep the current implementation and artifacts intact. Implement the next version in small modules, with new parameters in versioned configuration:

| Proposed module | Responsibility |
|---|---|
| `environment_v2.py` / `integrated_environment_v2.py` | Versioned transition coordinator and legacy adapter boundary. |
| `severity.py` | Categorical and continuous pollutant severity, unit validation. |
| `pollution_indices.py` | Candidate regional/global aggregators and diagnostic components. |
| `collapse.py` | Regional/global state machines, timers and permanent damage. |
| `sector_economics.py` | Sector shares, activity, relative costs and emissions bridges. |
| `environmental_damage.py` (new API or versioned extension) | Exposure history, growth factor and EDI regression; no duplicate income haircut. |
| `financial_assistance.py` | Transfer validity and conservation ledger. |
| `catastrophes.py` | Episode trigger, conditional type/location prior, footprint, severity and recovery states. |
| `preparedness.py` | DPI action, decay and hazard-specific consequence modifier. |
| `environment_v2_parameters.py` | Versioned reference/low/high and audit configurations, source/classification metadata. |
| `rl_formulation.py` or new `rl_formulation_v2.py` | Shared state encoder, action masks, reward components and legacy compatibility. |

Keep tabular Q-learning, DQN, and PPO trainers algorithm-specific but make their environment-facing observation, action-mask, reward, done, and metadata contracts identical. Never load old models into v2 unless the saved configuration explicitly matches the observation and action schema.

Implementation order follows `environmental changes.md`: (1) severity, (2) indices, (3) growth damage, (4) collapse, (5) sectors, (6) assistance, (7) catastrophes/probabilities, (8) preparedness, (9) integration. Preserve the previous environment and experiments. No agent retraining is part of implementation or Phase 3 mathematical audits unless separately authorized.

## 10. Validation plan

### Isolated deterministic audits

- Severity: exact boundary tests, monotonicity, unit conversion, zero/negative rejection, saturation, annual-vs-daily PM2.5 labels, total-vs-mobile lead.
- Aggregation: all-zero, one-pollutant extreme, multiple moderate pollutants, one-region extreme, all-four-region high, CO2-only high; demonstrate components and compare candidate aggregators.
- Transport/stocks: per-pollutant mass-balance residuals, no negative stocks, PM2.5 exposure response, global CO2 counted once, nitrate concentration-volume consistency, lead mass persistence.
- Damage: zero damage baseline, monotone productivity response, lag history, high-risk regression, EDI lower/upper bounds, income not damaged a second time.
- Collapse: threshold entry/exit, countdown reset, repeated entry permanent damage, countdown shortening, minimum duration, separate regional/global collapse, inactive agent action mask, post-collapse residual emission, continued pollutant recovery, global inclusion of collapsed pollution.
- Sector economy: action affordability, share normalization, regional initial mix, no universal dominant sector, one-sector-only runs, emissions ranking sensitivity, missing-vs-zero values, nitrate pathway/mass conversion, lead form accounting, CO2/power double-count check.
- Transfers: donor affordability, recipient credit exactly 90%, fee exactly 10%, no currency creation, simultaneous transfers, self/invalid/collapsed target rejection, no collapsed-region receipt.
- Catastrophe: deterministic forced event at every step and each hazard/region; trigger sampling has 1% episode-level probability by construction; type/footprint distributions sum to one; no inadvertent per-step trigger; reproducible seeds; regional event scope does not automatically become global.
- Preparedness: bounds 0–100, decay, diminishing returns, event-specific effectiveness, nonzero residual damage at DPI 100, no influence on occurrence/collapse restoration, expected-avoided-loss accounting.
- Algorithms: identical feature order/bin edges/action indices/masks across tabular Q-learning, DQN, PPO; legal action selection and target/likelihood masking; checkpoint settings encode environment version; legacy checkpoint load remains tied to old environment only.

### Integrated deterministic baselines

Follow the project's easy / intermediate / difficult sustainability calibration approach. Compare no-action, development-only, mitigation-only, each sector, fixed threshold policies, aid enabled/disabled, preparedness enabled/disabled, and forced catastrophe scenarios. Sweep parameter ranges instead of selecting a 50% success rate as a target. Keep stochastic catastrophe frequency experiments separate from forced-event mechanism audits. Record tables, plots, seed settings, units, model version, and limitations in new notebooks. Do not train RL agents during this phase.

## 11. Design decision table

| Decision | Recommended starting option | Alternatives / unresolved issue | Status |
|---|---|---|---|
| Severity bands | Use the supplied five operational bands; label as synthetic risk categories. | Shift bands or use different continuous knot values; no universal collapse cutoffs exist. | Review required |
| Continuous severity | Piecewise linear knots, saturating at synthetic upper Extreme reference. | Exponential, logistic, or threshold-relative response. | Audit all forms |
| Regional aggregate | Three-pollutant noisy-OR, preserve components. | Weighted additive, geometric, nonlinear, max, hybrid. | Weights/threshold synthetic |
| Global aggregate | Shared CO2 once plus equal-weight regional noisy-OR. | Alternative regional weights; max-plus-additive stress. | Audit CO2-only and combined trigger |
| Critical risk and countdown | `τ_R=.75`, `τ_G=.65`, base six years, minimum one; permanent entry counter shortens future timer. | Different thresholds/durations, hysteresis, extreme acceleration or immediate collapse. | No final selection |
| Regression | Exponential severity productivity factor plus quadratic excess-risk EDI regression. | Piecewise/sigmoid damage and no-regression reference. | Coefficients synthetic |
| Sector state | One regional EDI plus five activity shares. | Separate sector-specific EDI states. | Recommended aggregate, review growth interpretation |
| Sector parameters | Regional BEA shares; national emission/investment intensities as relative proxies only. | Build aligned regional physical inventories before calibration. | Regional data gaps remain |
| Assistance amount | Two proportional tiers, 5%/20% available cash to one active recipient. | Fixed small/large amounts or percentage of annual income. | Action-space/behavior audit |
| Catastrophe type mix | 90% NOAA six-weather conditional distribution, 10% equal split among geophysical types. | 75/25 and 95/5 sensitivity; no unified empirical nine-type mix. | Entire nine-type prior synthetic |
| Hazard footprint | One selected event with hazard-specific, possibly multi-region footprint. | Independent region draws (not recommended). | Footprint table needs review |
| Preparedness | DPI 0–100, two investment tiers, explicit decay and saturating hazard-specific loss reduction. | Asset-specific preparedness states and intervention models. | Costs/decay/effects synthetic |
| Observation disclosure | Local state, shared CO2, limited public peer-active status, compact global risk signal. | Add coarse peer distress or global signals after ablation. | Limited-info review |
| Action space | 18 discrete actions and common validity masks. | Add tiers/combined actions; could sharply increase output and sparse coverage. | Validate all algorithms |
| Reward | Compare local, global, mixed, and potential-based shaping. | Keep existing reward as legacy baseline only. | Coefficients not finalized |

## 12. References and source files

Primary local evidence reviewed for this proposal:

- `research_package/study3_final_research_report.md` — current source audit, pollutant benchmarks, sector proxies, event evidence, parameter treatment, and audit recommendations.
- `research_package/study3_research_package/outputs/master_parameter_reference.csv` and `normalized_simulation_parameters.csv` — parameter units, evidence classifications, and gaps.
- `research_package/study3_research_package/outputs/remaining_data_gaps.csv` — unresolved regional-sector, nitrate, lead, hazard, and preparedness parameters.
- `sector_emission_intensity_comparable.csv`, `sector_investment_intensity.csv`, `sector_economic_profiles.csv`, `regional_gdp_by_industry_2025.csv` — first-pass sector evidence and scope notes.
- `regional_catastrophe_frequencies.csv`, `regional_catastrophe_probabilities.csv`, `catastrophe_type_probabilities.csv`, `catastrophe_joint_probabilities.csv`, and `historical_geophysical_counts_1900_2025.csv` — incompatible weather/geophysical evidence and conditional allocation inputs.
- `lead_sector_release_2017.csv` — elemental and compound lead release distinction and validation issue.
- Current implementation: `environment.py`, `integrated_environment.py`, `pollutant_models.py`, `scenario_parameters.py`, `environmental_damage.py`, `damage_parameters.py`, `regional_economics.py`, `economic_parameters.py`, `mitigation.py`, `mitigation_parameters.py`, `development_costs.py`, `rl_formulation.py`, `dqn_agent.py`, `dqn_training.py`, `ppo_agent.py`, and `ppo_training.py`.

Source references summarized in the report include WHO air-quality guidelines; EPA PM2.5 standards, nitrate drinking-water limit, and residential soil-lead guidance; USGS soil geochemistry, nitrate, earthquake, and volcanic information; NOAA GML CO2 observations and Storm Events/hazard catalogs; BEA state GDP by industry; EPA NEI, GHG, TRI, and DMR inventories; USDA crop/nitrate evidence; FEMA tsunami and disaster loss studies; and NIBS/NIST preparedness analyses. Each is tied to the reported scope and limitations in the research package; none supplies a universal Study 3 collapse or EDI parameter.

# Study 3 — Final Research Report

**Prepared:** 26 November 2026  
**Purpose:** Consolidated empirical evidence, parameter recommendations, and remaining limitations for the Regional Pollution MARL Study 3.  
**Canonical report:** This document replaces the separate research report, quantitative supplement, and follow-up brief. Supporting datasets and processing scripts accompany it in the Study 3 research package.

## Executive summary

Study 3 already has an annual, four-region pollutant stock-flow model, coupled in the integrated environment to a small EDI/currency economy. The pollutant state variables do not share a common meaning: PM2.5 is an exposure concentration; CO2 is one globally shared atmospheric concentration; nitrate is regional water-column mass converted to mg N/L; lead is regional soil stock, with a modeled mobile fraction. Converting each raw quantity directly into a composite index would be dimensionally invalid. Normalize each to a documented benchmark or response function first, retain shared CO2 once in global accounting, and use separate regional and global risk channels.

The science does not provide universal five-level “collapse” cutoffs for any of the four pollutants. Air quality guidelines and drinking-water standards are public-health benchmarks, not ecological collapse laws. PM2.5 health risk is observed below guideline levels and generally has no clear safe threshold. Nitrate ecological effects depend on nutrient limitation, receiving-water type, season, and co-stressors. Lead is persistent and bioaccumulative, with no safe blood lead level for children, but soil mass alone is not an exposure concentration. CO2 has a well-supported climate response and long-lived cumulative effect, but no atmospheric ppm value is an established global-collapse trigger. Severity bands should therefore be framed as operational model bands anchored to evidence, with upper bands explicitly synthetic.

The current damage model reduces income through pollutant-specific exponential damage fractions, then combines them multiplicatively. Its coefficients are explicitly exploratory. The proposed move to EDI growth is conceptually compatible with evidence that pollution affects labor, health, agriculture, and capital, but the model needs a clear distinction between (a) direct level losses, (b) annual growth-rate shocks, and (c) persistent stock damage to avoid counting the same channel twice. A bounded multiplicative productivity factor applied to potential EDI growth is a defensible adaptation; the coefficient and lag require calibration and sensitivity analysis.

For economic sectors, BEA value added and employment data can establish regional weights, while EPA NEI, eGRID, EIA, USDA, and EPA GHGRP provide emissions and activity data. Avoid assigning one pollution profile to a broad sector without choosing a consistent boundary: power emissions are often indirect inputs to manufacturing/services; agricultural nitrate loads are watershed dependent; lead emissions are strongly tied to legacy stocks and specific processes. This follow-up assembled a first-pass national sector comparison per 2017 current-dollar value added. Its pollutant inventories have different boundaries and units, and it is not a harmonized regional exposure dataset; use the table as a documented proxy, not as a calibrated production function.

Disaster preparedness can be grounded in FEMA/NIST risk-reduction and benefit-cost concepts, but no universal DPI-to-damage curve or infrastructure decay rate exists. The episode-level 1% event probability is intentionally synthetic; at that probability, rational investment depends on expected avoided losses over multiple years and the value of avoided disruption, not simply one-year event odds. Regional hazard profiles must be conditional type/location weights derived from event occurrence exposure, not from loss rankings. NOAA Storm Events, USGS catalogs, USDA wildfire records, NOAA tsunami records, and FEMA declarations have different thresholds and coverage; provide uncertainty and avoid treating “no recorded event” as zero hazard.

The central implementation risks are (1) blending concentrations, loads, and stocks; (2) double counting global CO2 in each region; (3) applying economic damages both to EDI growth and income; (4) pollutant mass not being conserved during regional transport/decay; (5) sectors or mitigation actions dominating; and (6) regional collapse forcing global collapse by arithmetic alone. Collapse countdowns can be useful game mechanics if visibly labeled synthetic and tested over broad parameter ranges.

### Main conclusions

- Keep the four pollutant stocks and their units distinct. Use operational severity bands only as scenario labels, not scientifically established collapse thresholds.
- Treat catastrophe occurrence as a **1% probability per simulation episode**, as requested. This is a synthetic trigger; do not annualize it. Hazard type and region distributions are conditional allocations after the episode trigger.
- Use the newly compiled five-sector emission intensities and investment ratios as first-pass proxies with their coverage limits. The pollutant inventory boundaries differ, and national sector ratios cannot stand in for regional exposure or direct policy costs.
- Use NOAA/NCEI event records and FEMA/USGS hazard products as retrospective counts, local hazard exceedance information, and loss anchors. They do not support one universal catastrophe probability, GDP multiplier, or pollutant shock.
- Keep pollutant flows separate from accumulated stocks, especially for CO₂, nitrate, and lead. A fall in current emissions does not instantly remove legacy or environmental stock.

## 1. Study 3 model context

### 2.1 Files and current behavior

Reviewed source paths in Study 3: `environment.py`, `integrated_environment.py`, `pollutant_models.py`, `config.py`, `environmental_damage.py`, `damage_parameters.py`, `regional_economics.py`, `economic_parameters.py`, `development_costs.py`, `mitigation.py`, `mitigation_parameters.py`, `agents.py`, and `evaluation.py`. Repository links: [Study 3 directory](https://github.com/Barderus/regional-pollution-marl/tree/Main/study_3_pollutant_dynamics). The pollutant model is annual; `episode_steps` is configuration controlled. The four regions are Northeast, Midwest, South, West.

| Mechanism | Current implementation and units | Key limitations for next version |
|---|---|---|
| PM2.5 | `pm25_exposure()` adds baseline regional µg/m³ and source-receptor concentration changes. Regional emission deviations are tons/year; transfer coefficient is µg/m³ per 1,000 tons; a cross-region share distributes other-region changes. Exposure is floored at zero. | Linear, static source-receptor mapping; baseline and total modeled emissions change semantics; no atmospheric chemistry, meteorology, or deposition. `PM25_REFERENCE_EMISSIONS_TONS=5,000` is synthetic. |
| CO2 | One global ppm value. `co2_concentration()` adds a configured background trend and each regional emission cohort (GtCO2) multiplied by a multi-exponential response function. | The `CO2_RESPONSE_COMPONENTS` coefficients sum to 1 and include a permanent fraction; do not add region-level ppm values. Configured cohorts are deviations from reference emissions, so interpretation depends on baseline/background consistency. |
| Nitrate-N | Regional stock kg N. Annual continuous first-order loss uses discharge/volume plus denitrification (yr⁻¹); concentration is `1000 × kg / m³` = mg/L. Outflow and denitrified mass are returned. | Current “water volume” and “annual discharge” are stylized regional boxes; no spatial watershed routing or seasonal bloom dynamics. Confirm mass-balance residuals. |
| Lead | Regional total stock kg Pb; annual input added, mobile fraction derived, mobile export fraction removed; mobile stock converted to mg/kg using regional soil mass for the damage calculation. | A single soil mass and mobile fraction cannot represent speciation, pH, land use, dust exposure, or bioavailability. “Mobile” is not equivalent to human dose. |
| Economy | Initial EDI: NE 70, MW 60, South 55, West 75; currency 700/550/450/800 model units; annual income 65/55/50/75 model units; exogenous growth 1.5/1.2/2.0/1.8%. Income scales as base × `(1+growth)^year` × `[(1+EDI)/(1+initial EDI)]^elasticity`. Activity/emissions scale with EDI using separate elasticity. | Income and currency units are abstract; exogenous growth can compound indefinitely; EDI capped in equations at 100, but model semantics are not GDP. |
| Damage | Excess above a reference is passed through `1−exp(−x)`. PM2.5 and CO2 use linear excess exponents; nitrate uses squared relative excess; lead uses linear relative excess. Pollutant damage fractions combine as `1−∏(1−dᵢ)` and reduce income. | Coefficients in `damage_parameters.py` explicitly say synthetic/exploratory. Applying the same damage again to EDI growth would double count unless income damage is removed or reinterpreted. |
| Development and mitigation | One development point costs 25 currency units by default; cost shapes constant/linear/quadratic. Prevention reductions per active project range 15–25%, capped at 75%; cleanup, containment, delay and persistence are fixed synthetic values. | These costs/effects have no measured currency basis. A five-year purchase cadence and project lifetimes are not equivalent to asset depreciation evidence. |
| Agents/evaluation | Tabular Q-learning agent; integrated environment docstring says no reward function is defined at this evaluation stage. | Do not assume a tested decentralized reward has already been validated. |

### 2.2 Source-derived current values

The annual pollutant model sets coefficients in `pollutant_models.py`: atmospheric CO2 response components `(0.2173, permanent), (0.2240, 394.4 y), (0.2824, 36.54 y), (0.2763, 4.304 y)`. This corresponds to a standard Bern-type impulse-response form, but matching the exact cited vintage and units should be verified before claiming it is a calibrated Study 3 parameter. Config baseline values are loaded from another parameter module; those values were not available from the reference-file list returned in this review, so they are not reconstructed here. Search/inspect the actual config and data files at the reviewed commit before adapting initial conditions.

## 2. Pollutant benchmarks and effects

The proposed bins below are useful for repeatable scenario tests; they are **synthetic ordinal bins**, not scientifically established collapse thresholds. Empirical benchmarks are shown separately. PM2.5 health risks have no demonstrated zero-risk cutoff. A model's “critical” label must not imply a clinical or ecological tipping point.

| State variable | Empirical quantitative anchors | Candidate bins for scenario labels (all are operational choices) |
|---|---|---|
| Annual PM2.5, µg/m³ | WHO annual guideline 5; U.S. EPA annual standard 9 (3-year statistical form). WHO interim targets include 10, 15, 25 and 35. WHO 24-hour guideline 15 and EPA 24-hour standard 35 are different averaging periods. | Normal ≤5; moderate >5–9; high >9–15; critical >15–35; extreme >35. Do not compare a single annual model step to a regulatory 3-year design value without an explicit mapping. |
| Atmospheric CO₂, ppm | NOAA reports a 2024 global annual mean of 422.8 ppm, about 52% above a ~278 ppm preindustrial reference. The simplified forcing equation, 5.35 ln(C/278), gives ~2.24 W/m² at 422.8 ppm relative to 278 ppm; it is not total anthropogenic forcing. | Normal ≤350; moderate >350–420; high >420–560; critical >560–840; extreme >840. Synthetic bins only; the 420 ppm boundary is rounded and the current observed value falls just above it. |
| Nitrate-N, mg N/L | EPA gives <1 mg/L as typical context for natural surface water (nitrate/nitrite), and 10 mg N/L as the drinking-water maximum contaminant level. Wastewater concentrations can reach ~30 mg/L in EPA educational material. These are not universal aquatic toxicity thresholds. | Normal ≤1; moderate >1–3; high >3–10; critical >10–30; extreme >30. Only the 1 and 10 anchors have contextual/regulatory meaning; other cutoffs are synthetic. |
| Total soil lead, mg/kg | USGS conterminous U.S. 0–5 cm soil survey: median 18.1; 95th percentile 44.5 mg/kg. EPA's 2025 residential soil directive uses 200 mg/kg as a screening level and 600 mg/kg as a removal management level in its applicable program context. Neither is a toxicity boundary. CDC's 3.5 µg/dL blood lead reference value is a population reference, not a safe level. | Normal ≤18.1; moderate >18.1–44.5; high >44.5–200; critical >200–600; extreme >600. Synthetic severity mapping anchored to the national soil distribution and current EPA action values. Compare total modeled stock only after converting with an explicit affected soil mass; modeled “mobile fraction” is not oral relative bioavailability. |

**CO₂ forcing calculation:** (F=5.35\ln(C/278)). Selected concentrations yield approximately 0.04 W/m² at 280 ppm, 1.23 at 350, 2.24 at 422.8, 3.75 at 560, 5.92 at 840, and 7.46 at 1120 ppm. This simplified expression excludes other forcing agents and does not convert concentration directly to regional damage. NOAA also summarizes an industrial-era surface-ocean pH decrease of about 0.1 (~30% increase in hydrogen-ion concentration); that is a global ocean indicator, not a regional acidification response function.

| Driver and exposure | Published estimate | What it can support in Study 3 | Transfer limitation |
|---|---|---|---|
| PM2.5, +10 µg/m³ annual mean | EEA/WHO concentration-response example: about +8% relative all-cause mortality risk. | Direction and a sensitivity range for a health channel, if health is explicitly modeled. | Relative risk is not an EDI or GDP percentage; population baseline and exposure-response specification are required. |
| PM2.5, +10 µg/m³ sustained for 25 days | Daily output fell about 1% at two Chinese factories. | A short-run worker productivity stress test. | Two-site setting; duration and workplace exposure matter. |
| PM2.5, +1 µg/m³ | OECD EU firm study estimates −0.55% same-year labor productivity. Fu et al. estimate manufacturing productivity rises 0.82% when PM2.5 falls by 1 µg/m³ in Chinese firms; model specifications differ. | Bracket for scenario sensitivity, not a universal coefficient. | Different settings, outcomes and model designs; direct use as regional EDI elasticity is unjustified. |
| CO₂ via warming | One 2024 projection estimates GDP level −3.2% at 1.5°C warming (decile range −1.2% to −5.4%) and −10% at 3°C, with losses up to 17% in poorer low-latitude economies. A different NBER model reports −12% world GDP per +1°C and a >20% long-run estimate on its current page. | Competing model outcomes for high/low global-damage scenarios. | These are global or cross-country temperature-response results, not ppm-to-four-region coefficients; results are materially model-dependent. |
| Prenatal air lead, +1 µg/m³ | A historical cohort study estimates −14% adult earnings among women; also reports −2.6% logged earnings among workers, −2.4 percentage points full-year employment, and −1.0 points full-time work. | Evidence that lead exposure can have persistent human-capital effects. | Air exposure in utero is not soil stock, mobile lead, or annual regional exposure; do not transfer the coefficient directly. |
| Upper Mississippi nitrogen control | A modeled 30% annual N-load reduction cost about $1.4B/year and was associated with 36% P-load reduction. | Large-scale watershed-control cost context. | Not damage avoided per mg/L and not a national unit cost. |

For model accounting, a transparent candidate identity is

\[ EDI_{r,s,t+1}=EDI_{r,s,t}+G_{r,s,t}(1-D_{r,t})-L_{r,s,t}, \]

where (G) is potential EDI-point growth/year, (D) is a unitless damage fraction with a documented pollutant/hazard pathway, and (L) is direct event-related EDI points/year. The external studies above do **not** identify the values of (G,D,L) for Study 3. Avoid adding lost output and health-income effects twice if both channels are represented in EDI.

See [pollutant_exposure_response.csv](pollutant_exposure_response.csv) and [pollutant_economic_damage.csv](pollutant_economic_damage.csv) for source-linked rows.

## 3. Regional economy, sector emissions, and investment

BEA's state GDP-by-industry table now provides a consistent state-level value-added snapshot. The downloadable table [regional_gdp_by_industry_2025.csv](regional_gdp_by_industry_2025.csv) sums state and DC current-dollar values into the four Census regions, preserving BEA line codes and including 2020 and 2024 comparison years. In 2025, total regional GDP was $5.84T Midwest, $5.97T Northeast, $10.96T South, and $7.92T West. Selected industries (billions of current dollars):

| 2025 BEA value added, $B | Northeast | Midwest | South | West |
|---|---:|---:|---:|---:|
| Agriculture, forestry, fishing and hunting | 13.2 | 93.5 | 64.8 | 84.4 |
| Manufacturing | 405.8 | 813.8 | 1,078.1 | 632.4 |
| Utilities | 88.3 | 105.0 | 197.8 | 116.6 |
| Information | 379.7 | 183.1 | 420.8 | 782.8 |
| Finance, insurance, real estate, rental, leasing | 1,683.2 | 1,298.8 | 2,373.8 | 1,566.0 |

These are nominal value-added levels, not real growth rates, capital expenditure, or sector “growth potential.” They show meaningful regional specialization (e.g., manufacturing is largest in the South; information is largest in the West). BEA definitions are broader than the model's action categories. The 2025 regional totals sum to $30.70T; the small difference from BEA's national total reflects state/DC coverage and should not be allocated to a Census region. The BEA state/DC-to-Census-region aggregation and industry crosswalk are documented in the accompanying CSV.

The EPA 2017 source-attributed air inventory, industry-attributed CO₂ estimates, TRI/DMR point-source water releases, and TRI ground releases can be aligned by NAICS and divided by 2017 BEA value added. The table reports **kg emitted or released per $1 million of current-dollar value added**. The emissions source totals and intensity denominators are also in [sector_emission_intensity_comparable.csv](sector_emission_intensity_comparable.csv).

| Model sector | PM2.5 to air | CO₂ | Nitrate compounds to water | Elemental lead to ground |
|---|---:|---:|---:|---:|
| Agriculture | 4,341 | 243,191 | 0.067 | Not available |
| Manufacturing | 124.1 | 425,646 | 5.156 | 0.01285 |
| Energy (mining + utilities) | 318.9 | 2,593,227 | 0.730 | 0.01580 |
| Technology/information | 0.102 | 1,447 | Not available | Not available |
| Services/residual | 28.51 | 64,517 | 0.000203 | 0.00504 |

The large CO₂ intensity for the combined energy grouping is consistent with the high emissions and comparatively smaller value-added denominator. The inventory boundaries matter: PM2.5 is an EPA source-attributed emissions inventory; CO₂ is fossil/process CO₂, not CO₂e; nitrate is chemical-compound mass in reported point-source water releases (not nitrogen mass and not diffuse agricultural runoff); and lead is elemental lead reported as a ground release (not lead compounds or diffuse deposition). TRI omissions are **unknown, not zero**. The numeric values across different pollutants are not directly comparable because they refer to different environmental media and reporting systems.

Sources: [EPA 2017 air criteria and hazardous pollutant industry inventory](https://catalog.data.gov/dataset/national-criteria-and-hazardous-air-pollutant-emissions-totals-by-industry-2017-v1-1); [EPA 2012–2020 GHG totals by industry](https://catalog.data.gov/dataset/2012-2020-greenhouse-gas-national-and-state-level-emission-totals-by-industry); [EPA TRI/DMR water releases by industry](https://catalog.data.gov/dataset/national-point-source-releases-to-water-totals-by-industry-2017); [EPA TRI ground releases by industry](https://catalog.data.gov/dataset/national-point-source-releases-to-ground-totals-by-industry-2017-v1-1); [BEA regional GDP-by-industry data](https://apps.bea.gov/regional/downloadzip.htm).

Capital expenditure divided by current-dollar value added is a scale-normalized comparison, not a marginal investment requirement. The figures below use Census ACES 2022 capex for employer firms, USDA NASS farm capital purchases for farm operations, and BEA 2022 value added. See [sector_investment_intensity.csv](sector_investment_intensity.csv) for the components and coverage notes.

| Model sector | 2022 capex | 2022 value added | Capex / value added |
|---|---:|---:|---:|
| Agriculture | $56.9B | $293.5B | **19.4%** |
| Manufacturing | $314.3B | $2,668.2B | **11.8%** |
| Energy (mining + utilities) | $300.9B | $907.0B | **33.2%** |
| Technology/information | $253.9B | $1,382.6B | **18.4%** |
| Services/residual | $1,024.6B | $17,877.1B | **5.7%** |

Energy is highest and services lowest in this proxy comparison. Agriculture combines farm purchases from USDA with employer-firm forestry/fishing/agricultural-services investment from Census; farm purchases exclude land. Census ACES covers companies with employees, while BEA value added covers a broader production boundary. The services figure sums Census industries mapped to the model's residual. These scope differences limit precision but are adequate for a first-order relative investment-intensity prior. They should not be treated as the cost of a technology, policy action, or resilience measure.

Sources: [Census 2022 ACES sector summary](https://www.census.gov/library/publications/2023/econ/2022-aces-summary.html); [USDA NASS 2022 farm expenditures](https://www.nass.usda.gov/Publications/Highlights/2023/2022_FarmExpenditures_FINAL_version%202.pdf); [BEA regional GDP-by-industry data](https://apps.bea.gov/regional/downloadzip.htm).

These investment intensities are capex divided by same-year nominal value added, not marginal action costs. BEA's 2024 national real value-added changes were agriculture −3.2%, utilities +2.4%, manufacturing +3.8%, information +7.4%, and private services +2.9%; these are realized national growth rates, not forecasts or regional estimates. Source: [BEA 2026 annual-account update](https://apps.bea.gov/scb/issues/2026/09-september/0926-nea-annual-update.htm).

## 4. Catastrophe probabilities, impacts, and recovery

### Conditional regional mix for six weather hazards

I processed NOAA Storm Events detail records for 2000–2024 (25 years), mapping states to Census regions. A hazard-region episode was included if the summed detail records for an episode-region had at least one direct/indirect death, at least 100 direct/indirect injuries, or at least $100 million in reported property plus crop damage. Damage is nominal and not inflation-adjusted. Hazard categories were drought, flood, hurricane/tropical storm, tornado, wildfire, and winter storm.

| Hazard | Northeast | Midwest | South | West | National qualifying episode IDs |
|---|---:|---:|---:|---:|---:|
| Drought | 0.000 | 0.309 | 0.676 | 0.015 | 68 |
| Flood | 0.088 | 0.258 | 0.453 | 0.200 | 1,233 |
| Hurricane | 0.062 | 0.000 | 0.938 | 0.000 | 146 |
| Tornado | 0.021 | 0.301 | 0.667 | 0.011 | 468 |
| Wildfire | 0.006 | 0.080 | 0.270 | 0.644 | 163 |
| Winter storm | 0.112 | 0.415 | 0.253 | 0.220 | 1,420 |

Cells are (P(region\mid hazard, qualifying NOAA record)); they sum to one across the four regions for each included hazard. The separate hazard weights in [catastrophe_type_probabilities.csv](catastrophe_type_probabilities.csv) normalize unique episode IDs across these six categories only. They sum to one **by construction**, not because they estimate all natural disasters. An episode ID can have more than one NOAA hazard tag. The hazard-region joint table is their product and is similarly a conditional allocation, not an annual event rate. NOAA hazard categories not covered here (volcano, tsunami, earthquake) are unavailable, not zero.

The regional count table reports annual counts of selected hazard-region episode records; it is not an annual probability per region. NOAA archives reflect changing reporting, event definitions and damage thresholds. A 100M nominal threshold excludes older lower-dollar disasters disproportionately, while one large multi-state episode can contribute to several regions. This dataset cannot validate Study 3's 1% per-episode chance. Treat 1% as an explicit scenario choice and these distributions as conditional weights only. See [regional_catastrophe_frequencies.csv](regional_catastrophe_frequencies.csv), [regional_catastrophe_probabilities.csv](regional_catastrophe_probabilities.csv), [catastrophe_historical_events.csv](catastrophe_historical_events.csv) and [process_storm_events.py](process_storm_events.py).

Representative nominal reported records include 2017 Texas flooding ($38.25B); 2018 California wildfire ($17B, 86 deaths); 2005 Louisiana hurricane-related episode ($16.929B, 816 deaths); 2011 Alabama tornadoes ($3.184B, 147 deaths); and 2012 Iowa drought ($2.385B). These figures are NOAA reported event totals, not normalized losses or pollutant impacts. A storm episode can include multiple subevent records; estimates should not be read as unique causal loss estimates. Full top-five-by-hazard examples are in [catastrophe_representative_events.csv](catastrophe_representative_events.csv).

### Geophysical hazards and conditional probability evidence

These probabilities are conditional on a defined hazard threshold or recurrence class. They should not be interpreted as the probability of a “catastrophe” without matching exposure and vulnerability.

| Hazard and geography | Empirical probability/rate | Interpretation |
|---|---|---|
| Earthquake shaking, U.S. locations | The 2023 USGS model maps 50%, 10%, and 2% probabilities of exceeding specified ground-shaking intensities in 50 years. In the national summary, about 188 million people live in places with at least MMI V shaking at the 10%-in-50-year level, and about 290 million at the 2%-in-50-year level. | A location-specific shaking exceedance probability, not an event count or a uniform region-wide probability. The model must use asset/location weights and an intensity threshold. |
| Tsunami, FEMA modeled study locations | Return periods vary by site and modeled tsunami scenario. A 100-year recurrence corresponds to a 39.3% chance of at least one exceedance in 50 years under a stationary Poisson assumption; 800 years corresponds to 6.1%, and 1,000 years to 4.9%. | These are conversions from selected scenario return periods, not one probability for all coastal states. FEMA’s 2025 study excludes many non-earthquake tsunami sources and much of the U.S. coast. |
| Volcanic eruptions, Alaska | USGS reports about 1–2 eruptions per year since 1900. | Count rate across Alaska’s volcanoes; most events are not catastrophic and many are remote. It is not a 1–2/year probability of regional economic collapse. |
| Volcanic eruptions, Cascades | USGS reports roughly 1–2 eruptions per century over the past 4,000 years. A stationary Poisson conversion implies about 39%–63% chance of at least one eruption somewhere in the Cascade range within 50 years. | Applies to any recorded eruption in the range, not a damaging eruption at a specific volcano. Eruptions cluster by volcano and differ greatly in size. |

The USGS seismic model supports conditional probabilities at chosen shaking thresholds; the tsunami estimates are location/scenario based; and the volcano figures are recurrence rates for broad volcanic regions. Combining them into a normalized “earthquake vs tsunami vs eruption” probability would be misleading: earthquakes can trigger tsunamis, while volcanic event counts and seismic shaking exceedance describe different events and thresholds.

Sources: [USGS 2023 National Seismic Hazard Model](https://www.usgs.gov/programs/earthquake-hazards/science/national-seismic-hazard-maps); [2023 USGS model overview and population exposure table](https://journals.sagepub.com/doi/full/10.1177/87552930231215428); [FEMA 2025 tsunami study overview](https://www.fema.gov/sites/default/files/documents/fema_hazus_tsunami-study-overview.pdf); [USGS Alaska volcano eruption frequency](https://www.usgs.gov/faqs/how-often-do-alaskan-volcanoes-erupt); [USGS Cascade eruption recurrence](https://pubs.usgs.gov/gip/63/).

Do not combine the conditional NOAA weather-hazard mix with the geophysical count tables as if they shared a denominator. The 1% per-episode occurrence trigger is a separate synthetic design choice. Use asset- and threshold-specific hazard probabilities when those are available.

### Historical damaging geophysical events

I queried NOAA/NCEI's Hazardous Event Lookup for a shared **1900–2025** observation window, retained U.S. records, and mapped state/area codes to the four Census regions where possible. Counts are catalog record counts under each database's published significance rules, not complete physical event rates:

| Hazard | U.S. or regional catalog count | Approximate archived records/year | Selection rule and limit |
|---|---:|---:|---|
| Significant earthquakes | United States: **206**; Northeast 6, Midwest 1, South 13, West 185; one record had no state assignment | 1.63 nationally | NOAA includes events with deaths, moderate damage (~$1M+), M7.5+, MMI X+, or a generated tsunami. Magnitude/intensity criteria mean not every record is a damaging event. |
| Significant volcanic eruptions | U.S.-linked records: **25**; 24 in the four-region West, one Mariana Islands record outside the Census regions | 0.20 nationally | NOAA includes fatalities, moderate damage (~$1M+), VEI 6+, a tsunami, or association with a major earthquake. Multiple records/phases can belong to one longer eruptive episode. |
| Tsunamis with a documented U.S. impact code | **55 distinct source events** with a published, non-doubtful U.S. runup carrying any nonzero deaths/damage code; Northeast 4, Midwest 4, South 3, West 45 | 0.44 nationally | This is a permissive ordinal impact-code rule, not a uniform dollar damage threshold. Regional counts overlap when one source event affects multiple regions. |

These are the most comparable historical counts available without imposing a single severity definition that would erase important differences between shaking, inundation, and eruption. Use them as **catalog-derived historical record counts** for retrospective comparisons, not as prospective probabilities. Earthquake database criteria include magnitude thresholds, tsunami records depend on observation coverage, and volcanic entries can split multi-phase episodes. The CSV records the query window and selection rules: [historical_geophysical_counts_1900_2025.csv](historical_geophysical_counts_1900_2025.csv).

Sources: [NOAA/NCEI Significant Earthquake Database and criteria](https://www.ncei.noaa.gov/products/natural-hazards/tsunamis-earthquakes-volcanoes/earthquakes); [NOAA/NCEI Significant Volcanic Eruption Database and criteria](https://www.ncei.noaa.gov/products/natural-hazards/tsunamis-earthquakes-volcanoes/volcanoes); [NOAA/NCEI Global Historical Tsunami Database](https://www.ncei.noaa.gov/products/natural-hazards/tsunamis-earthquakes-volcanoes/tsunamis/global-historical-data); [HazEL API access example/documentation](https://www.seebra.io/explore/ncei-hazards).

### Regional loss anchors and measured environmental effects

For model-scale losses, the most comparable national estimates are FEMA average annualized losses (AAL), which measure expected annual building/population losses under the study's hazard and exposure model. They are not event multipliers and omit broader supply-chain and ecological costs.

| Hazard | Regional/national quantitative anchor | Environmental or recovery evidence |
|---|---|---|
| Earthquake | FEMA P-366 estimated about **$14.7B/year** in U.S. annualized building losses in its 2023 baseline. Its seismic-region estimate ranged from **$90M/year** for the Great Plains region to **$9.61B/year** for California; Pacific Northwest was **$1.94B/year**. FEMA regions do not equal Census regions. | The 1964 Alaska M9.2 earthquake produced widespread landslides/liquefaction, sediment-laden groundwater and temporary turbidity increases; USGS reports hydrologic recovery took weeks in some locations. The 1964 quake/tsunami together caused an estimated $3.1B in property losses in 2024 dollars. |
| Tsunami | FEMA 2025 modeled total AAL was about **$1.00B/year** for included states and territories. Census West states plus Alaska sum to about **$651.7M/year** (Washington $210.16M, California $174.39M, Oregon $130.28M, Hawaii $91.77M, Alaska $45.07M). Puerto Rico contributed $226.85M; it is outside the four Census regions. | The 1964 Alaska event caused inundation and landslide-generated waves from Alaska to California; 119 people died in underwater-landslide-triggered tsunamis, according to USGS. It illustrates local sediment movement and coastal infrastructure disruption, but does not supply a transferable pollution-release coefficient. |
| Volcano | A historical severe-event anchor: the 1980 Mount St. Helens eruption caused **more than $1B** in property/economic losses (historical dollars; not inflation-adjusted here). | More than **500 million tons of ash** fell across parts of Washington, Idaho, and Montana. The debris avalanche deposited 3.3 billion cubic yards in the Toutle watershed; from 1980–2018 about 405 million tons of sediment reached the lower Cowlitz, and post-1987 transport remained roughly 10× pre-eruption levels. This establishes a multi-decade watershed disturbance in this event, not a generic recovery duration. |

For Study 3, use the FEMA AALs as regionalized expected-loss anchors; use event studies to set scenario ranges for severe physical disruption. Do not infer a universal percent GDP loss, pollutant emission jump, or recovery multiplier from these sources. Earthquake and tsunami impacts can overlap, especially for subduction events. The 1964 Alaska case is therefore not two independent loss observations.

Sources: [FEMA P-366 earthquake losses](https://www.fema.gov/sites/default/files/documents/fema_p-366-hazus-estimated-annualized-earthquake-losses-united-states.pdf); [FEMA 2025 tsunami study](https://www.fema.gov/sites/default/files/documents/fema_hazus_tsunami-study-overview.pdf); [USGS 1964 Alaska earthquake and tsunami](https://www.usgs.gov/centers/alaska-science-center/science/1964-great-alaska-earthquake-and-tsunami); [USGS Mount St. Helens ash impacts](https://pubs.usgs.gov/fs/fs027-00/); [USGS Mount St. Helens sediment legacy](https://www.usgs.gov/publications/a-40-year-story-of-river-sediment-mount-st-helens).

| Event / pathway | Measured quantitative change | Duration or recovery signal | Model use / limitation |
|---|---|---|---|
| Wildfire → stream export, Santa Ynez chaparral watersheds | Burned vs unburned annual post-fire export: ammonium 32×; nitrate 5.5×; dissolved organic N 2.8×; phosphate 2.2×. Ammonium pulse was concentrated in the first three storms. | Observed in first post-fire wet season; elevated storm runoff and export attenuated over the season as repeated storms progressed. | A defensible acute-to-seasonal load-export scenario, not a national average. |
| Wildfire → annual nutrient transport, coastal California catchments | In one catchment, the first post-fire streamflow event carried 96% of annual total dissolved nitrogen export and 92% of annual phosphate export. | First major streamflow event in year one after fire; later-year event concentrations also peaked, showing multi-year variability. | Supports a pulse-and-flush structure; do not equate load export with ambient concentration or ecosystem damage. |
| Wildfire → stream water quality, western U.S. basin synthesis | Mean post-fire characteristics increased up to 462% for carbon, 224% for N/P, 254% for sediment, and 4,420% for turbidity in the compiled dataset; significant N/sediment signals persisted up to 8 years in some records. | Constituents differ; carbon/P mostly show 1–5 year elevation; nitrogen/sediment can persist longer. | High-end observed synthesis, strongly dependent on burn severity, rainfall, basin and sampling. |
| Volcanic degassing → atmospheric SO2 | Kīlauea sustained-eruption periods emitted roughly 500–10,000 metric tons SO2/day; 2018 lower East Rift Zone peak rates were much higher (USGS reports nearly 200,000 t/day). | Plume exposure follows episodic eruption/degassing and wind; no uniform regional removal time. | Useful emissions-flow scale for volcanic source, not a U.S. annual probability or stable concentration multiplier. |
| Flood/storm → sewage microbial transport | Urban stream concentrations and loads of human-associated indicators were an order of magnitude higher during combined-sewer-overflow events than heavy-rain events without CSO influence. | Event-scale pulse; persistence/recovery depends on receiving-water flow and sewer operations. | A measured contaminant-transport ratio; microbial indicators are not the modeled chemical pollutants. |

The numerical studies quantify emission release or pollutant transport, but they do not give a transferable natural-removal half-life for PM2.5, nitrate, lead, or CO2 after a catastrophe. For surface-water loads, removal requires explicit flow, settling, uptake/denitrification, and downstream export terms; soil lead is a persistent stock and CO2 is globally mixed. Keep those removal/recovery coefficients uncalibrated until the model specifies a compartment and physical process. An event can therefore cause a brief concentration peak but a multi-year watershed recovery, or export mass downstream without reducing total pollutant burden in the broader system.

No defensible national “damage multiplier per catastrophe” applies across the four regions. The closest numerical evidence differs by hazard, outcome and asset. It supports scenario ranges and recovery clocks, not interchangeable EDI coefficients.

| Hazard / study | Quantified effect and duration | How to use it |
|---|---|---|
| Flooding, infrastructure network simulation | A 5-year flood scenario had mean system recovery 77 days (95% interval 37–253) and 300-day service resilience 0.94. A 50-year event: 165 days (103–444), resilience 0.82. A 500-year event: 225 days (155–537), resilience 0.69. | Strong calibration example for a service-function/recovery state, but one modelled infrastructure network and not GDP loss. |
| Wildfire, >100 U.S. fire victims / Census administrative microdata | Households whose homes were destroyed had lower income for three years; cumulative income loss equaled 26% of pre-fire annual income. Four years after fire, half of destroyed addresses were still unoccupied. | Direct damage channel with a three-year income window; do not apply to residents without property damage. |
| Wildfire, county employment study | Negative employment-growth effect lasted up to one year after a fire; no significant effects after that window in the study. | Community-level short horizon, distinct from losses borne by the owners/occupants of destroyed homes. |
| Hurricane, U.S. county study (2005–2022) | Prior exposure had persistent adverse effects for up to two years; magnitude varies with forecast, landfall and prior asset destruction. | Justifies a 0–2 year recovery memory in a sensitivity run, but the abstract does not supply one portable percentage. |
| Severe natural disasters, international cross-country panel | For the highest-damage decile, GDP is about 2% lower in years 5–7 and does not fully recover during the 10-year study window. | Long-run tail scenario only; not a U.S. regional hazard multiplier. |

**Drought, winter storm, volcanic eruption and hurricane event percentages:** there is no common recovery coefficient from the NOAA event archive, because NOAA event records describe hazard/damage/death episodes, not regional EDI paths. Drought studies often estimate crop yields or water stress; winter storm effects depend on outage/network duration; eruption impacts depend on ash plume and evacuation footprint. Assigning multipliers without those conditions would invent precision. A practical model can instead store event damage as fraction of exposed sector assets, set recovery duration by asset/hazard, and sample ranges from local case studies.

### Preparedness and recovery

NIBS “Mitigation Saves 2019” estimates benefit-cost ratios including 11:1 overall for adoption of current building codes, 6:1 for riverine flood, 10:1 wind, and 12:1 earthquake; existing-building retrofit is 4:1 overall (hazard-specific estimates range from 2:1 WUI fire to 13:1 earthquake). A federal grant portfolio reports $27B invested and $160B avoided loss (~6:1). These are portfolio or asset-lifetime BCRs, **not** a 600% reduction in one event's damage and not a DPI multiplier.

A USFS fire-shed scenario combining landscape and home ignition-zone treatment modeled 47.5% lower exposure and 69.1% lower loss in a treated scenario covering 5.7% of the study area. It is a place- and intervention-specific scenario. There is no defensible universal annual DPI deterioration rate or currency cost per DPI point. For any specified asset, calculate expected avoided loss as event probability × conditional loss reduction × exposed value over the defined lifetime, then subtract intervention and maintenance cost. Do not use a BCR as a per-step percentage.

FEMA P-2426's evacuation scenarios provide one additional preparedness mechanism: in American Samoa, modeled fatalities fall from about 174 with a 10-minute departure delay to about 16 with 5 minutes; Guam falls from about 1,400 to 380; and the Northern Mariana Islands from about 3,807 to 3. These are evacuation-model outputs, not observed casualty reductions, and depend on local arrival time and exposed population.

### Emissions after economic disruption

The U.S. COVID perturbation study provides a notably uneven one-year emissions profile (April 2020–March 2021, versus business-as-usual): CO −11% ±2%; NOx −14% ±2%; VOC −13% ±5%; SO₂ −12% ±10%; NH₃ small reduction; primary PM2.5 <2%. Rhodium's 2020 estimate for total U.S. GHGs is −10.3%; IEA estimates U.S. CO₂ declined by >10%, nearly 500 Mt. These pollutant-specific flow reductions vary by sector and are not the same as changes in ambient concentration.

Study 3's explicit pollutants are PM2.5, CO₂, nitrate and lead. The COVID paper provides primary PM2.5 emissions but not ambient concentration, and does not quantify CO₂ using the same method as Rhodium/IEA. It does not provide a comparable nitrate or diffuse lead emissions reduction. Nitrate stock and contaminated soil lead persist after source activity falls; they should decay through transport/remediation terms, not be set to zero by an economic shock.

### Agricultural nitrate intensity

The best available crop-normalized U.S. estimate is **yield-scaled nitrate-N leaching**, rather than surface runoff alone. A 2025 Midwest study reports historical-management state values spanning about **0.6–9 kg nitrate-N per metric tonne of crop output**; the most affected states (including Kentucky, Michigan, Indiana, and Illinois) exceed 5 kg/t, while lower-loss states such as Kansas and the Dakotas are generally below 1.5 kg/t. This is a modeled, crop-weighted Midwest baseline, not a measured national average. It is suitable as a sensitivity range for the model's agricultural nitrate loading.

Field measurements in an Illinois corn–soybean watershed show why the distinction matters: long-term subsurface nitrate-N losses were **13–30 kg N/ha/year**, while surface-runoff losses were much smaller. The study reported surface runoff nitrate-N at about **40 times lower than leaching** and total measured surface loss at only **0.18–1.74 kg N/ha/year** across stations. A national “runoff per unit output” coefficient therefore cannot be inferred by treating tile-drain leaching as surface runoff. For present calibration, use yield-scaled leaching as the broader water-delivery proxy and keep a separate, lower surface-runoff sensitivity case.

Sources: [Wang et al. (2025), Midwest yield-scaled nitrate leaching](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2025EF006410); [Dattamudi et al. (2020), Illinois corn–soybean nitrogen budget](https://www.mdpi.com/2073-4395/10/11/1622).

### Lead releases and diffuse contamination

EPA 2017 TRI ground-release data can be grouped by the Study 3 NAICS crosswalk. Elemental lead reported to ground was approximately **27.1 t for manufacturing, 9.18 t for energy, and 66.9 t for the private services/residual group**. The same TRI extract reports lead compounds separately: approximately **66.0 t, 310,395 t, and 15.1 t**, respectively. Compound mass is not elemental-Pb equivalent, so these columns must not be added or interpreted as the same pollutant mass. The exceptionally large energy-sector compound figure is a reported TRI release total and requires facility-level validation before it is used as an environmental stock input. Blank sectors mean no qualifying release appeared in this extract, not zero lead in the environment. Detailed values and caveats: [lead_sector_release_2017.csv](lead_sector_release_2017.csv).

For diffuse atmospheric lead, EPA's 2020 NEI estimates **621 short tons/year** nationally: about **69% aircraft, 18% industrial processes, 9% stationary fuel combustion, 3% fires, and roughly 2% other sources** (shares are rounded). Aircraft emissions are mainly associated with leaded aviation gasoline and map largely to transport activity; stationary/industrial categories do not align one-to-one with the five model sectors. EPA notes that resuspension of legacy lead in soil and road dust is locally important but has not been quantified in a consistent national emissions inventory. This means current production-based sector coefficients can represent reported releases and air emissions, but not legacy soil contamination or diffuse resuspension. Keep the existing soil lead stock and its transport/removal separate from annual sector lead flows.

Sources: [EPA 2020 lead air-quality overview and source shares](https://www.epa.gov/system/files/documents/2024-08/pb_2023.pdf); [EPA Integrated Science Assessment for Lead, source section](https://www.epa.gov/system/files/documents/2026-06/integrated-science-assessment-for-lead_january-2024_complete.pdf); [EPA TRI 2017 ground releases by industry](https://catalog.data.gov/dataset/national-point-source-releases-to-ground-totals-by-industry-2017-v1-1).

## 5. Recommended parameter treatment

| Parameter family | Recommended treatment now | Reason |
|---|---|---|
| Physical concentration thresholds | Use unit-consistent empirical guidelines/action levels as reference markers; retain severity labels as scenario bins. | Regulatory values and population distributions are not collapse thresholds. |
| Pollution-to-EDI coefficients | Leave uncalibrated; run low/reference/high sensitivities only when the chosen outcome and pathway match a cited study. | Current estimates span different geographies, exposure measures and outcomes. |
| Sector pollutant multipliers | Do not assign regional multipliers from national aggregate sources. | No harmonized sector-region denominators or aligned pollutant units yet. |
| Disaster frequency | Keep 1% per-episode occurrence as a clearly marked scenario assumption; use NOAA data only for conditional mix exploration. | NOAA thresholded records are not a complete event catalog or exposure-adjusted rate. |
| Preparedness effect | Link to asset-specific intervention outcomes and lifecycle BCR; keep DPI-to-damage mapping separate. | BCR and loss reduction answer different questions. |
| Post-collapse emissions | Separate ongoing emissions flow from persistent pollutant stocks; use COVID only as an activity-shock reference. | Short-term emissions reductions are pollutant-specific and do not imply stock remediation. |

### Proposed model forms

All equations below are dimensional templates. Equations identified as current are read from the repository; proposed forms require implementation review.

### 5.1 Existing pollutant equations

**PM2.5 current source–receptor step** (source: `pollutant_models.py`):

\[C_{r,t}=\max\{0,\ C_{r,0}+\alpha[\Delta E_{r,t}/1000+\rho\sum_{j\ne r}\Delta E_{j,t}/(1000(R-1))]\}\]

Here (C) is µg/m³, (Delta E) is tons in the annual step, (alpha) is µg/m³ per 1,000 tons, and (
ho) is cross-region share. Current formulation is a linear stylization; not a transport model.

**CO2 impulse response current form**:

\[f(a)=0.2173+0.2240e^{-a/394.4}+0.2824e^{-a/36.54}+0.2763e^{-a/4.304}\]

\[C_t=C_0+g t+\kappa\sum_k E_k f(a_{k,t})\]

(a) is years since emission deviation, (E_k) is GtCO2, (kappa) is ppm/GtCO2 conversion, (g) is background ppm/year. The permanent term is a finite-horizon carbon-cycle approximation; verify exact source/version and ensure baseline emissions are not counted both in (g) and cohorts.

**Nitrate current annual step** models (dS/dt=I-lambda S) with constant annual input (I) and (lambda=Q/V+k_d), giving (S_{t+1}=S_te^{-\lambda}+I(1-e^{-\lambda})/\lambda). (S) kg N, (I) kg N/year, (Q/V) and (k_d) yr⁻¹. Concentration (C_{mgN/L}=1000S_{kg}/V_{m^3}). Limitation: regional water body is well-mixed, with no seasonal or nonlinear nutrient uptake.

**Lead current step**: (S^+=S+I); mobile export (X=f_m S^+ e); (S_{t+1}=S^+-X); (M_{t+1}=f_mS_{t+1}). (S,I,X) are kg Pb, (f_m) mobile fraction, (e) annual export fraction. Soil concentration proxy is (10^6M_{kg}/M_{soil,kg}) mg/kg. This is not a bioavailability or dose model.

**Current synthetic damage**: for pollutant (i), (d_i=1-e^{-z_i}), with (z_i=k_i x_i) (PM2.5/CO2 excess), (k_i(max(0,C/C_{ref}-1))^2) (nitrate), or (k_imax(0,C/C_{ref}-1)) (lead). Combined (D=1-\prod_i(1-d_i)); current net income (Y_{net}=Y(1-D)). Parameters are synthetic; retaining this while adding a growth penalty needs explicit non-overlapping channels.

### 5.2 Proposed GPI aggregation

Define dimensionless response scores (s_i\in[0,1]), not raw units. For thresholded/saturating exposure, one candidate is (s_i=1-e^{-\theta_i\max(0,x_i-b_i)}), where (b_i) is a reference value and (	heta_i) has reciprocal units. Combine local pollutants (R_r=1-\prod_{i\in local}(1-w_i s_{ir})), with weights normalized to [0,1]. Combine (G=1-(1-s_{CO2})\prod_r(1-v_rR_r)). This multiplicative complement is bounded and allows CO2 alone to trigger a global threshold if its own score is sufficiently high. It is proposed, not empirically prescribed. Weights and trigger remain synthetic. Sensitivity alternatives: weighted mean, weighted geometric mean, max, and noisy-OR; report each component to expose compensation/masking.

### 5.3 Proposed damage-on-growth equation

\[EDI_{r,t+1}=\operatorname{clip}_{[0,100]}(EDI_{r,t}+q_{r,t}\Delta EDI^{pot}_{r,t}-L_{r,t})\]

\[q_{r,t}=\exp[-\sum_i\theta_i h_i(x_{ir,t},\bar{x}_{ir,t})],\quad 0<q_{min}\le q\le1\]

(h_i) is a dimensionless exposure response (possibly lagged), (	heta_i) is an uncalibrated weight, and (L) is an explicitly separate severe-shock/regression term in EDI points/year. This reduces potential growth rather than current income. Remove or separately justify current income reduction. Calibrate (	heta_i) against targeted empirical outcomes if the EDI scale is defined; otherwise test a wide synthetic scenario envelope and call results illustrative.

### 5.4 Proposed catastrophe and preparedness equations

Episode event: (Z\sim Bernoulli(0.01)). Conditional on (Z=1), sample type (h\sim P(h)) and region (r\sim P(r|h)) (or multi-region footprint). Severity (u\) can be sampled from hazard-specific empirical quantiles. Direct shock (L_{r,t}=L_h(u,r)(1-\eta_h p(DPI))); recovery stock may follow (K_{t+1}=K_t+rebuild(DPI)-damage). Candidate (p(DPI)=DPI/(DPI+k)), with (0\le\eta_h<1), leaves residual hazard and saturates. Annual-step direct effect and multi-year recovery should be separate state variables; neither parameters nor this form are empirically determined for this abstract economy.

## 6. Verification and numerical audit

The following arithmetic checks were run against the supplied tables and the reported formulas:

- Recomputed every sector intensity as annual emissions in kg divided by BEA value added in millions of current 2017 USD. Maximum discrepancy from stored values was below 0.000000005 kg per $million, attributable to output rounding.
- Recomputed each sector capex ratio from the displayed 2022 capex and value-added inputs. Differences were below 0.0004 percentage points because the CSV rounds the displayed value-added denominator to two decimals while ratios were calculated from unrounded source values.
- Verified that the six-hazard conditional shares sum to 1.000000 and that regional conditional and joint distributions sum to 1 within 0.000001 rounding tolerance.
- Recomputed the CO₂ forcing example as 5.35 × ln(422.8/278) = **2.243 W/m²**.
- Recomputed Poisson conversions for a 50-year horizon: return periods 100, 800, and 1,000 years imply 39.3%, 6.1%, and 4.9% chances of at least one exceedance, respectively, under the stationary-Poisson assumption.
- Recomputed descriptive geophysical catalog rates over 126 years: 206/126 = 1.635; 25/126 = 0.198; 55/126 = 0.437 catalog records per year. These descriptive rates are not probabilities and must not be substituted for the 1% per-episode simulator trigger.
- Kept Nitrate-N in nitrogen mass units (kg N, mg N/L), lead release masses in kg of reported elemental lead or reported compound, CO₂ atmospheric concentration in ppm, and financial ratios in stated nominal dollars. Compound lead masses were not converted into elemental-Pb equivalents.

Citation audit: numerical claims in this report retain nearby source links, prioritizing primary government sources and the underlying empirical studies. The bulk automated URL status pass could not resolve external hosts from the local environment, so source access status was checked through the available web search/open results for the principal current datasets and studies. Source files and query criteria are listed in the package manifest.

These are recommendations only; no experiment was run.

### Mathematical audits

- Check pollutant units at every interface and distinguish annual flux from stock and concentration.
- Verify nitrate and lead mass balance under zero input, zero removal, and nonzero transport; specify where exported mass goes.
- Verify CO2 response components, ppm/GtCO2 conversion, and baseline/reference-emission accounting against the source equation. Check that the same global CO2 value is counted once in GPI.
- Assert nonnegative concentrations/stocks, bounded EDI/DPI/GPI, bounded damage scores, and finite currency.
- Test catastrophe probability with analytically expected episode incidence; conditional type/location probabilities sum to one.
- Check transfer currency conservation: donor debit = transfer amount; recipient credit = 0.9 × amount; 10% loss is explicit.
- Run timestep sensitivity (annual as target, smaller substeps only as audit) for growth, decay, and recovery equations.

### Sensitivity and baseline design

Use at least three broad, labeled scenario families rather than treating current coefficients as evidence: **easy sustainability** (lower sector emissions intensity, stronger/longer-lived mitigation, modest damage response, effective preparedness, moderate disaster severities); **intermediate trade-off** (emission growth comparable to mitigation capacity, moderate nonlinear damage, mixed region hazards); **difficult sustainability** (high activity-emission elasticity, weak/short-lived mitigation, persistent stocks, stronger growth damage, low preparedness). Numerical ranges for uncalibrated coefficients should be swept logarithmically or as full design grids, not filled with unsupported point estimates. Include extremes where each mechanism is isolated.

- Baselines: no development/no mitigation; development-only; mitigation-only; sector-specific development; aid disabled/enabled; preparedness disabled/enabled.
- Climate/pollution: fixed emissions, zero emissions, declining emissions, high emissions, emission shock followed by recession; compare recovery time and cumulative exposure.
- Collapse logic: just below/above threshold; one-year critical exposure; long continuous exposure; repeated entries with intervening recovery; CO2-alone trigger; local-pollutant-only trigger; combined local-plus-global trigger; collapsed region continuing emissions.
- GPI: equal weights vs policy weights; additive vs multiplicative vs max; check whether one pollutant masks another and whether collapse count itself double counts severity.
- Economy: EDI near initial and near cap; each sector as sole investment; marginal reward/currency and pollution; recession lowers production and emissions without instant environmental recovery.
- Disasters: rare/no event vs one event, each hazard in each region, low/reference/high severity, DPI at 0/midpoint/100, direct vs recovery effects; ensure no catastrophe prevents occurrence and no DPI rescues collapsed region.
- Learning: independent agents under local, shared, and mixed rewards; evaluate cooperation rates, aid flows, collapse frequency, EDI trajectory, and inequality across seeds. These are future evaluation plans, not results.

Report robustness in terms of distributions across random seeds and uncertainty scenarios, not only one successful trajectory. Do not call the model a forecast or use it to infer actual regional collapse probabilities.

## 7. Assumptions and limitations

- The **1% per-episode** catastrophe trigger is an explicit synthetic design assumption. No annual probability is implied. It must remain separate from conditional hazard type and regional allocation.
- Pollutant exposure bands are operational bins. Health guidelines, regulatory standards, geochemical distributions, and drinking-water limits are not universal ecosystem collapse thresholds.
- EPA/BEA NAICS grouping choices are model-specific: energy combines mining and utilities; technology is information; the service residual is a private-sector complement. Crosswalks do not make all flows direct or complete.
- PM2.5 inventory allocation, EPA GHG attribution, TRI water releases, and TRI land releases have different scopes. Nitrate point-source releases do not include diffuse agricultural runoff; lead TRI data omit diffuse legacy sources and are threshold/reporting limited.
- Lead-compound mass is not elemental-lead equivalent. The very large 2017 energy-sector TRI lead-compound entry is preserved as reported but flagged for facility-level validation before calibration.
- Agricultural nitrate intensity is represented by Midwest yield-scaled leaching, not a national measured surface-runoff coefficient. Surface runoff and tile-drain leaching remain separate pathways.
- Geophysical catalogs use different significance criteria, observation systems, geographic coverage, and episode definitions. Counts and descriptive rates are retrospective catalog summaries, not comparable prospective probabilities.
- FEMA annualized losses, event case studies, and asset repair durations are not GDP multipliers. No universal pollutant-specific catastrophe shock or economic recovery duration is supported.
- Capex/value-added ratios are nominal scale proxies with non-identical coverage (farm operator survey vs employer firms and BEA production accounts). They are not costs per action or resilience point.
- External pollution–productivity findings differ in pollutant metric, duration, population, geography, and outcome. Do not average them into a single Study 3 elasticity without a defined causal pathway.
- Remaining calibration needs include region-weighted exposure and emissions, diffuse nitrate and lead accounting, pollutant transport/removal, sector-specific growth and investment by region, and asset-specific catastrophe loss/recovery functions.

## 8. Supporting files

The searchable [master parameter reference table](master_parameter_reference.csv) contains empirical values, derived quantities, scenario assumptions, units, periods, source links, model status, and supporting datasets. The complete [research package ZIP](study3_research_package.zip) includes the supporting datasets, processing scripts, raw input extracts, and a [package README](study3_research_package/README.md) with an inventory and reproducibility notes.

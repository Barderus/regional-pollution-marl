# Study 3 Source and Parameter Specification

## Current implementation status

The initial scaffold audit below records what the code did when this specification was first written. Since then, the pollutant-only annual model has been implemented in `pollutant_models.py` and `environment.py`, with editable low/reference/high configurations in `scenario_parameters.py`. The current equations are:

- **PM2.5 exposure:** region baseline plus a source-receptor approximation applied to annual emissions changes. Exposure is not carried forward as a stock. The transfer coefficient and cross-region contribution are scenario assumptions.
- **CO2 concentration:** observed initial concentration plus a scenario background-growth path, plus each regional emissions deviation from its reference path convolved with the existing multi-timescale Joos response. The reference emissions themselves are not added to the observed global trend a second time.
- **Nitrate-N in water:** a well-mixed receiving-water mass balance with annual input, discharge flushing, and first-order denitrification, integrated analytically over one year. The Keokuk pilot supplies a concentration and flow anchor; its assumed residence time, derived water volume, and denitrification rate are not calibrated.
- **Lead in soil:** total soil mass receives annual inputs; a partitioning assumption defines the mobile share, and a fraction of that mobile pool is exported annually. Total lead persists except for exported mass. Soil parcel size, partitioning, inputs, and export are scenario assumptions.

Notebook 05 runs the integrated model for 40 years, compares reference and higher-emissions cases, and varies pollutant parameters across low/reference/high scenarios. Its checks are mathematical verification, not empirical validation. Results and present limitations are summarized in the [Study 3 README](README.md). No economic behavior, mitigation investments, rewards, or RL training are included.

## Purpose and evidence rules

This document is the source review for Study 3's first design stage: pollutant dynamics. It separates evidence about real environmental processes from the simplified equations that may be used in the synthetic simulator.

Study 2 remains unchanged. The values in Study 2 use arbitrary units and must not be copied as physical values. Study 3 will not describe a parameter as empirical unless its source, unit, pollutant form, medium, time scale, and conversion into the model are recorded.

### Evidence labels

- **Source-backed process:** a qualitative mechanism or measured quantity documented by a cited source.
- **Modeling choice:** a simplification used to represent that process in a small regional model.
- **Scenario parameter:** a value selected for sensitivity analysis because the sources do not identify a transferable value for this model.
- **Calibrated parameter:** a value converted from evidence with a documented unit and matching interpretation. None have been selected yet.

## Modeling scope to resolve

The initial scope is the four U.S. Census regions (Northeast, Midwest, South, West) and an annual time step (one step represents one year). Census regions are aggregations of states, not airsheds, watersheds, aquifers, or soil parcels. Pollutant units and spatial compartments must be defined before selecting numeric rates. The annual step is a modeling choice, not an empirical time scale calibrated to a particular location. See [Notebook 02: Pollutant Parameter Specification](notebooks/02_pollutant_parameter_specification.ipynb) for the scaffold audit, pollutant parameter ledger, region table, and source-based readiness summary.

The selected pollutants do not share one natural measurement unit or one environmental medium. PM2.5 is an annual airborne exposure concentration; CO2 is a shared atmospheric stock; nitrate-N is a dissolved nitrogen concentration or load in water; lead is a persistent contaminant in soil. They should not be added into one physical pollution stock without explicit normalization. A composite score can be used for reporting, but its weights must be described as a modeling or health valuation choice.

## Draft regional scenario supplied for Study 3

The following values were supplied as an initial scenario proposal. They are recorded as **assumptions**, not source-calibrated measurements. The names Northeast, Midwest, South, and West refer to U.S. Census regions, but the current model does not yet aggregate environmental data or represent physical airshed, watershed, or soil connectivity for these regions.

| Region | Initial EDI | Starting currency | Annual income | Annual income growth | PM2.5 multiplier | CO2 multiplier | Nitrate multiplier | Lead multiplier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Northeast | 70 | 700 | 65 | 1.5% | 0.9 | 0.9 | 0.8 | 0.9 |
| Midwest | 60 | 550 | 55 | 1.2% | 1.2 | 1.2 | 1.4 | 1.3 |
| South | 55 | 450 | 50 | 2.0% | 1.1 | 1.1 | 1.2 | 1.0 |
| West | 75 | 800 | 75 | 1.8% | 0.9 | 1.0 | 0.8 | 0.8 |

| Pollutant | Initial index | Annual input | Annual retention | Spillover | Prevention effectiveness | Cleanup delay |
|---|---:|---:|---:|---:|---:|---:|
| PM2.5 | 15 | 12 | 0% (proposed) | 20% (proposed) | 70% (proposed) | 1 year (proposed) |
| CO2 | 20 | 10 | Shared stock | Global mixing | 60% (proposed) | Not specified |
| Nitrate-N | 15 | 8 | 80% (proposed) | 10% (proposed) | 60% (proposed) | 2 years (proposed) |
| Lead (Pb) | 10 | 4 | 100% (proposed) | 1% (proposed) | 50% (proposed) | 3 years (proposed) |

The regional income/currency values, growth rates, multipliers, indices, annual inputs, prevention efficiencies, and cleanup delays have not yet been tied to source observations. They can be used as an initial scenario once the table includes units and a documented interpretation. Regional multipliers should eventually be computed from comparable source inventories or explicitly kept as scenario multipliers.

### Necessary interpretation changes before simulation

- **PM2.5:** The state is annual mean exposure, not a pollutant mass that remains in the air for a full year. The proposed 0% annual retention should not be applied to an annual exposure index. Use annual emissions, transport/deposition, and exposure monitoring or a source-receptor approximation to derive each year's annual concentration. EPA's U.S. primary annual standard is 9 micrograms per cubic meter, averaged over three years; WHO recommends 5 micrograms per cubic meter as its annual guideline. These are comparison values, not universal synthetic failure rules. [EPA standard](https://www.epa.gov/system/files/documents/2024-04/2024-pm-naaqs-fr-published.pdf); [WHO guideline](https://www.who.int/publications/b/59593)
- **CO2:** Use a shared atmospheric perturbation/stock, with emissions from all four regions contributing to it. A multi-timescale impulse-response function is better grounded than assigning one annual retention coefficient. Joos et al. (2013) give `R(t) = 0.2173 + 0.2240 exp(-t/394.4) + 0.2824 exp(-t/36.54) + 0.2763 exp(-t/4.304)`, where `t` is years and `R(t)` is the fraction of a CO2 pulse remaining in the atmosphere. The Study 3 code uses these response components. Applying them requires emissions in compatible carbon units and a stated baseline. The supplied initial CO2 index is currently treated in code as a new pulse at time zero; this is a scenario convention, not a measured history. [Joos et al. (2013)](https://acp.copernicus.org/articles/13/2793/2013/)
- **Nitrate-N:** The proposed 80% retention means 20% annual stock removal only in a simplified mass balance. If the state is concentration, annual water volumes and flows are needed. EPA's 10 mg/L nitrate limit is **as nitrogen and for public drinking water**; it is not a general surface-water ecological threshold. [EPA nitrate FAQ](https://nepis.epa.gov/Exe/ZyURL.cgi?Dockey=P10150PM.TXT)
- **Lead:** 100% retention is suitable as a starting assumption for total lead mass because lead does not decay, but model transport and exposure through a mobile/bioavailable fraction. EPA's 200 ppm residential soil screening level is tied to a specific human-health cleanup context, not a universal soil failure threshold. [EPA 2025 lead directive](https://www.epa.gov/superfund/residential-soil-lead-directive-cercla-sites-and-rcra-hazardous-waste-cleanup-facilities)
- **Spillover and mitigation:** The proposed percentages are scenario inputs until connected to airshed transport, hydrologic flow, soil erosion, or a named control technology. A single symmetric percentage should not be assumed to describe all regions or media.
- **Development and emissions:** The regional multipliers can scale a pollutant-specific baseline, but EDI is not itself a physical emissions activity. The EDI-to-activity relationship needs an explicit formula or source data in the regional-economy stage.

The proposed starting indices (15, 20, 15, 10) and annual inputs (12, 10, 8, 4) have no units yet. They must remain labeled indices/scenario units unless converted to pollutant-specific physical units. PM2.5 concentration, CO2 mass or concentration, nitrate-N in water, and lead in soil cannot share the same numerical scale without explicit normalization.

## Pollutant process evidence and candidate model implications

| Pollutant | Source-backed process | Candidate model implication | Parameters still requiring evidence or scenario ranges |
|---|---|---|---|
| PM2.5 | WHO publishes health-based concentration guideline levels. EPA material describes atmospheric particle residence and transport as varying with size, conditions, and altitude; airborne particles can be regionally transported and removed. [WHO guideline](https://www.who.int/publications/b/59593); [EPA PM assessment](https://nepis.epa.gov/Exe/ZyPURL.cgi?Dockey=P1009MLC.TXT) | Represent an atmospheric stock with new emissions, transport between connected airsheds, and removal/deposition. A simple regional exchange is a spatial approximation, not a universal fixed spillover fraction. Prevention reduces new emissions; capture/filtration can remove emissions before release, while ambient cleanup is a distinct and less direct process. | Emissions by activity/source; region connectivity or transport matrix; deposition/removal rate; PM2.5 exposure threshold and averaging period; control efficiencies and costs. Define whether the stock is emissions, ambient concentration, or deposited mass. |
| CO2 | IPCC describes CO2 as rapidly mixed through the troposphere relative to its removal, with no single atmospheric lifetime because land and ocean sinks operate over different time scales. [IPCC FAQ](https://www.ipcc.ch/site/assets/uploads/2020/05/WGI_AR5_FAQ_EN.pdf) | Use a shared atmosphere-wide stock or concentration: sum regional emissions, apply explicitly defined sinks, then expose each region to the common stock. Do not use Study 2-style neighbor transport for atmospheric CO2. Separate source capture (avoided release) from carbon dioxide removal (removing atmospheric CO2 and storing it). | Emissions unit and boundary; baseline atmospheric stock/concentration if used; time step; sink representation; capture/removal capacities, costs, and storage permanence. A simple linear sink is only a stated approximation to multiple carbon-cycle processes. |
| Nitrate (NO3-) | USGS and EPA describe nitrate as soluble/mobile, moving through groundwater and surface-water pathways; transformations including denitrification depend on environmental conditions. Drinking-water sources also distinguish protection/prevention from treatment, with ion exchange and reverse osmosis among removal options. [USGS transport chapter](https://pubs.usgs.gov/circ/circ1316/html/circ1316chap4.html); [EPA agricultural nitrogen overview](https://www.epa.gov/sites/default/files/2015-10/documents/chap2_0.pdf); [EPA treatment guide](https://www.epa.gov/sites/default/files/2021-06/documents/simultaneous_compliance_workbook.pdf) | Define nitrate as a water-system stock, and select whether each region represents a catchment, surface-water body, or groundwater area. Movement should follow a flow/connectivity structure rather than default symmetric neighbor mixing. Natural transformation/removal and engineered water treatment should be separate processes. | Nitrate mass versus concentration (and as NO3- or NO3-N); water volume; hydrological connectivity/flow; source loads; denitrification or biological uptake; treatment efficiency, capacity, brine/residual handling, and cost. |
| Lead (Pb) in soil | EPA states inorganic metals do not degrade through biological or chemical processes and may persist; environmental conditions influence mobility and bioavailability. EPA remediation materials distinguish immobilization/stabilization from removal: immobilization reduces mobility rather than destroying metal mass. [EPA fate overview](https://www.epa.gov/expobox/exposure-assessment-tools-chemical-classes-inorganics-and-fibers); [EPA metals-in-soil remedy fact sheet](https://semspub.epa.gov/work/HQ/174917.pdf) | Track persistent total lead mass separately from its mobile/bioavailable fraction. Do not apply generic natural decay to total lead. Cleanup must say whether it removes mass, contains it, or changes its mobility; these outcomes are not interchangeable. Spillover can represent erosion, runoff, or contaminated sediment movement only after the soil compartment and pathways are defined. | Soil stock unit; total versus mobile/bioavailable stock; region transport pathways; remediation action and residual destination; containment durability; capacity and cost. |

## Emissions estimation structure

For source-based air emissions, EPA describes the activity-factor structure:

```text
emissions = activity rate * emission factor * (1 - control efficiency)
```

The activity rate and emission factor must use compatible units. EPA notes that AP-42 factors are representative estimates for source categories and that source-specific measurements are preferable when available. Thus, an AP-42 value can ground an emissions scenario, but it does not by itself identify a region's annual activity or exact emissions. [EPA AP-42 overview](https://www.epa.gov/air-emissions-factors-and-quantification/ap-42-compilation-air-emissions-factors-stationary-sources); [EPA AP-42 FAQ](https://www.epa.gov/air-emissions-factors-and-quantification/ap-42-frequent-questions)

For CO2, EPA's Emission Factors Hub provides fuel- and activity-based factors. Applying one requires a declared activity quantity and inventory boundary; combustion factors do not automatically represent upstream lifecycle emissions. [EPA GHG Emission Factors Hub](https://www.epa.gov/climateleadership/ghg-emission-factors-hub)

For nitrate and metals, annual loads or measured concentrations need a specified watershed or environmental medium. They cannot be derived from a generic EDI value without an explicit activity-to-load relationship. A source-backed emissions profile will therefore require source activity assumptions even if the four modeled regions remain stylized.

## Candidate bookkeeping equations

These are bookkeeping templates, not approved Study 3 equations. The terms and units must be made consistent for each pollutant before implementation.

For a local stock, a general mass balance is:

```text
stock_next = stock_now
             + emissions_after_prevention
             + incoming_transport
             - outgoing_transport
             - natural_removal
             - cleanup_mass_removed
```

Transport must conserve mass across modeled regions unless an explicit source or sink is represented. If cleanup immobilizes a contaminant rather than removing it, it should change a mobility/exposure state instead of subtracting the contaminant's total mass.

For shared atmospheric CO2, a candidate global balance is:

```text
global_CO2_next = global_CO2_now
                  + sum(regional_CO2_emissions_after_capture)
                  - modeled_atmospheric_removal
```

There is no interregional CO2 transfer term in this representation because the stock is shared and well mixed. Regional exposure uses the shared value. Source capture reduces emissions reaching the atmosphere; atmospheric removal is a separate action and stock flow.

For nitrate, the same balance form can be used only after selecting a water compartment and representing relevant inflows, outflows, and transformations. Concentration updates require water-volume accounting; concentration must not be treated as conserved mass by itself.

## Source-backed guidance versus unresolved choices

### Supported by the reviewed sources

- CO2 is globally mixed much faster than its removal; removal spans several processes and time scales.
- PM2.5 has a health-based concentration guideline, while atmospheric residence and transport depend on physical conditions.
- Nitrate is mobile in water and can move through groundwater and surface water; treatment and source prevention are distinct.
- Inorganic heavy metals persist; remediation may immobilize them without removing total mass.
- Pollution can affect economic productivity. A 2025 OECD study reports a firm-level association interpreted causally in its European panel analysis, but its estimate is specific to its population, exposure measure, and method. [OECD study](https://doi.org/10.1787/318cb85f-en)

### Not established yet

- A common physical stock scale or common risk threshold across the four pollutants.
- Study 3 regional emissions rates, transport fractions, removal rates, action costs, or mitigation efficiencies.
- A universal pollutant-to-income/development damage function.
- Transferable time delays, service lives, or persistence values for unspecified mitigation technologies.
- A single spillover fraction that is valid across atmospheric PM, waterborne nitrate, soil metals, and globally mixed CO2.

These remain design questions. If sources cannot support a transferable value, Study 3 should report a transparent scenario range and test sensitivity rather than imply empirical calibration.

## Stage 1 evidence review and recommended parameterization

This section records evidence checked for the Stage 1 roadmap. It narrows the data sources and equations that can support the next implementation, but it does not silently convert those sources into fitted Study 3 parameters. Study 3 still needs a fixed inventory year, spatial aggregation, and data extraction before its numerical dynamics can be called calibrated.

### Current scaffold audit

`environment.py` and `config.py` provide reusable bookkeeping, but the required configuration is supplied externally and the current values are not a calibrated parameter set. The code currently supports:

| Part | Implemented in the scaffold | Limitation for Stage 1 |
|---|---|---|
| Local pollutants | Per-region initial total stocks, annual emissions, mobile/immobilized bookkeeping, natural-removal fraction, transport matrix, cleanup capacity, and failure threshold. | PM2.5, nitrate, and lead all use the same update order and generic stock equation. No field units or concentration-to-mass conversion is enforced. |
| PM2.5 | Local stock can receive emissions and transfer between regions. | Annual exposure is not represented: the code carries a pollution stock forward and applies generic removal and spillover fractions. |
| CO2 | A shared stock is calculated from annual emission cohorts using the Joos response components. Regional emissions and prevention are summed; there is no neighbor-transfer term. | The configured initial value is inserted as an age-zero pulse, not an observed concentration baseline. No external global reference trajectory or emissions boundary is included. |
| Nitrate-N | Local stocks can have removal, transport, and cleanup. | There is no water volume, discharge, catchment network, concentration conversion, or nitrate-specific removal process. The configured symmetric matrix is not hydrologic routing. |
| Lead | Total and “immobilized” stocks are carried separately; cleanup capacity removes mobile mass and immobilization transfers mobile stock to the immobilized pool. | Emissions are assigned a fixed mobile fraction. The model has no soil mass/depth, reversible soil-water partitioning, leaching/erosion pathway, remobilization, or evidence-based soil-specific immobilization. |
| Parameters and decisions | The schema checks basic index counts, nonnegative values, matrix sizes, and fraction bounds. | These structural checks do not check physical units, empirical provenance, mass balance against an environmental boundary, observational fit, or parameter uncertainty. |

The scaffold's step is called a year, but most local parameters are simple per-step fractions rather than process rates converted using a one-year interval. The `global_removal` action is represented as a negative CO2 cohort, which is a simplifying carbon-cycle response assumption, not a specified removal technology. These are implementation placeholders to replace after the physical compartments and input data are selected; they are not evidence that the corresponding real-world dynamics have been validated.

### PM2.5: use source-to-receptor concentration changes

EPA's COBRA method offers a defensible reduced-form structure for annual PM2.5 exposure. It applies county source-receptor transfer coefficients to emissions changes and estimates annual PM2.5 concentration changes at county receptors. The current matrix includes direct PM2.5 and precursor emissions, and EPA describes it as a screening tool rather than a substitute for a full air-quality model. The 2023 matrix evaluation reported correlations of 0.94 and 0.92 against photochemical model estimates in two source-sector comparisons. [EPA COBRA method](https://www.epa.gov/cobra/how-does-cobra-work); [EPA COBRA v5.1 manual](https://www.epa.gov/system/files/documents/2024-06/cobra-user-manual-v5.1.pdf)

Use the following structure for a modeled annual mean at receptor county `r`:

```text
PM25[r, year] = PM25_baseline[r, year]
                 + sum over source counties s and emitted species p:
                   transfer[p, s, r] * emission_change[p, s, year]
```

Here the transfer coefficients convert emission changes into concentration changes. `PM25_baseline` is observed or modeled ambient concentration, not an emissions stock. EPA's AirData has annual concentration summaries by monitor, including 2025 data; use the matching annual mean statistic and monitor qualification rules rather than mixing annual means with three-year design values. [EPA AirData annual data](https://aqs.epa.gov/aqsweb/airdata/download_files.html); [EPA design values](https://www.epa.gov/air-trends/air-quality-design-values)

For a four-region model, first calculate at county resolution, then aggregate county receptor concentrations using a stated population weighting. Sum source emissions over counties assigned to each Census region, but do not aggregate transfer coefficients by a plain regional average: source mix, receptor population, and the coefficient units all matter. The EPA source-receptor file and a reproducible county-to-region crosswalk are required to derive a 4-by-4 approximation. The current regional multipliers and 0.20 spillover value are not calibrated. EPA's median U.S. annual PM2.5 design value was 7.9 micrograms per cubic meter in 2024; it can be cited as context, not used as a universal initial concentration for every region. [EPA PM2.5 trends](https://www.epa.gov/system/files/documents/2025-08/pm_2024.pdf)

**Ready:** equation structure and valid empirical data products. **Still needed:** choose a common inventory/baseline year, retrieve the matrix and matching emissions inventory, decide treatment of secondary precursors, construct county-level baseline exposure and population weights, and quantify aggregation error. Until then, keep concentration changes and all emissions in physical units and do not add a generic annual retention factor.

### CO2: measured global baseline plus explicit scenario deviations

NOAA reports a 2025 global annual mean of **425.62 ± 0.05 ppm** (dry-air mole fraction). This is the latest complete annual value identified in the reviewed NOAA source and is a suitable observed concentration baseline if the simulation starts in 2025. NOAA reports an increase of **2.06 ± 0.08 ppm from January 1, 2025 to January 1, 2026**, and an average annual growth rate of **2.5 ppm/year over 2016–2025**. These are different statistics: use the former as the latest observed one-year net change, and the latter as a recent-decade scenario comparator. Neither is a source emission factor; both already reflect global emissions and sinks. Extending either into future years is a scenario assumption, not a forecast. [NOAA AGGI annual values](https://gml.noaa.gov/aggi/aggi.html)

The Study 3 cohort implementation represents each input as a pulse and applies the Joos impulse response. It currently treats the initial value as a new age-zero pulse; that is not a valid way to initialize an observed atmospheric concentration. A safer annual-step structure is:

```text
global concentration next = observed/modelled global baseline trajectory
                            + concentration anomaly from modeled-region
                              emission deviations relative to a reference case
```

The reference trajectory must account for global emissions and sinks outside the four modeled regions. A practical scenario can extend global net concentration growth at 2.06 ppm/year as a recent one-year case and 2.5 ppm/year as a recent-decade case, with sensitivity between them. For monthly steps, dividing these annual rates by 12 gives 0.172 and 0.208 ppm/month under an explicitly uniform-growth assumption; the observed annual statistics do not establish actual monthly growth. The four regions should contribute only the difference between their policy emissions and a documented reference emissions path; adding their full emissions on top of the observed global trend would double-count those sources. Global Carbon Budget uses `1 ppm = 2.124 GtC`; converting carbon mass to CO2 mass gives approximately `7.78 GtCO2 per ppm`. If modeled emission deviations are in GtCO2, their concentration anomaly can be calculated as `sum_i (emission_deviation_i / 7.78) * R(age_i)`. Do not treat observed 425.62 ppm as an age-zero emissions cohort. NOAA's annual concentration and observed growth, the Joos response, and the mass conversion are source-backed; carrying recent net growth forward and selecting the four regions' reference emissions remain scenario/calibration choices. [Global Carbon Budget 2025 conversion](https://essd.copernicus.org/articles/18/3211/2026/)

**Ready:** 2025 observed baseline and a source-backed response function. **Still needed:** select the simulation base year; obtain a global reference emissions path and consistent regional emissions for the same boundary/year; choose whether to carry concentration or mass internally; and initialize the perturbation response without replaying unobserved historical cohorts. Notebook 04 compares annual year-end pulses with uniformly distributed monthly pulses under the same hypothetical 1 GtCO2/year deviation. At 40 years the calculated anomalies are 3.2797 ppm and 3.2504 ppm, respectively (0.90% difference). This is a time-resolution check, not empirical calibration. If the global and regional reference paths are not assembled, report scenario ranges rather than claim the concentration trajectory is calibrated.

### Nitrate-N: make catchments the water compartments

USGS Dynamic SPARROW provides annual and seasonal predictions for nitrogen and phosphorus loads, yields, and concentrations across stream reaches and watersheds, making it a useful source for identifying candidate catchments. These products model **total nitrogen**, however, and must not be relabeled as nitrate-N. USGS load-estimation research also shows that nitrate-plus-nitrite load estimates depend on sampling, flow, and method; performance varies among sites. A pilot at USGS-05474500 (Mississippi River at Keokuk, Iowa) has now been assembled: 20,591 approved 15-minute nitrate-plus-nitrite readings were matched to daily discharge for 217 days from April 13 to November 23, 2023. The measurement is nitrate plus nitrite as N (not nitrate-only), and the site drains about 119,000 square miles, crossing well beyond the Census-region boundary. It is a unit and monthly-load pilot, not a representative Midwest catchment parameter. [USGS Dynamic SPARROW release](https://data.usgs.gov/datacatalog/data/USGS%3A6931dab4d4be024058c06057); [USGS annual load methods review](https://pubs.usgs.gov/sir/2019/5084/sir20195084.pdf)

Use Census regions to group agents and emission sources, not as four water bodies. A defensible small model can select one or more monitored surface-water catchments within each Census region, represent water mass and annual discharge for each catchment, and connect them using downstream flow. For a well-mixed reach with mass `M` kg N, volume `V` m3, and annual outflow `Q` m3/year, concentration is `C = M / V` kg N/m3 and advective export is `Q * C` kg N/year. Convert kg N/m3 to mg N/L by multiplying by 1,000.

For in-stream processing, use a reach travel-time equation rather than a universal annual retention fraction:

```text
mass delivered downstream = mass entering reach * exp(-k * travel_time)
```

`k` is a first-order process rate and `travel_time` is the reach's water travel time in the same time unit. USGS SPARROW implementations use first-order loss based on reach travel time, and some include depth or reservoir hydraulic loading. This supports the equation form, not one national coefficient. A published southeastern U.S. SPARROW total-nitrogen model estimated a rate parameter tied to stream depth; it is not a nitrate-only coefficient and should not be copied directly into Study 3. Estimate candidate nitrate-N removal from selected monitored catchments or test a clearly labeled range informed by relevant site studies. [USGS Pacific Northwest SPARROW method](https://pubs.usgs.gov/sir/2013/5103/section3.html); [USGS Southeast SPARROW method](https://pubs.usgs.gov/sir/2019/5135/sir20195135.pdf); [Basu et al. stream removal formulation](https://www.ce.berkeley.edu/sites/default/files/assets/users/thompson/Basu%20et%20al%202011.pdf)

**Ready:** concentration and flow units, a matched 2023 partial-year large-river pilot, and the mass-flow equation. For this pilot, daily load is approximated as `mean concentration (mg N/L) * daily water volume (m^3) / 1000` kg N/day. The approximation is not an official USGS load estimate. **Still needed:** select catchments with boundaries appropriate to the four-region model; obtain complete annual/monthly nitrate-specific concentration and discharge; define water volume and reach links; estimate loads and travel times; and select documented scenario ranges for in-stream removal. The one pilot does not calibrate regional initial stocks or natural removal. Dynamic SPARROW total-N outputs can provide context or catchment selection, not a nitrate-specific rate. The proposed 80% annual retention and 10% spillover remain unsupported.

### Lead: initialize total concentration from soil data, keep mobility operational

The USGS conterminous-U.S. soil geochemistry dataset includes samples from 0–5 cm surface soils and is suitable for describing regional-scale geogenic background concentrations. It is not an estimate of total urban/industrial contamination. EPA Method 1340 measures in-vitro bioaccessibility for an ingestion exposure assessment; it does not measure the fraction that leaches or transports in water. [USGS soil geochemistry data](https://www.usgs.gov/faqs/does-usgs-have-reports-background-levels-elements-soils-and-other-surficial-materials); [EPA Method 1340](https://www.epa.gov/hw-sw846/sw-846-test-method-1340-vitro-bioaccessibility-assay-lead-soil)

For initial conditions, use a defined soil depth and dry-soil mass per modeled area. Convert a soil concentration in mg Pb/kg dry soil to a total mass only after specifying the area and soil bulk mass. NRCS gives a typical soil bulk-density range of 1.0?1.7 g/cm^3. For an explicitly synthetic 1-hectare reference parcel and a 0?5 cm layer, this gives 500,000?850,000 kg dry soil. Applying the USGS median concentration of 18.1 mg/kg gives a derived geogenic lead mass of 9.05-15.385 kg; combining the concentration IQR with the density range gives 6.75?20.315 kg. These are derived scenario masses, not measured regional stocks. Use matched site data or a transparent distribution of observed concentrations; do not use a single national mean as an urban contamination estimate. [NRCS soil bulk-density guide](https://www.nrcs.usda.gov/sites/default/files/2022-10/Soil%20Quality%20Test%20Kit%20Guide.pdf). Track total Pb mass separately from a mobile or exposure-relevant pool. Immobilization moves mass between model pools but conserves total Pb. Excavation subtracts the removed mass and records its destination outside the soil compartment. Lead has no natural decay term.

USGS reports a median of **18.1 mg Pb/kg dry soil** for the 0–5 cm conterminous-U.S. soil samples collected in 2007–2010, with an interquartile range of 13.5–23.9 mg/kg. This is a measured geochemical background reference, not a regional urban-soil initial condition. The distribution includes very high values; the source reports a range from below 0.5 to 12,400 mg/kg, so a median or trimmed distribution is more useful for a background scenario than the maximum. [USGS lead distribution](https://pubs.usgs.gov/sir/2017/5118/sir20175118_element.php?el=82); [EPA lead assessment appendix](https://www.epa.gov/system/files/documents/2025-01/2024_pb_isa_appendix_11_ecological_effects.pdf)

There is no universal mobile fraction that transfers across soil types. EPA's lead soil-water partition review gives conditional `Kd` values from **150 to 44,580 L/kg** across its listed soil-pH and dissolved-lead bins (the original table reports mL/g, numerically equal to L/kg). The estimate depends strongly on pH, solution concentration, organic matter, clay, and whether precipitation affects the result. This broad range is suitable for scenario sensitivity only; it should not be assigned as a regional empirical constant. [EPA lead Kd review](https://www.epa.gov/sites/default/files/2015-05/documents/402-r-99-004b.pdf)

For a defined soil compartment with total Pb mass `M_total` mg, dry-soil mass `m_soil` kg, pore-water volume `V_water` L, and a linear equilibrium partition coefficient `Kd` L/kg, a simple two-phase partition gives:

```text
M_total = C_water * V_water + (Kd * C_water) * m_soil
M_mobile_water = M_total * V_water / (V_water + Kd * m_soil)
```

This derives the aqueous/mobile mass fraction from the soil-to-water ratio; it does not make the coefficient a universal “mobile percentage.” The equilibrium assumption also omits kinetic limitations and complexation. Keep natural reversible sorption separate from a deliberate stabilization action: an intervention may shift the modeled partition or reduce erosion/leaching, while excavation removes Pb mass. Do not count ordinary sorption as permanent immobilization. The proposed 1% spillover, 50% prevention efficiency, and 3-year cleanup delay still lack a defined technology or pathway and remain unselected assumptions.

### Current empirical anchors

| Pollutant | Source-supported numerical anchor | What it can initialize or constrain | What it does not establish |
|---|---|---|---|
| PM2.5 | CDC county estimates aggregated for 2020: Northeast 7.420, Midwest 8.079, South 8.145, West 10.608 ug/m^3. | A population-weighted 2020 exposure baseline for each Census region, with county population coverage reported. | Emissions contributions, source-receptor coefficients, or observed monitor means; these are model-derived daily county estimates. |
| CO2 | 425.62 ± 0.05 ppm global annual mean in 2025; NOAA's Jan. 2025 to Jan. 2026 increase was 2.06 ± 0.08 ppm. | Shared global atmospheric concentration at a 2025 start date; 2.06–2.5 ppm/year can bracket recent net-growth scenario extensions. | Future forecast or regional emission contribution by itself. |
| Nitrate-N | At USGS-05474500, 20,591 approved 15-minute nitrate-plus-nitrite measurements in mg N/L matched to daily flow for 217 days in 2023; approximate partial-period load is 87.07 million kg N. | A partial-year unit and monthly-load pilot for one large Mississippi River site. | Nitrate-only concentration, complete annual load, regional baseline, or in-stream removal coefficient. |
| Lead | 18.1 mg Pb/kg dry soil median in the 0–5 cm conterminous-U.S. geochemical survey (2007–2010); IQR 13.5–23.9 mg/kg. EPA's conditional soil-water `Kd` estimates range from 150 to 44,580 L/kg across the reviewed pH/concentration bins. | Geogenic surface-soil background reference; the USGS concentration and NRCS bulk-density range derive a labeled 1-hectare reference stock of 9.05-15.385 kg Pb at the median concentration; `Kd` can inform a conditional equilibrium sensitivity range. | Urban/industrial contamination, one region-wide mobile fraction, or soil mass without a defined area and depth. |

### PM2.5 regional exposure baseline calculated for 2020

Notebook 04 now calculates annual county exposure estimates using CDC's `pm25_pop_pred` daily series for 2020. It averages the daily county estimates, joins them to the Census Bureau's 2020 county population estimate (2023 vintage), then computes population-weighted Census-region means. The results are Northeast **7.420 micrograms per cubic meter** (93.76% population coverage), Midwest **8.079 micrograms per cubic meter** (99.83%), South **8.145 micrograms per cubic meter** (99.78%), and West **10.608 micrograms per cubic meter** (97.03%). County counts and coverage percentages are displayed in the notebook. Coverage shortfalls should be considered when comparing the regional estimates.

The CDC values are modeled estimates derived from spatial predictions, not direct monitor means. The `pm25_pop_pred` field applies population weighting within each county; the additional Census weighting combines county estimates into a region-level population-weighted mean. The regional result is an exposure baseline, not an emission rate or source-receptor calibration. [CDC daily county PM2.5 data](https://data.cdc.gov/Environmental-Health-Toxicology/Daily-County-Level-PM2-5-Concentrations-2001-2022/53mz-4zqd); [Census Bureau county population estimates, 2023 vintage](https://www2.census.gov/programs-surveys/popest/datasets/2020-2023/counties/totals/co-est2023-alldata.csv).

The downloaded source extracts are stored in `study_3_pollutant_dynamics/data/`. The annual CDC file averages `pm25_pop_pred` by county; the monthly file averages it by county and month. The Census extract keeps county rows (`SUMLEV = 50`) and `POPESTIMATE2020`. Notebook 04 performs the FIPS join, region assignment, coverage calculation, and population-weighted summaries. The files make the calculations reproducible without a live API request.

### Time-step implication from PM2.5 observations

The CDC daily county dataset is also aggregated to monthly exposure for 2020. The four-region monthly values are in Notebook 04; their day-weighted annual means reproduce the annual regional table. The West ranges from 5.237 ug/m^3 in March to 27.408 ug/m^3 in September, while its annual mean is 10.608 ug/m^3. This single-year result shows how an annual mean can hide large within-year exposure variation. It supports a monthly PM2.5 state if agents are expected to respond to episodic conditions. It does not establish that 2020's range is typical of other years.

The 2020 PM2.5 range and nitrate seasonality support a monthly environment and agent decision step if agents should respond to conditions within the year. A daily time step is unnecessary unless daily actions or daily exposure thresholds become part of the research question. PM2.5 exposure can be calculated from daily inputs and represented by monthly means. CO2 emissions and annual financial flows can be divided across months only under an explicit uniform-within-year assumption; annual growth rates should be converted with compounding, not simply divided by twelve. Lead remains a persistent soil mass with no natural decay, and its monthly removal or immobilization must be parameterized as a rate or converted from annual fractions consistently.

For any annual proportional removal fraction `f_year`, a constant monthly fraction with the same annual effect is `f_month = 1 - (1 - f_year)^(1/12)`. For a first-order rate constant `k`, use `k_month = k_year / 12` when units are per year, keeping `k * travel_time` dimensionless. Annual concentrations should be calculated as day-weighted means of monthly concentrations; annual mass loads should be summed across monthly loads. USGS load-estimation methods use concentration, discharge, season, and time, and show estimates are less reliable when high-flow conditions are under-sampled. [USGS annual load methods](https://pubs.usgs.gov/publication/sir20195084); [USGS river nitrate seasonality](https://water.usgs.gov/nrp/jharvey/pdf/Alexander%20etal%202009%20nitrogen%20biogeochemistry%20rivers.pdf).

PM2.5 monitor data are available as annual concentrations, while EPA design values use a three-year regulatory statistic. Do not use a design value as though it were a single-year observation. The EPA 2023–2025 climate-region table reports distributions of daily 24-hour observations (`DA24`), not annual mean exposure. It is useful for daily concentration context, but not as the annual exposure input. The report's climate regions also do not match Census regions; use monitor-level annual means and a Census-state crosswalk before presenting four regional values. [EPA 2025 PM summary](https://www.epa.gov/system/files/documents/2026-07/pm_2025.pdf); [EPA annual monitor downloads](https://aqs.epa.gov/aqsweb/airdata/download_files.html)

### What the current sensitivity calculations show

Notebook 04 extends the analytical checks without adding values to the environment configuration:

- Extending the two observed CO2 growth statistics as constant annual scenarios gives **508.02 ppm** after 40 years at 2.06 ppm/year and **525.62 ppm** at 2.5 ppm/year. The 17.60 ppm difference shows how much the global reference assumption can change a long episode; neither trajectory is a forecast.
- At a hypothetical water-to-soil ratio of 1 L/kg, the EPA `Kd` endpoints yield mobile water fractions of about **0.662%** (`Kd = 150 L/kg`) and **0.00224%** (`Kd = 44,580 L/kg`). This is an equilibrium sensitivity calculation; the water-to-soil ratio is a scenario input, and the coefficients are conditional estimates rather than region-specific measurements.
- The nitrate equation's dimensionless `k × travel time` check gives 63.2% removal at a product of 1 and 99.3% at 5. This confirms the mathematical response of `1 - exp(-kτ)`; those dimensionless values are not empirical nitrate rates or annual retention estimates.

These are calculations from cited anchors or mathematical checks, not calibration against observed pollution trajectories. PM2.5 source-receptor coefficients and nitrate catchment rates are still awaiting matched empirical inputs.

## Stage 1 status

The empirical data products now identified can support PM2.5 concentration-change calibration, a measured global CO2 starting concentration, annual water-nutrient load estimation, and a geogenic lead-soil baseline. They do not yet support one universal four-region set of emissions, transport, removal, and intervention coefficients. PM2.5 and nitrate offer useful annual observations, but their aggregation and model boundaries must be fixed first. CO2 needs a reference-path/deviation design to avoid double-counting. Lead needs a defined soil compartment and operational mobility measure.

Notebook 03's controlled cases verify bookkeeping and numerical behavior under hypothetical inputs. Notebook 04's CO2, lead-partition, and nitrate-form calculations also run as analytical sensitivities. These are mathematical checks, not empirical calibration or environmental validation. The 2020 PM2.5 exposure baseline is an empirical aggregation of model-derived county estimates, but it does not calibrate the emissions transfer equation. No pollutant process equation has yet been empirically calibrated, and no full environmental validation has been run. Stage 1 remains open until the data boundaries are selected, reproducible empirical inputs are assembled, candidate parameters or ranges are quantified, and the sensitivity checks are repeated against those inputs. The current environment scaffold should not yet be described as source-calibrated.

## Next design decisions

Before writing the Study 3 dynamics code, decide:

1. The intended physical meaning and unit of one region and one time step.
2. Whether nitrate is modeled in surface water, groundwater, or a simplified catchment compartment.
3. Which heavy-metal species and environmental compartment are represented, and whether the modeled state is total mass, mobile mass, or exposure potential.
4. Whether the initial model tracks physical units separately and reports pollutant-specific thresholds, or applies a documented normalization for cross-pollutant summaries.
5. Which documented sources can supply parameters for that scope; where they cannot, define labeled scenario ranges and validation criteria.

Regional economies, pollution damages to income/development, mitigation delays and persistence, and full model validation follow after pollutant process definitions. Their parameters are intentionally not selected in this first specification.

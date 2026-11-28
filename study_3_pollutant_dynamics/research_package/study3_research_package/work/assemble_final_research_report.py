"""Assemble the canonical Study 3 research report from current evidence sections."""
from pathlib import Path
import re

OUT = Path("outputs/study3_final_research_report.md")
main = Path("outputs/study3_research_report.md").read_text(encoding="utf-8")
sup = Path("outputs/study3_quantitative_supplement.md").read_text(encoding="utf-8")
brief = Path("outputs/study3_remaining_research_brief.md").read_text(encoding="utf-8")


def section(text: str, heading: str, occurrence: int = 1) -> str:
    lines = text.splitlines()
    matches = [i for i, line in enumerate(lines) if line.strip() == heading]
    if len(matches) < occurrence:
        raise ValueError(f"Heading not found: {heading} ({occurrence})")
    start = matches[occurrence - 1]
    level = len(lines[start]) - len(lines[start].lstrip("#"))
    end = len(lines)
    for i in range(start + 1, len(lines)):
        line = lines[i]
        if line.startswith("#"):
            hlevel = len(line) - len(line.lstrip("#"))
            if hlevel <= level:
                end = i
                break
    return "\n".join(lines[start:end]).strip()


def sub_until(text: str, start_heading: str, end_heading: str) -> str:
    lines = text.splitlines()
    starts = [i for i, line in enumerate(lines) if line.strip() == start_heading]
    ends = [i for i, line in enumerate(lines) if line.strip() == end_heading]
    if not starts or not ends or ends[0] <= starts[0]:
        raise ValueError((start_heading, end_heading))
    return "\n".join(lines[starts[0]:ends[0]]).strip()


def fix_prob_language(value: str) -> str:
    value = value.replace("1% annual event probability", "1% per-episode event probability")
    value = value.replace("1% annual occurrence", "1% per-episode occurrence")
    value = value.replace("1% annual catastrophe probability", "1% per-episode catastrophe probability")
    value = value.replace("annual event probability", "per-episode event probability")
    value = value.replace("annual catastrophe probability", "per-episode catastrophe probability")
    value = value.replace("annual catastrophe chance", "per-episode catastrophe chance")
    value = value.replace("Study 3's 1% episode chance", "Study 3's 1% per-episode chance")
    return value


executive = section(main, "## 1. Executive summary")
model = section(main, "## 2. Existing environment reference")
eqs = section(main, "## 5. Mathematical models and equations")
checks = section(main, "## 8. Recommended validation for the implementation agent")

exposure = section(sup, "## 1. Exposure benchmarks and operational severity bands")
economy = section(sup, "## 2. Quantified pollution and economic effects")
weather_mix = section(sup, "## 4. Catastrophe frequency and regional allocation")
preparedness = section(sup, "## 5. Preparedness, event effects and post-collapse activity")
parameter_treatment = section(sup, "## 6. Recommended parameter treatment")
regional_economy = section(sup, "### Regional economic profiles (state GDP aggregated to Census regions)")
environmental_events = section(sup, "### Quantitative environmental effects and recovery after disasters")
severe = section(sup, "### A. Severe and extreme exposure evidence")
growth = section(sup, "### B. Pollution and economic growth: most direct quantified links")
cat_impacts = section(sup, "### D. Catastrophe effects and recovery durations")
preparedness_findings = section(sup, "### F. Preparedness, recovery improvement and deterioration")
postcollapse = section(sup, "### G. Pollutant-specific emissions after economic disruption")

intensities = section(brief, "## 1. Sector pollutant intensity")
hazard_probs = section(brief, "## 2. Conditional hazard probabilities")
cat_ranges = section(brief, "## 3. Economic and environmental impact ranges")
investment = section(brief, "## 4. Sector investment intensity")
nitrate = section(brief, "### Agricultural nitrate runoff per production unit")
lead = section(brief, "### Sector-specific lead and diffuse contamination")
historical = section(brief, "### Historical damaging geophysical event counts")

# Trim superseded repeated rows and repeated summaries while retaining unique evidence.
cat_impacts = "\n".join(
    line for line in cat_impacts.splitlines()
    if not line.startswith("| Earthquake, FEMA P-366") and not line.startswith("| Tsunami, FEMA P-2426")
)
preparedness = re.sub(
    r"\n\nThe 2020 U\.S\. COVID activity shock is an imperfect temporary disruption analog:.*?\[post_collapse_emission_profiles\.csv\]\(post_collapse_emission_profiles\.csv\)\.",
    "",
    preparedness,
    flags=re.S,
)
historical = historical.replace("catalog-derived lower-bound occurrence histories", "catalog-derived historical record counts")

content = f'''# Study 3 — Final Research Report

**Prepared:** 26 November 2026  
**Purpose:** Consolidated empirical evidence, parameter recommendations, and remaining limitations for the Regional Pollution MARL Study 3.  
**Canonical report:** This document replaces the separate research report, quantitative supplement, and follow-up brief. Supporting datasets and processing scripts accompany it in the Study 3 research package.

## Executive summary

{executive.removeprefix("## 1. Executive summary").strip()}

### Main conclusions

- Keep the four pollutant stocks and their units distinct. Use operational severity bands only as scenario labels, not scientifically established collapse thresholds.
- Treat catastrophe occurrence as a **1% probability per simulation episode**, as requested. This is a synthetic trigger; do not annualize it. Hazard type and region distributions are conditional allocations after the episode trigger.
- Use the newly compiled five-sector emission intensities and investment ratios as first-pass proxies with their coverage limits. The pollutant inventory boundaries differ, and national sector ratios cannot stand in for regional exposure or direct policy costs.
- Use NOAA/NCEI event records and FEMA/USGS hazard products as retrospective counts, local hazard exceedance information, and loss anchors. They do not support one universal catastrophe probability, GDP multiplier, or pollutant shock.
- Keep pollutant flows separate from accumulated stocks, especially for CO₂, nitrate, and lead. A fall in current emissions does not instantly remove legacy or environmental stock.

## 1. Study 3 model context

{model.removeprefix("## 2. Existing environment reference").strip()}

## 2. Pollutant benchmarks and effects

{exposure.removeprefix("## 1. Exposure benchmarks and operational severity bands").strip()}

{economy.removeprefix("## 2. Quantified pollution and economic effects").strip()}

## 3. Regional economy, sector emissions, and investment

{regional_economy.removeprefix("### Regional economic profiles (state GDP aggregated to Census regions)").strip()}

{intensities.removeprefix("## 1. Sector pollutant intensity").strip()}

{investment.removeprefix("## 4. Sector investment intensity").strip()}

These investment intensities are capex divided by same-year nominal value added, not marginal action costs. BEA's 2024 national real value-added changes were agriculture −3.2%, utilities +2.4%, manufacturing +3.8%, information +7.4%, and private services +2.9%; these are realized national growth rates, not forecasts or regional estimates. Source: [BEA 2026 annual-account update](https://apps.bea.gov/scb/issues/2026/09-september/0926-nea-annual-update.htm).

## 4. Catastrophe probabilities, impacts, and recovery

### Conditional regional mix for six weather hazards

{weather_mix.removeprefix("## 4. Catastrophe frequency and regional allocation").strip()}

### Geophysical hazards and conditional probability evidence

{hazard_probs.removeprefix("## 2. Conditional hazard probabilities").strip()}

Do not combine the conditional NOAA weather-hazard mix with the geophysical count tables as if they shared a denominator. The 1% per-episode occurrence trigger is a separate synthetic design choice. Use asset- and threshold-specific hazard probabilities when those are available.

### Historical damaging geophysical events

{historical.removeprefix("### Historical damaging geophysical event counts").strip()}

### Regional loss anchors and measured environmental effects

{cat_ranges.removeprefix("## 3. Economic and environmental impact ranges").strip()}

{environmental_events.removeprefix("### Quantitative environmental effects and recovery after disasters").strip()}

{cat_impacts.removeprefix("### D. Catastrophe effects and recovery durations").strip()}

### Preparedness and recovery

{preparedness.removeprefix("## 5. Preparedness, event effects and post-collapse activity").strip()}

FEMA P-2426's evacuation scenarios provide one additional preparedness mechanism: in American Samoa, modeled fatalities fall from about 174 with a 10-minute departure delay to about 16 with 5 minutes; Guam falls from about 1,400 to 380; and the Northern Mariana Islands from about 3,807 to 3. These are evacuation-model outputs, not observed casualty reductions, and depend on local arrival time and exposed population.

### Emissions after economic disruption

{postcollapse.removeprefix("### G. Pollutant-specific emissions after economic disruption").strip()}

### Agricultural nitrate intensity

{nitrate.removeprefix("### Agricultural nitrate runoff per production unit").strip()}

### Lead releases and diffuse contamination

{lead.removeprefix("### Sector-specific lead and diffuse contamination").strip()}

## 5. Recommended parameter treatment

{parameter_treatment.removeprefix("## 6. Recommended parameter treatment").strip()}

### Proposed model forms

{eqs.removeprefix("## 5. Mathematical models and equations").strip()}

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

{checks.removeprefix("## 8. Recommended validation for the implementation agent").strip()}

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
'''

content = fix_prob_language(content)
# Avoid references to former report files and ensure one consistent episode-based assumption.
content = content.replace("[the Study 3 research report](study3_research_report.md)", "this final report")
content = re.sub(r"1% annual probability", "1% per-episode probability", content, flags=re.I)
OUT.write_text(content, encoding="utf-8")
print(f"Wrote {OUT} ({len(content.splitlines())} lines)")

"""Combine Study 3 evidence and design values into one searchable parameter ledger."""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "master_parameter_reference.csv"
DATA = ROOT / "outputs"
FIELDS = ["parameter_group", "parameter", "value_or_range", "unit", "geography_or_sector", "period_or_duration", "evidence_class", "model_use_or_status", "source_url_or_method", "supporting_dataset", "notes"]
rows: list[dict[str, str]] = []


def add(group, parameter, value, unit="", geography="", period="", evidence="", status="", source="", dataset="", notes=""):
    rows.append(dict(zip(FIELDS, map(str, (group, parameter, value, unit, geography, period, evidence, status, source, dataset, notes)))))


def read(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


for r in read("normalized_simulation_parameters.csv"):
    known_sources = {
        "PM2.5 annual reference": "https://www.who.int/publications/i/item/9789240034228/; https://www.epa.gov/criteria-air-pollutants/naaqs-table",
        "CO2 2024 global concentration": "https://gml.noaa.gov/ccgg/trends/",
        "CO2 simplified forcing at 422.8 vs 278": "https://www.ipcc.ch/report/ar6/wg1/downloads/report/IPCC_AR6_WGI_FGD_Chapter07_SM.pdf",
        "Nitrate-N drinking water MCL": "https://www.epa.gov/ground-water-and-drinking-water/national-primary-drinking-water-regulations",
        "Lead soil screening level": "https://www.epa.gov/superfund/residential-soil-lead-directive-cercla-sites-and-rcra-hazardous-waste-cleanup-facilities",
        "Lead soil removal management level": "https://www.epa.gov/superfund/residential-soil-lead-directive-cercla-sites-and-rcra-hazardous-waste-cleanup-facilities",
    }
    add("Model benchmark or design", r["parameter"], r["empirical_value_or_range"], r["unit"], period="", evidence=r["classification"], status=f"Proposed value: {r.get('proposed_simulation_value','')}; {r.get('calibration_status','')}", source=known_sources.get(r["parameter"], r["source_or_reason"]), dataset="normalized_simulation_parameters.csv", notes=r["source_or_reason"])

for r in read("pollutant_exposure_response.csv"):
    add("Pollutant exposure benchmark", f"{r['pollutant']} — {r['observed_consequence_or_benchmark']}", f"{r['concentration_or_change']} {r['magnitude']}", r["unit"], period=r["exposure_duration"], evidence=r["classification"], status="Context only; see source-specific limitation", source=r["source_url"], dataset="pollutant_exposure_response.csv", notes=r["notes"])

for r in read("pollutant_economic_damage.csv"):
    add("Pollution–economy evidence", f"{r['pollutant_or_driver']} — {r['economic_outcome']}", f"{r['numerical_effect']} ({r['exposure_change']})", period=r["timescale"], evidence=r["classification"], status=r["transferability"], source=r["source_url"], dataset="pollutant_economic_damage.csv")

for r in read("sector_emission_intensity_comparable.csv"):
    add("Sector pollutant intensity", f"{r['sector']} — {r['pollutant']}", r["kg_emissions_per_million_2017_usd_value_added"], "kg per $million 2017 current value added", r["sector"], str(r["data_year"]), "EPA source-attributed or reported releases / BEA value added", "Proxy; do not compare magnitudes across media; blanks in source table mean unknown", r.get("source_url", r.get("emission_scope", "")), "sector_emission_intensity_comparable.csv", f"Total={r['emissions_kg_per_year']} kg/year; denominator=${r['bea_value_added_million_2017_usd']} million; {r.get('coverage_note','')}")

for r in read("sector_investment_intensity.csv"):
    for metric, value, unit in [("Capex / value added", r["capex_as_percent_value_added"], "%"), ("Capital expenditure", r["capex_billions_current_usd"], "billion current USD"), ("Value added", r["bea_value_added_billions_current_usd"], "billion current USD")]:
        add("Sector investment intensity", f"{r['sector']} — {metric}", value, unit, r["sector"], str(r["year"]), "Census ACES / USDA NASS over BEA", "Proxy; scope and employer coverage caveats apply", r.get("source_url", r["source_scope"]), "sector_investment_intensity.csv", r["coverage_note"])

for r in read("regional_gdp_by_industry_2025.csv"):
    add("Regional economic profile", r["industry"], r["value_added_millions_current_usd"], "million current USD", r["census_region"], str(r["year"]), "BEA value added summed from states/DC", "Nominal level; not real growth or investment", r.get("source_url", r["source"]), "regional_gdp_by_industry_2025.csv", r["notes"])

for r in read("sector_economic_profiles.csv"):
    add("National sector economic profile", r["sector_or_proxy"], r["value_added_billions_current_USD"], "billion current USD", r["NAICS_or_definition"], str(r["year"]), "BEA current-dollar value added", "Context only; nominal changes are not real growth", r["source_url"], "sector_economic_profiles.csv", r["caveat"])

for r in read("catastrophe_type_probabilities.csv"):
    noaa_url = "https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/"
    add("Weather-hazard historical mix", f"{r['hazard']} — selected unique episode count", r["unique_qualifying_national_episodes"], "recorded episodes", "United States", "2000-2024 archive extraction", "NOAA selected severe episode records", "Conditional distribution input only; not absolute event probability", noaa_url, "catastrophe_type_probabilities.csv", r["basis"])
    add("Weather-hazard conditional type share", r["hazard"], r["conditional_probability_among_six_NOAA_types"], "fraction per qualifying NOAA episode", "United States", "Conditional on one of the six included hazards", "Derived from recorded unique episode counts", "Conditional mix only; not the 1% per-episode catastrophe trigger", noaa_url, "catastrophe_type_probabilities.csv", f"Six hazards only; {r['basis']}")

for r in read("regional_catastrophe_probabilities.csv"):
    for region in ("Northeast", "Midwest", "South", "West"):
        add("Weather-hazard regional conditional share", f"{r['hazard']} — {region}", r[region], "fraction per listed hazard episode", region, "Conditional on hazard type", "Derived from NOAA severe episode-region counts", "Conditional regional allocation only", "https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/", "regional_catastrophe_probabilities.csv", f"Rounded; region shares sum to 1 within rounding; {r['basis']}")

for r in read("catastrophe_joint_probabilities.csv"):
    add("Weather-hazard joint conditional share", f"{r['hazard']} — {r['region']}", r["joint_probability_among_six_NOAA_types"], "fraction per six-hazard episode", r["region"], "Conditional on a listed NOAA episode", "Derived joint distribution", "Alternative to sequential type then region sampling; not absolute odds", "Computed from normalized NOAA episode/type and region counts", "catastrophe_joint_probabilities.csv", "Rounded; full table sums to 1 within rounding")

for r in read("catastrophe_effect_ranges.csv"):
    val = f"low={r['low']}; reference={r['reference']}; high={r['high']}"
    add("Catastrophe or mitigation effect", f"{r['hazard']} — {r['affected_variable']}", val, r["unit"], r["hazard"], r["duration_or_scale"], r["classification"], r["evidence_basis"], "See evidence basis", "catastrophe_effect_ranges.csv", "")

for r in read("disaster_preparedness_parameters.csv"):
    add("Preparedness evidence", f"{r['measure']} — {r['hazard']}", f"{r['reported_cost_or_investment']}; effect: {r['damage_or_benefit_effect']}", r["unit"], r["hazard"], r["lifespan_or_duration"], r["classification_and_limit"], "BCR is not a damage-reduction coefficient", r["source_url"], "disaster_preparedness_parameters.csv", "")

for r in read("post_collapse_emission_profiles.csv"):
    add("Disruption emissions response", f"{r['disruption']} — {r['pollutant']}", r["emission_change"], r["duration"], r["interpretation"], r["duration"], "Observed/estimated stress analog", "Temporary flow change; not permanent stock remediation", r["source_url"], "post_collapse_emission_profiles.csv", f"Activity change: {r['economic_or_activity_change']}")

for r in read("historical_geophysical_counts_1900_2025.csv"):
    add("Historical geophysical count", f"{r['hazard']} — {r['geography']} — count", r["qualifying_event_count"], "catalog records", r["geography"], r["time_window"], "Database-specific selection rule", "Retrospective archived count; not a prospective probability", r.get("source_url", r["selection_criteria"]), "historical_geophysical_counts_1900_2025.csv", f"{r['selection_criteria']}; {r['coverage_note']}")
    add("Historical geophysical count", f"{r['hazard']} — {r['geography']} — average records/year", r["average_records_per_year"], "records/year (descriptive only)", r["geography"], r["time_window"], "Derived count / 126 years", "Not an event probability; counts are thresholded/incomplete", r.get("source_url", r["selection_criteria"]), "historical_geophysical_counts_1900_2025.csv", f"{r['selection_criteria']}; {r['coverage_note']}")

for r in read("lead_sector_release_2017.csv"):
    for field, name in [("TRI_elemental_lead_releases_to_ground_kg", "TRI elemental lead to ground"), ("TRI_lead_compound_releases_to_ground_kg", "TRI lead compounds to ground")]:
        add("Lead release by sector", f"{r['sector']} — {name}", r[field], "kg reported substance/year", r["sector"], "2017", "EPA TRI reported facility releases", "Not diffuse deposition; compound mass is not elemental-Pb equivalent; blank is not zero", r.get("source_url", ""), "lead_sector_release_2017.csv", f"{r['denominator_or_normalization']}; {r['coverage_note']}")

OUT.parent.mkdir(parents=True, exist_ok=True)
with OUT.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerows(rows)
print(f"Wrote {len(rows)} rows to {OUT}")

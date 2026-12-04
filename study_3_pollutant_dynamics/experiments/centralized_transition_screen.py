"""Targeted deterministic screen of low-carbon sector-transition policies.

This follows the initial Study 3 feasibility grid. It reuses the frozen
environment and exact sustainability criteria, evaluates three rule
controllers over the same eight scenarios and three seeds, and compares them
with matched baseline rules from the initial screen. It does not train RL.

"""
from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

from study_3_pollutant_dynamics.experiments.feasibility_search import (
    EDI_TARGET_MULTIPLIERS,
    EVALUATION_SEEDS,
    HORIZON,
    POLLUTANT_LIMITS,
    SETTLING_YEARS,
    TREND_END_YEAR,
    TREND_START_YEAR,
    TREND_TOLERANCE,
    annual_record,
    choose_actions,
    evaluate_criteria,
    make_environment,
    scenario_specs,
)


ROOT = Path(__file__).resolve().parents[1]
BASELINE_RUN = ROOT / "results" / "feasibility_search_20261203_173413"
OUTPUT = ROOT / "results" / f"centralized_transition_screen_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
LOCAL_RISK_TRIGGER = 0.65
CO2_TRIGGER_PPM = 560.0
EDI_TARGET_MULTIPLIER = 1.25


def transition_specs():
    base = {"local_risk_trigger": LOCAL_RISK_TRIGGER,
            "co2_trigger_ppm": CO2_TRIGGER_PPM,
            "edi_target_multiplier": EDI_TARGET_MULTIPLIER,
            "development_sector": "Technology",
            "strategy": "low_carbon_technology_transition"}
    return [
        {**base, "kind": "centralized_full_state", "profile": "full_state",
         "global_mitigation_slots": 2, "controller": "central_technology_transition_top2"},
        {**base, "kind": "centralized_full_state", "profile": "full_state",
         "global_mitigation_slots": 4, "controller": "central_technology_transition_all4"},
        {**base, "kind": "independent_decentralized", "profile": "local_plus_global_pollution",
         "global_mitigation_slots": 4, "controller": "independent_technology_transition"},
    ]


def state_summary(record):
    regions = record["regions"]
    return {
        "CO2": regions[0]["CO2"],
        "mean_EDI": sum(region["EDI"] for region in regions) / 4,
        "minimum_EDI": min(region["EDI"] for region in regions),
        "mean_currency": sum(region["currency"] for region in regions) / 4,
        "mean_PM2.5": sum(region["PM2.5"] for region in regions) / 4,
        "mean_Nitrate-N": sum(region["Nitrate-N"] for region in regions) / 4,
        "mean_Lead": sum(region["Lead"] for region in regions) / 4,
        "maximum_regional_risk": max(region["regional_risk"] for region in regions),
        "global_risk": regions[0]["global_risk"],
    }


def run_episode(scenario, spec, seed):
    environment = make_environment(scenario)
    observations = environment.reset(seed)
    environment.feasibility_initial_edi = [observation["EDI"] for observation in observations]
    from study_3_pollutant_dynamics.experiments.feasibility_search import initial_record
    trace = [initial_record(observations)]
    while True:
        masks = environment.get_action_masks()
        actions, decisions = choose_actions(environment, observations, masks, spec)
        next_observations, terminated, truncated, info = environment.step(actions)
        row = annual_record(next_observations, info)
        row["decisions"] = decisions
        trace.append(row)
        observations = next_observations
        if terminated or truncated:
            break
    summary, criteria = evaluate_criteria(trace, environment.feasibility_initial_edi)
    summary["minimum_EDI_by_region"] = [
        min(record["regions"][region]["EDI"] for record in trace) for region in range(4)]
    summary["final_EDI_by_region"] = [trace[-1]["regions"][region]["EDI"] for region in range(4)]
    return summary, criteria, trace


def baseline_episodes():
    if not BASELINE_RUN.is_dir():
        raise FileNotFoundError(f"Initial feasibility result folder not found: {BASELINE_RUN}")
    episodes = {}
    with (BASELINE_RUN / "episode_summaries.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if (float(row["local_risk_trigger"]) != LOCAL_RISK_TRIGGER
                    or float(row["co2_trigger_ppm"]) != CO2_TRIGGER_PPM
                    or float(row["edi_target_multiplier"]) != EDI_TARGET_MULTIPLIER):
                continue
            kind, profile = row["kind"], row["profile"]
            if kind == "centralized_full_state" or (
                    kind == "independent_decentralized" and profile == "local_plus_global_pollution"):
                key = (row["scenario"], int(row["seed"]), kind, profile)
                episodes[key] = {"summary": row, "trajectory": {}}

    with (BASELINE_RUN / "pollutant_economic_trajectories.csv").open(
            newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if (float(row["local_risk_trigger"]) != LOCAL_RISK_TRIGGER
                    or float(row["co2_trigger_ppm"]) != CO2_TRIGGER_PPM
                    or float(row["edi_target_multiplier"]) != EDI_TARGET_MULTIPLIER):
                continue
            key = (row["scenario"], int(row["seed"]), row["kind"], row["profile"])
            if key not in episodes:
                continue
            year = int(row["year"])
            if year not in episodes[key]["trajectory"]:
                episodes[key]["trajectory"][year] = {"regions": [None] * 4}
            episodes[key]["trajectory"][year]["regions"][int(row["region"])] = {
                "CO2": float(row["CO2_ppm"]), "EDI": float(row["EDI"]),
                "currency": float(row["currency"]), "PM2.5": float(row["PM2.5_ug_m3"]),
                "Nitrate-N": float(row["Nitrate_N_mg_L"]), "Lead": float(row["Lead_mg_kg"]),
                "regional_risk": float(row["regional_risk"]), "global_risk": float(row["global_risk"]),
            }
    return episodes


def write_dict_rows(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=False)
    scenarios = scenario_specs()
    specs = transition_specs()
    baseline = baseline_episodes()
    metadata = {
        "purpose": "Targeted deterministic low-carbon sector-transition feasibility screen",
        "environment_equations_modified": False, "rl_training": False,
        "horizon_years": HORIZON, "scenarios": scenarios,
        "evaluation_seeds": list(EVALUATION_SEEDS), "controllers": specs,
        "baseline_results": str(BASELINE_RUN),
        "criteria": {"pollutant_limits": POLLUTANT_LIMITS,
                     "settling_years": SETTLING_YEARS,
                     "edi_floors": (0.50, 0.75, 1.00),
                     "trend_window": (TREND_START_YEAR, TREND_END_YEAR),
                     "trend_tolerance": TREND_TOLERANCE},
        "limitations": ["Technology emission intensities are synthetic source proxies.",
                        "The three controllers are fixed rules, not an exhaustive centralized search.",
                        "Baseline comparisons reuse the initial grid's saved trajectories."],
    }
    (OUTPUT / "settings.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    episode_rows, criterion_rows, trajectory_rows = [], [], []
    state_index = {}
    for scenario in scenarios:
        for spec in specs:
            for seed in EVALUATION_SEEDS:
                summary, criteria, trace = run_episode(scenario, spec, seed)
                base = {"scenario": scenario["scenario"], "seed": seed, **spec, **summary}
                episode_rows.append({key: json.dumps(value) if isinstance(value, (dict, list)) else value
                                     for key, value in base.items()})
                for criterion in criteria:
                    criterion_rows.append({"scenario": scenario["scenario"], "seed": seed,
                                           **spec, **criterion})
                episode_key = (scenario["scenario"], seed, spec["controller"])
                state_index[episode_key] = {record["year"]: state_summary(record) for record in trace}
                for record in trace:
                    for region, values in enumerate(record["regions"]):
                        trajectory_rows.append({
                            "scenario": scenario["scenario"], "seed": seed,
                            "controller": spec["controller"], "kind": spec["kind"],
                            "profile": spec["profile"], "year": record["year"], "region": region,
                            "PM2.5_ug_m3": values["PM2.5"], "CO2_ppm": values["CO2"],
                            "Nitrate_N_mg_L": values["Nitrate-N"], "Lead_mg_kg": values["Lead"],
                            "regional_risk": values["regional_risk"], "global_risk": values["global_risk"],
                            "EDI": values["EDI"], "currency": values["currency"],
                            "regional_collapse": record["regional_collapse"][region],
                            "global_collapse": record["global_collapse"],
                            "catastrophe": record["catastrophe"], "action": record["actions"][region],
                        })
    write_dict_rows(OUTPUT / "episode_summaries.csv", episode_rows)
    write_dict_rows(OUTPUT / "criterion_results.csv", criterion_rows)
    write_dict_rows(OUTPUT / "pollutant_economic_trajectories.csv", trajectory_rows)

    pair_rows = []
    for scenario in scenarios:
        for seed in EVALUATION_SEEDS:
            new_specs = {spec["controller"]: spec for spec in specs}
            candidates = ["central_technology_transition_top2",
                          "central_technology_transition_all4",
                          "independent_technology_transition"]
            baseline_targets = [
                ("baseline_central_threshold_rule", "centralized_full_state", "full_state"),
                ("baseline_independent_shared_global", "independent_decentralized",
                 "local_plus_global_pollution"),
            ]
            for candidate_name in candidates:
                candidate_spec = new_specs[candidate_name]
                candidate_key = (scenario["scenario"], seed, candidate_name)
                candidate_episode = next(row for row in episode_rows
                                         if row["scenario"] == scenario["scenario"]
                                         and int(row["seed"]) == seed
                                         and row["controller"] == candidate_name)
                candidate_horizon = int(candidate_episode["years_observed"])
                comparators = [(name, kind, profile, None) for name, kind, profile in baseline_targets]
                if candidate_name != "independent_technology_transition":
                    comparators.append(("independent_technology_transition", None, None,
                                        "independent_technology_transition"))
                for comparison_name, base_kind, base_profile, tech_controller in comparators:
                    if tech_controller is not None:
                        comparison_key = (scenario["scenario"], seed, tech_controller)
                        comparison_episode = next(row for row in episode_rows
                                                  if row["scenario"] == scenario["scenario"]
                                                  and int(row["seed"]) == seed
                                                  and row["controller"] == tech_controller)
                        comparison_horizon = int(comparison_episode["years_observed"])
                        comparison_states = state_index[comparison_key]
                    else:
                        base_key = (scenario["scenario"], seed, base_kind, base_profile)
                        baseline_episode = baseline[base_key]
                        comparison_horizon = int(baseline_episode["summary"]["years_observed"])
                        comparison_states = {year: state_summary(record)
                                             for year, record in baseline_episode["trajectory"].items()}
                    common_year = min(candidate_horizon, comparison_horizon)
                    left = state_index[candidate_key][common_year]
                    right = comparison_states[common_year]
                    pair_rows.append({
                        "scenario": scenario["scenario"], "seed": seed,
                        "candidate_controller": candidate_name,
                        "comparison_controller": comparison_name,
                        "candidate_survival_years": candidate_horizon,
                        "comparison_survival_years": comparison_horizon,
                        "survival_difference_years": candidate_horizon - comparison_horizon,
                        "common_comparison_year": common_year,
                        "common_year_mean_EDI_difference": left["mean_EDI"] - right["mean_EDI"],
                        "common_year_CO2_difference_ppm": left["CO2"] - right["CO2"],
                        "common_year_mean_PM25_difference": left["mean_PM2.5"] - right["mean_PM2.5"],
                        "common_year_mean_nitrate_difference": left["mean_Nitrate-N"] - right["mean_Nitrate-N"],
                        "common_year_mean_lead_difference": left["mean_Lead"] - right["mean_Lead"],
                        "common_year_global_risk_difference": left["global_risk"] - right["global_risk"],
                        "common_year_mean_currency_difference": left["mean_currency"] - right["mean_currency"],
                    })
    write_dict_rows(OUTPUT / "matched_comparisons.csv", pair_rows)
    print(f"Wrote targeted transition-screen results to {OUTPUT}")


if __name__ == "__main__":
    main()

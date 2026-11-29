"""Checkpoint-only robustness evaluation across CO2, initial-state, and disaster shifts."""
from __future__ import annotations

import csv
import json
import statistics
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

from study_3_pollutant_dynamics.integrated_environment_v2 import ACTION_NAMES_V2
from study_3_pollutant_dynamics.marl_controlled_learning_experiment import baseline_action
from study_3_pollutant_dynamics.marl_financial_assistance_ablation import (
    ALGORITHMS, FORMULATION, FOLLOWUP_RESULTS, INITIAL_RESULTS, load_enabled_agents,
)
from study_3_pollutant_dynamics.marl_reward_scale_learning_experiment import EVAL_SEEDS, SEEDS
from study_3_pollutant_dynamics.catastrophes import HAZARDS
from study_3_pollutant_dynamics.run_training import _make_environment_v2

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "results" / f"marl_policy_robustness_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
REWARD_MODES = ("local", "global", "mixed")
EXTERNAL_CONDITIONS = ("favorable", "reference", "adverse", "extreme")
BASE_SETTINGS = {"episode_years": 40, "income_retention_fraction": 0.60,
                 "local_pollution_scenario": "reference"}
REGIONS = ("Northeast", "Midwest", "South", "West")
TRAIN_SEEDS = tuple(SEEDS)
EVALUATION_SEEDS = tuple(EVAL_SEEDS)
DETERMINISTIC_BASELINES = ("maintain", "development_only", "prevention_only", "cleanup_only",
                           "balanced_mitigation", "threshold_based")
INITIAL_STATES = {
    "baseline": {"local_pollutant_multiplier": 1.0, "initial_co2_ppm": None, "currency_multiplier": 1.0},
    "lower_pollution": {"local_pollutant_multiplier": 0.75, "initial_co2_ppm": 400.0, "currency_multiplier": 1.0},
    "higher_pollution": {"local_pollutant_multiplier": 1.25, "initial_co2_ppm": 500.0, "currency_multiplier": 1.0},
    "lower_currency": {"local_pollutant_multiplier": 1.0, "initial_co2_ppm": None, "currency_multiplier": 0.5},
    "higher_currency": {"local_pollutant_multiplier": 1.0, "initial_co2_ppm": None, "currency_multiplier": 1.5},
}
FORCED_EVENT_REGION = {
    "Drought": "South", "Flood": "South", "Hurricane": "South", "Tornado": "South",
    "Wildfire": "West", "Winter storm": "Midwest", "Earthquake": "West",
    "Tsunami": "West", "Volcanic eruption": "West",
}
FORCED_EVENT_STEP = 5
FORCED_SEVERITIES = ("low", "high")


def write_rows(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def make_environment(co2_condition="adverse", initial_state="baseline"):
    initial = INITIAL_STATES[initial_state]
    settings = dict(BASE_SETTINGS, co2_external_condition=co2_condition)
    config, environment = _make_environment_v2("reference", settings)
    local_factor = float(initial["local_pollutant_multiplier"])
    if local_factor != 1.0:
        config.pm25["baseline_exposure_ug_m3"] = [value * local_factor
                                                   for value in config.pm25["baseline_exposure_ug_m3"]]
        config.nitrate["initial_stock_kg_n"] = [value * local_factor
                                                 for value in config.nitrate["initial_stock_kg_n"]]
        config.lead["initial_stock_kg_pb"] = [value * local_factor
                                                for value in config.lead["initial_stock_kg_pb"]]
    if initial["initial_co2_ppm"] is not None:
        config.co2["initial_concentration_ppm"] = float(initial["initial_co2_ppm"])
    environment.starting_currency_multiplier = float(initial["currency_multiplier"])
    return environment


def scenario_list():
    scenarios = []
    for condition in EXTERNAL_CONDITIONS:
        scenarios.append({"scenario_family": "external_CO2", "scenario": condition,
                          "external_co2_condition": condition, "initial_state": "baseline", "forced_event": None})
    for name in INITIAL_STATES:
        scenarios.append({"scenario_family": "initial_state", "scenario": name,
                          "external_co2_condition": "adverse", "initial_state": name, "forced_event": None})
    for hazard in HAZARDS:
        for severity in FORCED_SEVERITIES:
            forced = {"step": FORCED_EVENT_STEP, "hazard": hazard,
                      "region": FORCED_EVENT_REGION[hazard], "severity": severity}
            scenarios.append({"scenario_family": "forced_catastrophe", "scenario": f"{hazard}_{severity}",
                              "external_co2_condition": "adverse", "initial_state": "baseline",
                              "forced_event": forced})
    return scenarios


def evaluate(environment, actions_at_state, seed, scenario, model_metadata, retain_trajectory=True):
    observations = environment.reset(seed, forced_catastrophe=scenario["forced_event"])
    done, years, collapse_year = False, 0, None
    regional_collapse_years = [None] * len(REGIONS)
    trajectories, actions_by_region = [], [Counter() for _ in REGIONS]
    sustain_years = 0
    while not done:
        masks = environment.get_action_masks()
        actions = actions_at_state(observations, masks)
        next_observations, terminated, truncated, info = environment.step(actions)
        done = terminated or truncated
        years = int(info["step"])
        if collapse_year is None and bool(info["global_collapse"]["collapsed"]):
            collapse_year = years
        for region in range(len(REGIONS)):
            if regional_collapse_years[region] is None and bool(info["regional_collapse"][region]["collapsed"]):
                regional_collapse_years[region] = years
            actions_by_region[region][actions[region]] += 1
            if retain_trajectory:
                economy = info["regional_economy"][region]
                trajectories.append({**model_metadata, **scenario, "evaluation_seed": seed,
                    "year": years, "region": REGIONS[region], "action": actions[region],
                    "EDI": economy["EDI"], "currency": economy["currency"],
                    "development_spending": economy["development_cost"],
                    "mitigation_spending": economy["investment_cost"],
                    "regional_risk": info["regional_risk"][region], "global_risk": info["global_risk"],
                    "PM2.5_ug_m3": info["stocks"]["PM2.5"][region], "CO2_ppm": info["stocks"]["CO2"],
                    "nitrate_mg_N_L": 1000 * info["stocks"]["Nitrate-N"][region] / environment.config.nitrate["water_volume_m3"],
                    "lead_total_kg": info["stocks"]["Lead"][region],
                    "regional_collapsed": bool(info["regional_collapse"][region]["collapsed"]),
                    "global_collapsed": bool(info["global_collapse"]["collapsed"]),
                    "catastrophe": info.get("catastrophe"),
                })
        sustain_years += int(info["global_risk"] < 0.65
                             and all(risk < 0.75 for risk in info["regional_risk"])
                             and not any(row["collapsed"] for row in info["regional_collapse"]))
        observations = next_observations

    final_year_rows = [row for row in trajectories if row["year"] == years] if retain_trajectory else []
    if retain_trajectory:
        edis = [row["EDI"] for row in final_year_rows]
        currencies = [row["currency"] for row in final_year_rows]
    else:
        edis = [row["EDI"] for row in info["regional_economy"]]
        currencies = [row["currency"] for row in info["regional_economy"]]
    actions = [name for counter in actions_by_region for name, count in counter.items() for _ in range(count)]
    catastrophe = environment.event_plan
    summary = {**model_metadata, **scenario, "evaluation_seed": seed,
        "requested_horizon_years": environment.config.episode_steps, "years_observed": years,
        "global_collapsed": bool(info["global_collapse"]["collapsed"]), "global_collapse_year": collapse_year,
        "regional_collapse_count": sum(value is not None for value in regional_collapse_years),
        "regional_collapse_year_by_region": json.dumps(regional_collapse_years),
        "regional_collapse_before_global": any(value is not None and (collapse_year is None or value < collapse_year)
                                                for value in regional_collapse_years),
        "final_mean_EDI": statistics.mean(edis), "final_min_EDI": min(edis), "final_EDI_gini": gini(edis),
        "final_mean_currency": statistics.mean(currencies), "final_currency_gini": gini(currencies),
        "final_global_risk": info["global_risk"],
        "peak_global_risk": max(row["global_risk"] for row in trajectories) if retain_trajectory else info["global_risk"],
        "peak_CO2_ppm": max(row["CO2_ppm"] for row in trajectories) if retain_trajectory else info["stocks"]["CO2"],
        "sustainable_state_coverage": sustain_years / max(1, years),
        "mitigation_action_fraction": sum(count for counter in actions_by_region for action, count in counter.items()
                                          if action.startswith("mitigate_")) / (4 * years),
        "development_action_fraction": sum(count for counter in actions_by_region for action, count in counter.items()
                                            if action.startswith("develop_")) / (4 * years),
        "assistance_action_fraction": sum(count for counter in actions_by_region for action, count in counter.items()
                                           if action.startswith("assist_")) / (4 * years),
        "preparedness_action_fraction": sum(count for counter in actions_by_region for action, count in counter.items()
                                             if action.startswith("prepare_")) / (4 * years),
        "development_spending_total": sum(row["development_spending"] for row in trajectories) if retain_trajectory else None,
        "mitigation_spending_total": sum(row["mitigation_spending"] for row in trajectories) if retain_trajectory else None,
        "action_counts_by_region": json.dumps([dict(counter) for counter in actions_by_region], sort_keys=True),
        "catastrophe_triggered": bool(catastrophe["triggered"]),
        "catastrophe_hazard": catastrophe["hazard"], "catastrophe_severity": catastrophe["severity"],
        "catastrophe_region": json.dumps(list(catastrophe["regions"])), "catastrophe_step": catastrophe["step"],
    }
    return summary, trajectories


def gini(values):
    x = np.sort(np.maximum(np.asarray(values, dtype=float), 0))
    if not len(x) or x.sum() == 0:
        return 0.0
    n = len(x)
    return float(2 * np.dot(np.arange(1, n + 1), x) / (n * x.sum()) - (n + 1) / n)


def main():
    import torch
    torch.set_num_threads(1)
    OUTPUT.mkdir(parents=True, exist_ok=False)
    scenarios = scenario_list()
    deterministic_scenario_count = sum(s["scenario_family"] != "forced_catastrophe" for s in scenarios)
    settings = {
        "objective": "Checkpoint-only robustness evaluation; no training and no dynamic parameter tuning.",
        "environment_dynamics_modified": False, "agents_retrained": False,
        "training_checkpoint_conditions": "frozen adverse synthetic external CO2; local reference; normalized_p95; original observation/action/reward setup",
        "checkpoint_sources": {"IPPO_global": str(INITIAL_RESULTS), "remaining": str(FOLLOWUP_RESULTS)},
        "algorithms": list(ALGORITHMS), "reward_modes": list(REWARD_MODES),
        "formulation": FORMULATION, "training_seeds": list(TRAIN_SEEDS),
        "held_out_evaluation_seeds": list(EVALUATION_SEEDS), "horizon_years": 40,
        "external_co2_conditions": list(EXTERNAL_CONDITIONS),
        "initial_state_stress_tests": INITIAL_STATES,
        "forced_catastrophe_stress_tests": {"hazards": list(HAZARDS), "severities": list(FORCED_SEVERITIES),
             "year": FORCED_EVENT_STEP, "region_by_hazard": FORCED_EVENT_REGION,
             "classification": "controlled synthetic stress tests, not calibrated catastrophe forecasts"},
        "baseline_policies": list(DETERMINISTIC_BASELINES),
        "observation_and_action_spaces": "Unchanged checkpoint-compatible 18 numerical features and original action index set with normal feasibility masks.",
        "scenario_count": len(scenarios), "learned_scenario_count": len(scenarios),
        "deterministic_baseline_scenario_count": deterministic_scenario_count,
        "evaluation_episode_count_learned": len(ALGORITHMS)*len(REWARD_MODES)*len(TRAIN_SEEDS)*len(scenarios)*len(EVALUATION_SEEDS),
        "evaluation_episode_count_deterministic": len(DETERMINISTIC_BASELINES)*deterministic_scenario_count*len(EVALUATION_SEEDS),
    }
    (OUTPUT / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    summaries, trajectories, baseline_rows = [], [], []
    for algorithm in ALGORITHMS:
        for mode in REWARD_MODES:
            for train_seed in TRAIN_SEEDS:
                base_env = make_environment("adverse", "baseline")
                agents = load_enabled_agents(algorithm, mode, train_seed, base_env)
                for scenario in scenarios:
                    environment = make_environment(scenario["external_co2_condition"], scenario["initial_state"])
                    if algorithm == "mappo":
                        def policy(observations, masks, agent=agents[0], env=environment):
                            return [ACTION_NAMES_V2[index] for index in agent.select_actions(
                                [env.encode_agent_observation(value) for value in observations], masks, deterministic=True)]
                    else:
                        def policy(observations, masks, local_agents=agents):
                            return [ACTION_NAMES_V2[agent.select_action(observations[i], deterministic=True,
                                      valid_actions=masks[i])] for i, agent in enumerate(local_agents)]
                    model = {"algorithm": algorithm, "reward_mode": mode, "formulation": FORMULATION,
                             "training_seed": train_seed, "policy_kind": "learned"}
                    for eval_seed in EVALUATION_SEEDS:
                        summary, trace = evaluate(environment, policy, eval_seed, scenario, model)
                        summaries.append(summary); trajectories.extend(trace)
                print(f"Evaluated saved {algorithm}/{mode} seed {train_seed}", flush=True)
                write_rows(OUTPUT / "learned_evaluation_summary.csv", summaries)
                write_rows(OUTPUT / "learned_trajectories.csv", trajectories)
    # Run deterministic policies over the same external-condition and initial-state grid.
    deterministic_scenarios = [s for s in scenarios if s["scenario_family"] != "forced_catastrophe"]
    # Forced disasters are evaluated separately for manageable output and because the baseline
    # policies are included only as common comparators for scenario shifts, not learned variants.
    for policy_name in DETERMINISTIC_BASELINES:
        for scenario in deterministic_scenarios:
            environment = make_environment(scenario["external_co2_condition"], scenario["initial_state"])
            def baseline_policy(observations, masks, name=policy_name):
                return [baseline_action(name, observations[i], masks[i]) for i in range(4)]
            for eval_seed in EVALUATION_SEEDS:
                summary, _ = evaluate(environment, baseline_policy, eval_seed, scenario,
                    {"algorithm": "deterministic", "reward_mode": "none", "formulation": "none",
                     "training_seed": "none", "policy_kind": policy_name}, retain_trajectory=False)
                baseline_rows.append(summary)
        write_rows(OUTPUT / "deterministic_baseline_summary.csv", baseline_rows)
        print(f"Evaluated deterministic baseline {policy_name}", flush=True)
    print(f"Saved policy robustness evaluation to {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()

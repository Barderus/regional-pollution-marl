"""Bounded cross-entropy search over centralized feedback-rule parameters.

This deterministic controller optimizer searches continuous trigger/sector
targets and discrete mitigation/sector choices. It is not RL and it does not
modify the environment. The complete search budget and held-out evaluation
are written to a new results folder.

"""
from __future__ import annotations

import csv
import json
import math
import random
from datetime import datetime
from pathlib import Path

from study_3_pollutant_dynamics.experiments import centralized_feedback_search as feedback
from study_3_pollutant_dynamics.experiments import feasibility_search as base


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / f"centralized_feedback_cem_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
DISCOVERY_SEED = 100011
VALIDATION_SEEDS = (100023, 100037)
SEARCH_SEED = 314159
POPULATION_SIZE = 48
ELITE_COUNT = 8
GENERATIONS = 5
VALIDATION_CANDIDATE_COUNT = 8
PRIMARY_TIER = "Critical"
PRIMARY_SETTLING_YEARS = 40
PRIMARY_EDI_FLOOR = 0.50
CONTINUOUS_BOUNDS = {
    "local_risk_trigger": (0.25, 0.95),
    "co2_trigger_ppm": (425.0, 900.0),
    "sector_target_share": (0.20, 1.00),
    "mitigation_slots": (1.0, 4.0),
}
DISCRETE_VALUES = {
    "sector": ("Technology", "Services"),
    "mitigation_action": ("mitigate_prevention", "mitigate_balanced", "mitigate_cleanup"),
}


def draw_candidate(rng, means, deviations, probabilities, candidate_id):
    values = {}
    for name, (lower, upper) in CONTINUOUS_BOUNDS.items():
        values[name] = min(upper, max(lower, rng.gauss(means[name], deviations[name])))
    values["mitigation_slots"] = min(4, max(1, int(round(values["mitigation_slots"]))))
    for name, options in DISCRETE_VALUES.items():
        values[name] = rng.choices(options, weights=probabilities[name], k=1)[0]
    values.update({"kind": "centralized_full_state", "profile": "full_state",
                   "candidate_id": candidate_id})
    return values


def episode_components(criteria, summary):
    target = next(row for row in criteria
                  if row["pollution_tier"] == PRIMARY_TIER
                  and row["settling_years"] == PRIMARY_SETTLING_YEARS
                  and row["edi_floor_fraction"] == PRIMARY_EDI_FLOOR)
    limits = base.POLLUTANT_LIMITS[PRIMARY_TIER]
    ratios = [summary["final_CO2_ppm"] / limits["CO2"]]
    for pollutant in ("PM2.5", "Nitrate-N", "Lead"):
        ratios.extend(value / limits[pollutant]
                      for value in summary["final_pollutants"][pollutant])
    exceedance = sum(max(0.0, value - 1.0) for value in ratios)
    trend_penalty = sum(max(0.0, slope or 0.0) / limits[pollutant]
                        for pollutant, slopes in summary["final20_pollutant_slopes"].items()
                        for slope in slopes)
    edi_fraction = min(value / initial for value, initial in zip(
        summary["minimum_EDI_by_region"], (70.0, 60.0, 55.0, 75.0)))
    components = (int(target["joint_finite_horizon_pass"]),
                  int(summary["reached_200_years"]),
                  float(summary["years_observed"]), -exceedance, -trend_penalty, edi_fraction)
    scalar = (components[0] * 1_000_000 + components[1] * 100_000
              + components[2] * 100 + components[3] * 1000
              + components[4] * 100 + components[5] * 10)
    return components, scalar


def serialize(row):
    return {key: json.dumps(value) if isinstance(value, (dict, list, tuple)) else value
            for key, value in row.items()}


def write_rows(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def update_distribution(elites):
    means, deviations = {}, {}
    for name in CONTINUOUS_BOUNDS:
        vals = [candidate[name] for candidate in elites]
        mean = sum(vals) / len(vals)
        variance = sum((value - mean) ** 2 for value in vals) / len(vals)
        lower, upper = CONTINUOUS_BOUNDS[name]
        means[name] = mean
        deviations[name] = max((upper - lower) * 0.025, math.sqrt(variance))
    probabilities = {}
    for name, options in DISCRETE_VALUES.items():
        counts = {option: 1.0 for option in options}
        for candidate in elites:
            counts[candidate[name]] += 1.0
        total = sum(counts.values())
        probabilities[name] = [counts[option] / total for option in options]
    return means, deviations, probabilities


def main():
    OUTPUT.mkdir(parents=True, exist_ok=False)
    rng = random.Random(SEARCH_SEED)
    scenarios = base.scenario_specs()
    means = {"local_risk_trigger": 0.65, "co2_trigger_ppm": 650.0,
             "sector_target_share": 0.70, "mitigation_slots": 2.5}
    deviations = {"local_risk_trigger": 0.15, "co2_trigger_ppm": 100.0,
                  "sector_target_share": 0.20, "mitigation_slots": 0.9}
    probabilities = {name: [1.0 / len(options)] * len(options)
                     for name, options in DISCRETE_VALUES.items()}
    metadata = {
        "purpose": "Cross-entropy optimization over full-state centralized feedback-rule parameters",
        "environment_equations_modified": False, "rl_training": False,
        "optimizer": "cross-entropy method; population 48, 8 elites, 5 generations",
        "total_discovery_candidates": POPULATION_SIZE * GENERATIONS,
        "discovery_episodes": POPULATION_SIZE * GENERATIONS * len(scenarios),
        "discovery_seed": DISCOVERY_SEED,
        "held_out_validation_seeds": list(VALIDATION_SEEDS),
        "validation_candidate_count": VALIDATION_CANDIDATE_COUNT,
        "scenarios": scenarios, "horizon_years": base.HORIZON,
        "primary_criterion": {"pollution_tier": PRIMARY_TIER,
                              "settling_years": PRIMARY_SETTLING_YEARS,
                              "edi_floor_fraction": PRIMARY_EDI_FLOOR},
        "continuous_bounds": CONTINUOUS_BOUNDS,
        "discrete_choices": DISCRETE_VALUES,
        "limitations": [
            "The optimizer searches only the listed parameterized feedback-policy class, not arbitrary joint actions.",
            "Candidate selection uses one discovery seed; eight selected candidates are checked on two held-out seeds.",
            "The scalar ranking prioritizes joint pass, then horizon survival and years survived, then normalized outcomes.",
            "No result from this bounded optimizer proves general finite-horizon infeasibility."],
    }
    (OUTPUT / "settings.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    candidates, discovery_rows = [], []
    for generation in range(1, GENERATIONS + 1):
        generation_candidates = [draw_candidate(
            rng, means, deviations, probabilities, f"G{generation:02d}C{index:03d}")
            for index in range(1, POPULATION_SIZE + 1)]
        for candidate in generation_candidates:
            per_scenario = []
            for scenario in scenarios:
                summary, criteria, _ = feedback.run_episode(scenario, candidate, DISCOVERY_SEED)
                components, scalar = episode_components(criteria, summary)
                per_scenario.append((components, scalar))
                discovery_rows.append(serialize({"generation": generation,
                                                 "scenario": scenario["scenario"],
                                                 "seed": DISCOVERY_SEED, **candidate, **summary,
                                                 "episode_score_components": components,
                                                 "episode_scalar_score": scalar}))
            aggregate = tuple(sum(values[0][i] for values in per_scenario) / len(per_scenario)
                              for i in range(len(per_scenario[0][0])))
            candidate["aggregate_score_components"] = aggregate
            candidate["aggregate_scalar_score"] = sum(value[1] for value in per_scenario) / len(per_scenario)
            candidates.append(candidate)
        elites = sorted(generation_candidates,
                        key=lambda item: (item["aggregate_scalar_score"], item["candidate_id"]),
                        reverse=True)[:ELITE_COUNT]
        means, deviations, probabilities = update_distribution(elites)
    write_rows(OUTPUT / "discovery_episodes.csv", discovery_rows)

    ranked = sorted(candidates,
                    key=lambda item: (item["aggregate_scalar_score"], item["candidate_id"]),
                    reverse=True)
    write_rows(OUTPUT / "candidate_ranking.csv", [
        serialize({"rank": rank, **candidate,
                   "selected_for_validation": rank <= VALIDATION_CANDIDATE_COUNT})
        for rank, candidate in enumerate(ranked, 1)])

    episode_rows, criterion_rows, trajectory_rows = [], [], []
    for candidate in ranked[:VALIDATION_CANDIDATE_COUNT]:
        for scenario in scenarios:
            for seed in VALIDATION_SEEDS:
                summary, criteria, trace = feedback.run_episode(scenario, candidate, seed)
                episode_rows.append(serialize({"scenario": scenario["scenario"], "seed": seed,
                                               **candidate, **summary}))
                for criterion in criteria:
                    criterion_rows.append({"scenario": scenario["scenario"], "seed": seed,
                                           **candidate, **criterion})
                for record in trace:
                    for region, values in enumerate(record["regions"]):
                        trajectory_rows.append({"scenario": scenario["scenario"], "seed": seed,
                                                "candidate_id": candidate["candidate_id"],
                                                "year": record["year"], "region": region,
                                                "PM2.5_ug_m3": values["PM2.5"],
                                                "CO2_ppm": values["CO2"],
                                                "Nitrate_N_mg_L": values["Nitrate-N"],
                                                "Lead_mg_kg": values["Lead"], "EDI": values["EDI"],
                                                "currency": values["currency"],
                                                "regional_risk": values["regional_risk"],
                                                "global_risk": values["global_risk"],
                                                "regional_collapse": record["regional_collapse"][region],
                                                "global_collapse": record["global_collapse"],
                                                "catastrophe": record["catastrophe"],
                                                "action": record["actions"][region],
                                                "investment_cost": record["investment_costs"][region],
                                                "investment_type": record["investment_types"][region]})
    write_rows(OUTPUT / "validation_episodes.csv", episode_rows)
    write_rows(OUTPUT / "validation_criteria.csv", criterion_rows)
    write_rows(OUTPUT / "validation_trajectories.csv", trajectory_rows)
    print(f"Wrote centralized feedback CEM results to {OUTPUT}")


if __name__ == "__main__":
    main()

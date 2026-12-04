"""Bounded centralized search over scheduled mitigation and sector transitions.

Environment-only deterministic policy search; no RL training or environment
changes. Candidate policies alternate recurring mitigation purchases with
budgeted sector-development actions. A fixed-seed candidate sample is ranked
on one discovery seed, then top candidates are evaluated on two held-out seeds.

"""
from __future__ import annotations

import csv
import json
import random
from datetime import datetime
from pathlib import Path

from study_3_pollutant_dynamics.environment.integrated_v2 import ACTION_NAMES_V2
from study_3_pollutant_dynamics.experiments import feasibility_search as base


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / f"centralized_schedule_search_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
DISCOVERY_SEED = 100011
VALIDATION_SEEDS = (100023, 100037)
SEARCH_SEED = 912407
CANDIDATE_SAMPLE_SIZE = 64
VALIDATION_CANDIDATE_COUNT = 6
PRIMARY_TIER = "Critical"
PRIMARY_SETTLING_YEARS = 40
PRIMARY_EDI_FLOOR = 0.50
MITIGATION_ACTIONS = ("mitigate_prevention", "mitigate_balanced", "mitigate_cleanup")


def candidate_pool():
    pool = []
    for sector in ("Technology", "Services"):
        for mitigation_action in MITIGATION_ACTIONS:
            for mitigation_interval in (5, 10):
                for mitigation_regions in (2, 4):
                    for development_interval in (5, 10):
                        for development_budget in (0, 5, 10):
                            pool.append({
                                "sector": sector,
                                "mitigation_action": mitigation_action,
                                "mitigation_interval": mitigation_interval,
                                "mitigation_regions": mitigation_regions,
                                "development_interval": development_interval,
                                "development_budget_per_region": development_budget,
                            })
    rng = random.Random(SEARCH_SEED)
    selected = rng.sample(pool, CANDIDATE_SAMPLE_SIZE)
    for index, spec in enumerate(selected, start=1):
        spec["candidate_id"] = f"S{index:03d}"
    return selected, len(pool)


def choose_actions(environment, observations, masks, spec, development_counts):
    year = environment.step_count + 1
    active = [bool(observation["active"]) for observation in observations]
    # Centralized full state ranks active regions by their current modelled CO2
    # source activity. This allocates scarce mitigation purchases to the
    # largest current sources when a candidate covers fewer than four regions.
    burden = []
    for region in range(4):
        edi_factor = ((1.0 + observations[region]["EDI"])
                      / (1.0 + environment.feasibility_initial_edi[region])) ** 0.8
        mix, _ = environment._sector_mix_factor(region, "CO2")
        reference = environment.config.co2["reference_emissions_gtco2_year"][region]
        burden.append(reference * edi_factor * mix if active[region] else -1.0)
    selected = set(sorted((region for region in range(4) if active[region]),
                          key=lambda region: burden[region], reverse=True)
                   [:int(spec["mitigation_regions"])])

    actions = []
    decisions = []
    for region, observation in enumerate(observations):
        if not active[region]:
            actions.append("maintain")
            decisions.append({"mitigation_needed": False, "mitigation_available": False,
                              "preferred_action_available": False,
                              "mitigation_block_reason": "inactive", "preferred_action": "maintain"})
            continue

        mitigation_due = ((year - 1) % int(spec["mitigation_interval"]) == 0
                          and region in selected
                          and masks[region][ACTION_NAMES_V2.index(spec["mitigation_action"])])
        development_due = (
            development_counts[region] < int(spec["development_budget_per_region"])
            and (year - 1 - region) % int(spec["development_interval"]) == 0
        )
        if mitigation_due:
            action = spec["mitigation_action"]
        elif development_due:
            preferred = "develop_" + spec["sector"]
            action = preferred if masks[region][ACTION_NAMES_V2.index(preferred)] else "maintain"
        else:
            action = "maintain"

        if action.startswith("develop_"):
            development_counts[region] += 1
        project_due = year >= environment.next_project_purchase_year[region]
        mitigation_available = any(
            masks[region][index] for index, name in enumerate(ACTION_NAMES_V2)
            if name.startswith("mitigate_"))
        block_reason = None
        if region in selected and (year - 1) % int(spec["mitigation_interval"]) == 0 and not mitigation_due:
            block_reason = "project_cooldown" if not project_due else "insufficient_currency"
        decisions.append({"mitigation_needed": region in selected and
                          (year - 1) % int(spec["mitigation_interval"]) == 0,
                          "mitigation_available": mitigation_available,
                          "preferred_action_available": mitigation_due,
                          "mitigation_block_reason": block_reason,
                          "preferred_action": spec["mitigation_action"] if region in selected else action})
        actions.append(action)
    return actions, decisions


def run_episode(scenario, spec, seed):
    environment = base.make_environment(scenario)
    observations = environment.reset(seed)
    environment.feasibility_initial_edi = [observation["EDI"] for observation in observations]
    development_counts = [0] * 4
    trace = [base.initial_record(observations)]
    while True:
        masks = environment.get_action_masks()
        actions, decisions = choose_actions(environment, observations, masks, spec, development_counts)
        next_observations, terminated, truncated, info = environment.step(actions)
        record = base.annual_record(next_observations, info)
        record["decisions"] = decisions
        trace.append(record)
        observations = next_observations
        if terminated or truncated:
            break
    summary, criteria = base.evaluate_criteria(trace, environment.feasibility_initial_edi)
    summary["development_actions_by_region"] = development_counts
    summary["minimum_EDI_by_region"] = [
        min(row["regions"][region]["EDI"] for row in trace) for region in range(4)]
    summary["final_EDI_by_region"] = [trace[-1]["regions"][region]["EDI"] for region in range(4)]
    return summary, criteria, trace


def score_episode(criteria, summary):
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
    trend_penalty = sum(
        max(0.0, slope or 0.0) / limits[pollutant]
        for pollutant, slopes in summary["final20_pollutant_slopes"].items()
        for slope in slopes)
    edi_fraction = min(value / initial for value, initial in zip(
        summary["minimum_EDI_by_region"], (70.0, 60.0, 55.0, 75.0)))
    return (int(target["joint_finite_horizon_pass"]),
            int(summary["reached_200_years"]),
            -exceedance, -trend_penalty, edi_fraction)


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


def main():
    OUTPUT.mkdir(parents=True, exist_ok=False)
    candidates, full_pool_size = candidate_pool()
    scenarios = base.scenario_specs()
    metadata = {
        "purpose": "Bounded centralized search over scheduled mitigation and sector transitions",
        "environment_equations_modified": False, "rl_training": False,
        "full_candidate_pool_size": full_pool_size,
        "candidate_sample_size": CANDIDATE_SAMPLE_SIZE,
        "validation_candidate_count": VALIDATION_CANDIDATE_COUNT,
        "search_seed": SEARCH_SEED, "discovery_seed": DISCOVERY_SEED,
        "held_out_validation_seeds": list(VALIDATION_SEEDS),
        "scenarios": scenarios, "horizon_years": base.HORIZON,
        "primary_selection_criterion": {
            "pollution_tier": PRIMARY_TIER, "settling_years": PRIMARY_SETTLING_YEARS,
            "edi_floor_fraction": PRIMARY_EDI_FLOOR,
            "ranking": ["joint pass", "horizon survival", "normalized final pollutant exceedance",
                        "normalized positive final-window pollutant trend", "minimum regional EDI fraction"]},
        "candidate_family": {
            "development_sector": ["Technology", "Services"],
            "mitigation_action": list(MITIGATION_ACTIONS),
            "mitigation_interval_years": [5, 10], "mitigation_regions_by_current_CO2_burden": [2, 4],
            "development_interval_years": [5, 10], "development_actions_per_region": [0, 5, 10]},
        "limitations": [
            "Fixed-seed sample of 64 policies from a 144-policy scheduled-rule family; not exhaustive.",
            "Candidate ranking uses one discovery seed; held-out evaluation uses two seeds.",
            "Policies are deterministic schedules, not optimal control or RL.",
            "Projects are selected centrally by modelled current CO2 source burden; this assumes full state access."],
    }
    (OUTPUT / "settings.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    discovery_rows, scores = [], {}
    for candidate in candidates:
        for scenario in scenarios:
            summary, criteria, _ = run_episode(scenario, candidate, DISCOVERY_SEED)
            score = score_episode(criteria, summary)
            scores[(candidate["candidate_id"], scenario["scenario"])] = score
            discovery_rows.append(serialize({"scenario": scenario["scenario"],
                                             "seed": DISCOVERY_SEED, **candidate,
                                             **summary, "selection_score": score}))
    write_rows(OUTPUT / "discovery_episodes.csv", discovery_rows)

    ranked = []
    for candidate in candidates:
        candidate_scores = [scores[(candidate["candidate_id"], scenario["scenario"])]
                            for scenario in scenarios]
        mean_score = tuple(sum(score[i] for score in candidate_scores) / len(candidate_scores)
                           for i in range(len(candidate_scores[0])))
        ranked.append((mean_score, candidate))
    ranked.sort(key=lambda row: (row[0], row[1]["candidate_id"]), reverse=True)
    ranking_rows = []
    for rank, (score, candidate) in enumerate(ranked, start=1):
        ranking_rows.append(serialize({"rank": rank, **candidate, "mean_selection_score": score,
                                       "selected_for_validation": rank <= VALIDATION_CANDIDATE_COUNT}))
    write_rows(OUTPUT / "candidate_ranking.csv", ranking_rows)
    selected = [row[1] for row in ranked[:VALIDATION_CANDIDATE_COUNT]]

    episodes, criteria_rows, trajectory_rows = [], [], []
    for candidate in selected:
        for scenario in scenarios:
            for seed in VALIDATION_SEEDS:
                summary, criteria, trace = run_episode(scenario, candidate, seed)
                episodes.append(serialize({"scenario": scenario["scenario"], "seed": seed,
                                           **candidate, **summary}))
                for criterion in criteria:
                    criteria_rows.append({"scenario": scenario["scenario"], "seed": seed,
                                          **candidate, **criterion})
                for record in trace:
                    for region, values in enumerate(record["regions"]):
                        trajectory_rows.append({
                            "scenario": scenario["scenario"], "seed": seed,
                            "candidate_id": candidate["candidate_id"], "year": record["year"],
                            "region": region, "PM2.5_ug_m3": values["PM2.5"],
                            "CO2_ppm": values["CO2"], "Nitrate_N_mg_L": values["Nitrate-N"],
                            "Lead_mg_kg": values["Lead"], "EDI": values["EDI"],
                            "currency": values["currency"], "regional_risk": values["regional_risk"],
                            "global_risk": values["global_risk"],
                            "regional_collapse": record["regional_collapse"][region],
                            "global_collapse": record["global_collapse"],
                            "catastrophe": record["catastrophe"], "action": record["actions"][region],
                            "investment_cost": record["investment_costs"][region],
                            "investment_type": record["investment_types"][region],
                        })
    write_rows(OUTPUT / "validation_episodes.csv", episodes)
    write_rows(OUTPUT / "validation_criteria.csv", criteria_rows)
    write_rows(OUTPUT / "validation_trajectories.csv", trajectory_rows)
    print(f"Wrote centralized scheduled-policy search results to {OUTPUT}")


if __name__ == "__main__":
    main()

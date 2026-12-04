"""Bounded full-state feedback search with mitigation and sector transitions.

Deterministic centralized controller search only. It leaves environment
equations/settings unchanged and does not train RL. When pressure is elevated,
the controller purchases mitigation when eligible; during cooldown it can
continue a selected sector transition instead of waiting idle.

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
OUTPUT = ROOT / "results" / f"centralized_feedback_search_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
DISCOVERY_SEED = 100011
VALIDATION_SEEDS = (100023, 100037)
SEARCH_SEED = 120713
CANDIDATE_SAMPLE_SIZE = 64
VALIDATION_CANDIDATE_COUNT = 6
PRIMARY_TIER = "Critical"
PRIMARY_SETTLING_YEARS = 40
PRIMARY_EDI_FLOOR = 0.50


def candidate_pool():
    pool = []
    for sector in ("Technology", "Services"):
        for mitigation_action in ("mitigate_prevention", "mitigate_balanced", "mitigate_cleanup"):
            for slots in (2, 4):
                for local_trigger in (0.45, 0.65, 0.85):
                    for co2_trigger in (None, 500.0, 560.0, 700.0):
                        for target_share in (0.30, 0.50, 0.80, 1.0):
                            pool.append({
                                "kind": "centralized_full_state", "profile": "full_state",
                                "sector": sector, "mitigation_action": mitigation_action,
                                "mitigation_slots": slots, "local_risk_trigger": local_trigger,
                                "co2_trigger_ppm": co2_trigger,
                                "sector_target_share": target_share,
                            })
    rng = random.Random(SEARCH_SEED)
    selected = rng.sample(pool, CANDIDATE_SAMPLE_SIZE)
    for index, spec in enumerate(selected, start=1):
        spec["candidate_id"] = f"F{index:03d}"
    return selected, len(pool)


def choose_actions(environment, observations, masks, spec, development_counts):
    active = [bool(observation["active"]) for observation in observations]
    global_pressure = (
        observations[0]["global_risk"] >= spec["local_risk_trigger"]
        or (spec["co2_trigger_ppm"] is not None
            and observations[0]["CO2_ppm"] >= spec["co2_trigger_ppm"])
    )
    local_pressure = [observation["regional_risk"] >= spec["local_risk_trigger"]
                      for observation in observations]

    burdens = []
    for region, observation in enumerate(observations):
        if not active[region]:
            burdens.append(-1.0)
            continue
        edi_factor = ((1.0 + observation["EDI"])
                      / (1.0 + environment.feasibility_initial_edi[region])) ** 0.8
        mix, _ = environment._sector_mix_factor(region, "CO2")
        ref = environment.config.co2["reference_emissions_gtco2_year"][region]
        burdens.append(ref * edi_factor * mix)

    priority = sorted((region for region in range(4) if active[region]),
                      key=lambda region: (local_pressure[region],
                                          observations[region]["regional_risk"],
                                          burdens[region]), reverse=True)
    selected = set(priority[:int(spec["mitigation_slots"])])
    actions, decisions = [], []
    for region, observation in enumerate(observations):
        if not active[region]:
            actions.append("maintain")
            decisions.append({"mitigation_needed": False, "mitigation_available": False,
                              "preferred_action_available": False,
                              "mitigation_block_reason": "inactive", "preferred_action": "maintain"})
            continue
        pressure = global_pressure or local_pressure[region]
        preferred_mitigation = pressure and region in selected
        due = environment.step_count + 1 >= environment.next_project_purchase_year[region]
        mitigation_available = masks[region][ACTION_NAMES_V2.index(spec["mitigation_action"])]
        if preferred_mitigation and due and mitigation_available:
            action = spec["mitigation_action"]
        elif environment.sector_shares[region][spec["sector"]] + 1e-12 < spec["sector_target_share"]:
            develop = "develop_" + spec["sector"]
            action = develop if masks[region][ACTION_NAMES_V2.index(develop)] else "maintain"
        else:
            action = "maintain"
        if action.startswith("develop_"):
            development_counts[region] += 1
        block_reason = None
        if preferred_mitigation and not (due and mitigation_available):
            block_reason = "project_cooldown" if not due else "insufficient_currency"
        decisions.append({"mitigation_needed": preferred_mitigation,
                          "mitigation_available": mitigation_available,
                          "preferred_action_available": due and mitigation_available,
                          "mitigation_block_reason": block_reason,
                          "preferred_action": spec["mitigation_action"] if preferred_mitigation else action})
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
        row = base.annual_record(next_observations, info)
        row["decisions"] = decisions
        trace.append(row)
        observations = next_observations
        if terminated or truncated:
            break
    summary, criteria = base.evaluate_criteria(trace, environment.feasibility_initial_edi)
    summary["development_actions_by_region"] = development_counts
    summary["minimum_EDI_by_region"] = [
        min(record["regions"][region]["EDI"] for record in trace) for region in range(4)]
    summary["final_EDI_by_region"] = [trace[-1]["regions"][region]["EDI"] for region in range(4)]
    return summary, criteria, trace


def score(criteria, summary):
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
                        for pollutant, values in summary["final20_pollutant_slopes"].items()
                        for slope in values)
    edi_fraction = min(value / initial for value, initial in zip(
        summary["minimum_EDI_by_region"], (70.0, 60.0, 55.0, 75.0)))
    return (int(target["joint_finite_horizon_pass"]),
            int(summary["reached_200_years"]), -exceedance, -trend_penalty, edi_fraction)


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
    candidates, pool_size = candidate_pool()
    scenarios = base.scenario_specs()
    metadata = {
        "purpose": "Bounded full-state feedback search with mitigation during pressure and sector transition during cooldown",
        "environment_equations_modified": False, "rl_training": False,
        "full_candidate_pool_size": pool_size, "candidate_sample_size": CANDIDATE_SAMPLE_SIZE,
        "validation_candidate_count": VALIDATION_CANDIDATE_COUNT,
        "search_seed": SEARCH_SEED, "discovery_seed": DISCOVERY_SEED,
        "held_out_validation_seeds": list(VALIDATION_SEEDS), "scenarios": scenarios,
        "horizon_years": base.HORIZON,
        "primary_selection_criterion": {"pollution_tier": PRIMARY_TIER,
                                         "settling_years": PRIMARY_SETTLING_YEARS,
                                         "edi_floor_fraction": PRIMARY_EDI_FLOOR},
        "candidate_family": {"sector": ["Technology", "Services"],
                             "mitigation_action": ["mitigate_prevention", "mitigate_balanced", "mitigate_cleanup"],
                             "mitigation_slots": [2, 4], "local_risk_trigger": [0.45, 0.65, 0.85],
                             "co2_trigger_ppm": [None, 500.0, 560.0, 700.0],
                             "sector_target_share": [0.3, 0.5, 0.8, 1.0]},
        "limitations": ["Fixed-seed sample of 64 policies from 576 feedback rules; not exhaustive.",
                        "One discovery seed is used for selection; two held-out seeds are limited replication.",
                        "Full-state deterministic heuristics do not establish optimality or MARL coordination.",
                        "Purchase affordability and action masks are enforced by the environment."],
    }
    (OUTPUT / "settings.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    discovery_rows, scores = [], {}
    for candidate in candidates:
        for scenario in scenarios:
            summary, criteria, _ = run_episode(scenario, candidate, DISCOVERY_SEED)
            candidate_score = score(criteria, summary)
            scores[(candidate["candidate_id"], scenario["scenario"])] = candidate_score
            discovery_rows.append(serialize({"scenario": scenario["scenario"],
                                             "seed": DISCOVERY_SEED, **candidate, **summary,
                                             "selection_score": candidate_score}))
    write_rows(OUTPUT / "discovery_episodes.csv", discovery_rows)

    ranked = []
    for candidate in candidates:
        values = [scores[(candidate["candidate_id"], scenario["scenario"])] for scenario in scenarios]
        average = tuple(sum(value[i] for value in values) / len(values)
                        for i in range(len(values[0])))
        ranked.append((average, candidate))
    ranked.sort(key=lambda row: (row[0], row[1]["candidate_id"]), reverse=True)
    write_rows(OUTPUT / "candidate_ranking.csv", [
        serialize({"rank": rank, **candidate, "mean_selection_score": average,
                   "selected_for_validation": rank <= VALIDATION_CANDIDATE_COUNT})
        for rank, (average, candidate) in enumerate(ranked, 1)])

    episodes, criteria_rows, trajectories = [], [], []
    for _, candidate in ranked[:VALIDATION_CANDIDATE_COUNT]:
        for scenario in scenarios:
            for seed in VALIDATION_SEEDS:
                summary, criteria, trace = run_episode(scenario, candidate, seed)
                episodes.append(serialize({"scenario": scenario["scenario"], "seed": seed,
                                           **candidate, **summary}))
                criteria_rows.extend({"scenario": scenario["scenario"], "seed": seed,
                                      **candidate, **row} for row in criteria)
                for record in trace:
                    for region, values in enumerate(record["regions"]):
                        trajectories.append({"scenario": scenario["scenario"], "seed": seed,
                                             "candidate_id": candidate["candidate_id"],
                                             "year": record["year"], "region": region,
                                             "PM2.5_ug_m3": values["PM2.5"], "CO2_ppm": values["CO2"],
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
    write_rows(OUTPUT / "validation_episodes.csv", episodes)
    write_rows(OUTPUT / "validation_criteria.csv", criteria_rows)
    write_rows(OUTPUT / "validation_trajectories.csv", trajectories)
    print(f"Wrote centralized feedback search results to {OUTPUT}")


if __name__ == "__main__":
    main()

"""Bounded criteria-aware search over deterministic centralized Study 3 rules.

This is an environment-only policy search, not RL training or an optimality
certificate. It searches a reproducible sample of a declared rule family on
one discovery seed, then evaluates the selected candidates on two held-out
seeds. Environment equations, parameters, and scenario definitions are
unchanged.

"""
from __future__ import annotations

import csv
import json
import random
from datetime import datetime
from pathlib import Path

from study_3_pollutant_dynamics.experiments import feasibility_search as base


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / f"centralized_policy_search_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
DISCOVERY_SEED = 100011
VALIDATION_SEEDS = (100023, 100037)
CANDIDATE_SAMPLE_SIZE = 48
VALIDATION_CANDIDATE_COUNT = 6
SEARCH_SEED = 730241
PRIMARY_TIER = "Critical"
PRIMARY_SETTLING_YEARS = 40
PRIMARY_EDI_FLOOR = 0.50


def candidate_pool():
    pool = []
    for sector in ("Technology", "Services", "Manufacturing"):
        for local_trigger in (0.45, 0.65, 0.85):
            for co2_trigger in (None, 500.0, 560.0, 700.0):
                for edi_multiplier in (1.0, 1.25, 1.50):
                    for slots in (1, 2, 4):
                        for mitigation_action in (
                                "mitigate_balanced", "mitigate_prevention", "mitigate_cleanup"):
                            pool.append({
                                "kind": "centralized_full_state", "profile": "full_state",
                                "development_sector": sector,
                                "local_risk_trigger": local_trigger,
                                "co2_trigger_ppm": co2_trigger,
                                "edi_target_multiplier": edi_multiplier,
                                "global_mitigation_slots": slots,
                                "mitigation_action": mitigation_action,
                            })
    rng = random.Random(SEARCH_SEED)
    selected = rng.sample(pool, CANDIDATE_SAMPLE_SIZE)
    for index, spec in enumerate(selected, start=1):
        spec["candidate_id"] = f"C{index:03d}"
    return selected, len(pool)


def score_episode(criteria, summary):
    """Rank policies lexicographically by the predeclared joint criterion."""
    target = next(row for row in criteria
                  if row["pollution_tier"] == PRIMARY_TIER
                  and row["settling_years"] == PRIMARY_SETTLING_YEARS
                  and row["edi_floor_fraction"] == PRIMARY_EDI_FLOOR)
    # First favor survival, then joint criterion components, then distance to
    # the critical ceilings. A score is a search heuristic, not a welfare value.
    survived = int(summary["reached_200_years"])
    joint = int(target["joint_finite_horizon_pass"])
    pollutants = summary["final_pollutants"]
    limits = base.POLLUTANT_LIMITS[PRIMARY_TIER]
    ratios = [summary["final_CO2_ppm"] / limits["CO2"]]
    for pollutant in ("PM2.5", "Nitrate-N", "Lead"):
        ratios.extend(value / limits[pollutant] for value in pollutants[pollutant])
    exceedance = sum(max(0.0, value - 1.0) for value in ratios)
    slopes = summary["final20_pollutant_slopes"]
    positive_trend = sum(max(0.0, value or 0.0) / limits[pollutant]
                         for pollutant, values in slopes.items() for value in values)
    min_edi_fraction = min(
        value / initial for value, initial in zip(
            summary["minimum_EDI_by_region"], (70.0, 60.0, 55.0, 75.0)))
    return (joint, survived, -exceedance, -positive_trend, min_edi_fraction)


def dump_rows(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def serialize_row(row):
    return {key: json.dumps(value) if isinstance(value, (dict, list, tuple)) else value
            for key, value in row.items()}


def main():
    OUTPUT.mkdir(parents=True, exist_ok=False)
    candidates, full_pool_size = candidate_pool()
    scenarios = base.scenario_specs()
    metadata = {
        "purpose": "Bounded criteria-aware search over deterministic centralized rule policies",
        "environment_equations_modified": False, "rl_training": False,
        "search_method": "fixed-seed uniform sample without replacement from a declared Cartesian rule family",
        "full_candidate_pool_size": full_pool_size,
        "candidate_sample_size": CANDIDATE_SAMPLE_SIZE,
        "validation_candidate_count": VALIDATION_CANDIDATE_COUNT,
        "search_seed": SEARCH_SEED, "discovery_seed": DISCOVERY_SEED,
        "held_out_validation_seeds": list(VALIDATION_SEEDS),
        "scenarios": scenarios, "horizon_years": base.HORIZON,
        "primary_selection_criterion": {
            "pollution_tier": PRIMARY_TIER,
            "settling_years": PRIMARY_SETTLING_YEARS,
            "edi_floor_fraction": PRIMARY_EDI_FLOOR,
            "ranking": ["joint pass", "survival to horizon", "normalized final pollutant exceedance",
                        "normalized positive pollutant trend", "minimum regional EDI fraction"]},
        "candidate_family": {
            "development_sector": ["Technology", "Services", "Manufacturing"],
            "local_risk_trigger": [0.45, 0.65, 0.85],
            "co2_trigger_ppm": [None, 500.0, 560.0, 700.0],
            "edi_target_multiplier": [1.0, 1.25, 1.5],
            "global_mitigation_slots": [1, 2, 4],
            "mitigation_action": ["mitigate_balanced", "mitigate_prevention", "mitigate_cleanup"]},
        "criteria": {"pollutant_limits": base.POLLUTANT_LIMITS,
                     "settling_years": base.SETTLING_YEARS, "edi_floors": base.EDI_FLOORS,
                     "trend_window": [base.TREND_START_YEAR, base.TREND_END_YEAR],
                     "trend_tolerance": base.TREND_TOLERANCE},
        "limitations": [
            "Search is a 48-candidate sample, not exhaustive over the 972-rule family.",
            "Candidates are selected using one discovery seed; held-out seeds estimate seed sensitivity.",
            "Rule policies are not globally optimal centralized control and cannot prove finite-horizon infeasibility.",
            "The primary ranking uses the Critical tier, 40-year settling time, and 50% EDI floor; all criteria are retained."],
    }
    (OUTPUT / "settings.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    discovery_rows = []
    discovery_summaries = {}
    for candidate in candidates:
        for scenario in scenarios:
            summary, criteria, _ = base.evaluate_episode(scenario, candidate, DISCOVERY_SEED)
            score = score_episode(criteria, summary)
            key = (candidate["candidate_id"], scenario["scenario"])
            discovery_summaries[key] = score
            discovery_rows.append(serialize_row({"scenario": scenario["scenario"],
                                                  "seed": DISCOVERY_SEED, **candidate,
                                                  **summary, "selection_score": score}))
    dump_rows(OUTPUT / "discovery_episodes.csv", discovery_rows)

    # Aggregate candidate scores across the eight discovery scenarios, keeping
    # the lexicographic structure so a single strong condition cannot hide
    # early collapse in another.
    ranked = []
    candidate_by_id = {candidate["candidate_id"]: candidate for candidate in candidates}
    for candidate_id, candidate in candidate_by_id.items():
        scores = [discovery_summaries[(candidate_id, scenario["scenario"])]
                  for scenario in scenarios]
        aggregate = tuple(sum(score[index] for score in scores) / len(scores)
                          for index in range(len(scores[0])))
        ranked.append((aggregate, candidate_id, candidate))
    ranked.sort(key=lambda row: (row[0], row[1]), reverse=True)
    selected = [row[2] for row in ranked[:VALIDATION_CANDIDATE_COUNT]]
    ranking_rows = []
    for rank, (score, candidate_id, candidate) in enumerate(ranked, start=1):
        ranking_rows.append(serialize_row({"rank": rank, "candidate_id": candidate_id,
                                           **candidate, "mean_selection_score": score,
                                           "selected_for_validation": rank <= VALIDATION_CANDIDATE_COUNT}))
    dump_rows(OUTPUT / "candidate_ranking.csv", ranking_rows)

    validation_episode_rows, criterion_rows, trajectory_rows = [], [], []
    for candidate in selected:
        for scenario in scenarios:
            for seed in VALIDATION_SEEDS:
                summary, criteria, trace = base.evaluate_episode(scenario, candidate, seed)
                validation_episode_rows.append(serialize_row({"scenario": scenario["scenario"],
                                                               "seed": seed, **candidate, **summary}))
                for row in criteria:
                    criterion_rows.append({"scenario": scenario["scenario"], "seed": seed,
                                           **candidate, **row})
                for record in trace:
                    for region, values in enumerate(record["regions"]):
                        trajectory_rows.append({
                            "scenario": scenario["scenario"], "seed": seed,
                            "candidate_id": candidate["candidate_id"], "year": record["year"],
                            "region": region, "PM2.5_ug_m3": values["PM2.5"],
                            "CO2_ppm": values["CO2"], "Nitrate_N_mg_L": values["Nitrate-N"],
                            "Lead_mg_kg": values["Lead"], "regional_risk": values["regional_risk"],
                            "global_risk": values["global_risk"], "EDI": values["EDI"],
                            "currency": values["currency"],
                            "regional_collapse": record["regional_collapse"][region],
                            "global_collapse": record["global_collapse"],
                            "catastrophe": record["catastrophe"], "action": record["actions"][region],
                            "investment_cost": record["investment_costs"][region],
                            "investment_type": record["investment_types"][region],
                        })
    dump_rows(OUTPUT / "validation_episodes.csv", validation_episode_rows)
    dump_rows(OUTPUT / "validation_criteria.csv", criterion_rows)
    dump_rows(OUTPUT / "validation_trajectories.csv", trajectory_rows)
    print(f"Wrote centralized policy search results to {OUTPUT}")


if __name__ == "__main__":
    main()

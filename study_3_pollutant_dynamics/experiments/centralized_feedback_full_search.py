"""Exhaustive screen of the declared 576-policy centralized feedback grid.

This is exhaustive only over the listed feedback-rule family, not over all
possible joint actions or environment policies. One discovery seed ranks the
full grid; the twelve leaders are then evaluated on two held-out seeds.
Environment equations and parameters are unchanged; no RL is trained.

"""
from __future__ import annotations

import csv
import itertools
import json
from datetime import datetime
from pathlib import Path

from study_3_pollutant_dynamics.experiments import centralized_feedback_search as feedback
from study_3_pollutant_dynamics.experiments import feasibility_search as base


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / f"centralized_feedback_full_search_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
DISCOVERY_SEED = 100011
VALIDATION_SEEDS = (100023, 100037)
VALIDATION_CANDIDATE_COUNT = 12


def full_candidate_pool():
    candidates = []
    values = itertools.product(
        ("Technology", "Services"),
        ("mitigate_prevention", "mitigate_balanced", "mitigate_cleanup"),
        (2, 4), (0.45, 0.65, 0.85), (None, 500.0, 560.0, 700.0),
        (0.30, 0.50, 0.80, 1.0))
    for index, (sector, mitigation, slots, risk, co2, target) in enumerate(values, 1):
        candidates.append({
            "kind": "centralized_full_state", "profile": "full_state",
            "sector": sector, "mitigation_action": mitigation,
            "mitigation_slots": slots, "local_risk_trigger": risk,
            "co2_trigger_ppm": co2, "sector_target_share": target,
            "candidate_id": f"F{index:03d}",
        })
    return candidates


def write_rows(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def serialize(row):
    return {key: json.dumps(value) if isinstance(value, (dict, list, tuple)) else value
            for key, value in row.items()}


def main():
    OUTPUT.mkdir(parents=True, exist_ok=False)
    candidates = full_candidate_pool()
    scenarios = base.scenario_specs()
    metadata = {
        "purpose": "Exhaustive evaluation of the declared 576-rule centralized feedback grid",
        "environment_equations_modified": False, "rl_training": False,
        "scope_of_exhaustiveness": "All combinations in the explicitly declared feedback rule grid only; not all possible policies",
        "full_candidate_pool_size": len(candidates),
        "discovery_seed": DISCOVERY_SEED,
        "held_out_validation_seeds": list(VALIDATION_SEEDS),
        "validation_candidate_count": VALIDATION_CANDIDATE_COUNT,
        "scenarios": scenarios, "horizon_years": base.HORIZON,
        "candidate_family": {
            "sector": ["Technology", "Services"],
            "mitigation_action": ["mitigate_prevention", "mitigate_balanced", "mitigate_cleanup"],
            "mitigation_slots": [2, 4], "local_risk_trigger": [0.45, 0.65, 0.85],
            "co2_trigger_ppm": [None, 500.0, 560.0, 700.0],
            "sector_target_share": [0.30, 0.50, 0.80, 1.0]},
        "selection_criterion": {"pollution_tier": feedback.PRIMARY_TIER,
                                "settling_years": feedback.PRIMARY_SETTLING_YEARS,
                                "edi_floor_fraction": feedback.PRIMARY_EDI_FLOOR},
        "limitations": [
            "One discovery seed ranks candidates; held-out results cover twelve selected candidates and two seeds.",
            "A failure across this finite rule family is not proof that no arbitrary centralized policy succeeds.",
            "Full-state deterministic control is not evidence for MARL coordination."],
    }
    (OUTPUT / "settings.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    discovery_rows, score_rows = [], []
    score_by_id = {}
    for candidate in candidates:
        scenario_scores = []
        for scenario in scenarios:
            summary, criteria, _ = feedback.run_episode(scenario, candidate, DISCOVERY_SEED)
            episode_score = feedback.score(criteria, summary)
            scenario_scores.append(episode_score)
            discovery_rows.append(serialize({"scenario": scenario["scenario"],
                                             "seed": DISCOVERY_SEED, **candidate,
                                             **summary, "selection_score": episode_score}))
        aggregate = tuple(sum(score[i] for score in scenario_scores) / len(scenario_scores)
                          for i in range(len(scenario_scores[0])))
        score_by_id[candidate["candidate_id"]] = aggregate
        score_rows.append((aggregate, candidate))
    write_rows(OUTPUT / "discovery_episodes.csv", discovery_rows)

    score_rows.sort(key=lambda row: (row[0], row[1]["candidate_id"]), reverse=True)
    write_rows(OUTPUT / "candidate_ranking.csv", [
        serialize({"rank": rank, **candidate, "mean_selection_score": score,
                   "selected_for_validation": rank <= VALIDATION_CANDIDATE_COUNT})
        for rank, (score, candidate) in enumerate(score_rows, 1)])

    episode_rows, criterion_rows, trajectory_rows = [], [], []
    for _, candidate in score_rows[:VALIDATION_CANDIDATE_COUNT]:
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
    write_rows(OUTPUT / "validation_episodes.csv", episode_rows)
    write_rows(OUTPUT / "validation_criteria.csv", criterion_rows)
    write_rows(OUTPUT / "validation_trajectories.csv", trajectory_rows)
    print(f"Wrote exhaustive feedback-grid results to {OUTPUT}")


if __name__ == "__main__":
    main()

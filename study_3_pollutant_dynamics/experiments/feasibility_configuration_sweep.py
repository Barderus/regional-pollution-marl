"""Targeted sensitivity sweep for a separately named feasibility configuration.

The frozen environment is constructed first, then instance-local external
emissions and CO2-cleanup-capacity factors are applied. Four deterministic
controller families are evaluated across the four existing external paths.
No RL training is performed.

Run from the repository root:

    uv run python -m study_3_pollutant_dynamics.experiments.feasibility_configuration_sweep
"""
from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

from study_3_pollutant_dynamics.configuration.feasibility_oriented import (
    CO2_CLEANUP_CAPACITY_FRACTIONS,
    EXTERNAL_EMISSION_SCALES,
    apply_feasibility_overlay,
)
from study_3_pollutant_dynamics.experiments import centralized_feedback_search as feedback
from study_3_pollutant_dynamics.experiments import feasibility_search as base
from study_3_pollutant_dynamics.run_training import _make_environment_v2


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / f"feasibility_configuration_sweep_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
DISCOVERY_SEED = 100011
VALIDATION_SEEDS = (100023, 100037)
EXTERNAL_PATHWAYS = ("favorable", "reference", "adverse", "extreme")
PRIMARY_CRITERION = {
    "pollution_tier": "Critical",
    "settling_years": 40,
    "edi_floor_fraction": 0.50,
}


def controller_specs():
    return [
        {
            "controller_id": "frozen_best_F159",
            "kind": "centralized_feedback",
            "spec": {
                "kind": "centralized_full_state", "profile": "full_state",
                "sector": "Technology", "mitigation_action": "mitigate_balanced",
                "mitigation_slots": 4, "local_risk_trigger": 0.45,
                "co2_trigger_ppm": 700.0, "sector_target_share": 0.80,
                "candidate_id": "F159",
            },
        },
        {
            "controller_id": "centralized_threshold_420_slots2",
            "kind": "centralized_feedback",
            "spec": {
                "kind": "centralized_full_state", "profile": "full_state",
                "sector": "Technology", "mitigation_action": "mitigate_balanced",
                "mitigation_slots": 2, "local_risk_trigger": 0.45,
                "co2_trigger_ppm": 420.0, "sector_target_share": 1.0,
                "candidate_id": "centralized_threshold_420_slots2",
            },
        },
        {
            "controller_id": "independent_shared_threshold_420",
            "kind": "independent_threshold",
            "spec": {
                "kind": "independent_decentralized",
                "profile": "local_plus_global_pollution",
                "sector": "Technology", "mitigation_action": "mitigate_balanced",
                "local_risk_trigger": 0.45, "co2_trigger_ppm": 420.0,
                "edi_target_multiplier": 1.0, "development_sector": "Technology",
            },
        },
        {
            "controller_id": "independent_local_only",
            "kind": "independent_threshold",
            "spec": {
                "kind": "independent_decentralized", "profile": "local_only",
                "sector": "Technology", "mitigation_action": "mitigate_balanced",
                "local_risk_trigger": 0.45, "co2_trigger_ppm": None,
                "edi_target_multiplier": 1.0, "development_sector": "Technology",
            },
        },
    ]


def scenario_spec(pathway, scale, cleanup_fraction):
    return {
        "scenario": f"external_{pathway}",
        "external": pathway,
        "local_multiplier": 1.0,
        "initial_co2": None,
        "currency_multiplier": 1.0,
        "external_emission_scale": scale,
        "co2_cleanup_capacity_fraction": cleanup_fraction,
    }


def make_overlaid_environment(scenario):
    settings = {
        "episode_years": base.HORIZON,
        "income_retention_fraction": 0.60,
        "local_pollution_scenario": "reference",
        "co2_external_condition": scenario["external"],
    }
    _, environment = _make_environment_v2("reference", settings)
    environment.starting_currency_multiplier = scenario["currency_multiplier"]
    apply_feasibility_overlay(
        environment,
        scenario["external_emission_scale"],
        scenario["co2_cleanup_capacity_fraction"],
    )
    return environment


def run_episode(scenario, controller, seed):
    environment = make_overlaid_environment(scenario)
    observations = environment.reset(seed)
    environment.feasibility_initial_edi = [row["EDI"] for row in observations]
    trace = [base.initial_record(observations)]
    development_counts = [0] * 4
    while True:
        masks = environment.get_action_masks()
        if controller["kind"] == "centralized_feedback":
            actions, decisions = feedback.choose_actions(
                environment, observations, masks, controller["spec"], development_counts
            )
        else:
            actions, decisions = base.choose_actions(
                environment, observations, masks, controller["spec"]
            )
        next_observations, terminated, truncated, info = environment.step(actions)
        row = base.annual_record(next_observations, info)
        row["decisions"] = decisions
        trace.append(row)
        observations = next_observations
        if terminated or truncated:
            break
    summary, criteria = base.evaluate_criteria(
        trace, environment.feasibility_initial_edi
    )
    summary["development_actions_by_region"] = development_counts
    criterion = next(
        row for row in criteria
        if row["pollution_tier"] == PRIMARY_CRITERION["pollution_tier"]
        and row["settling_years"] == PRIMARY_CRITERION["settling_years"]
        and row["edi_floor_fraction"] == PRIMARY_CRITERION["edi_floor_fraction"]
    )
    return summary, criterion, trace


def serialize(row):
    return {
        key: json.dumps(value) if isinstance(value, (dict, list, tuple)) else value
        for key, value in row.items()
    }


def write_rows(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=False)
    controllers = controller_specs()
    settings = {
        "purpose": "Targeted finite-horizon sensitivity to external emissions and CO2 cleanup capacity",
        "configuration": "feasibility_oriented_instance_overlay_v1",
        "frozen_baseline_modified": False,
        "environment_equations_modified": False,
        "rl_training": False,
        "horizon_years": base.HORIZON,
        "external_pathways": list(EXTERNAL_PATHWAYS),
        "external_emission_scales": list(EXTERNAL_EMISSION_SCALES),
        "co2_cleanup_capacity_fraction_per_project": list(CO2_CLEANUP_CAPACITY_FRACTIONS),
        "catastrophe_probability_per_episode": 0.0,
        "discovery_seed": DISCOVERY_SEED,
        "held_out_validation_seeds": list(VALIDATION_SEEDS),
        "primary_criterion": PRIMARY_CRITERION,
        "controller_specs": controllers,
        "selection_rule": (
            "For each external pathway, select the discovery-passing parameter pair with "
            "the largest external-emissions scale, then the smallest CO2 cleanup capacity; "
            "evaluate every controller at that same selected pair on both held-out seeds."
        ),
        "limitations": [
            "This finite grid and four deterministic rules cannot prove infeasibility outside the tested scope.",
            "A deterministic no-catastrophe pass does not establish catastrophe resilience.",
            "Increased cleanup capacity and external-emissions scaling are synthetic feasibility factors, not calibrated interventions.",
            "Critical-tier thresholds are sensitivity criteria and are not universal safety standards.",
        ],
    }
    (OUTPUT / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")

    discovery_rows = []
    selected_by_pathway = {}
    for pathway in EXTERNAL_PATHWAYS:
        pathway_candidates = []
        for scale in EXTERNAL_EMISSION_SCALES:
            for cleanup_fraction in CO2_CLEANUP_CAPACITY_FRACTIONS:
                scenario = scenario_spec(pathway, scale, cleanup_fraction)
                for controller in controllers:
                    summary, criterion, _ = run_episode(scenario, controller, DISCOVERY_SEED)
                    row = {
                        "pathway": pathway,
                        "external_emission_scale": scale,
                        "co2_cleanup_capacity_fraction": cleanup_fraction,
                        "controller_id": controller["controller_id"],
                        "seed": DISCOVERY_SEED,
                        **summary,
                        **criterion,
                    }
                    discovery_rows.append(serialize(row))
                    if criterion["joint_finite_horizon_pass"]:
                        pathway_candidates.append((scale, cleanup_fraction))
        if pathway_candidates:
            selected_by_pathway[pathway] = sorted(
                set(pathway_candidates), key=lambda values: (-values[0], values[1])
            )[0]
    write_rows(OUTPUT / "discovery_sweep.csv", discovery_rows)

    selected_rows = []
    validation_rows = []
    validation_trajectories = []
    for pathway, (scale, cleanup_fraction) in selected_by_pathway.items():
        scenario = scenario_spec(pathway, scale, cleanup_fraction)
        selected_rows.append({
            "pathway": pathway,
            "external_emission_scale": scale,
            "co2_cleanup_capacity_fraction": cleanup_fraction,
            "selection_basis": "least-modified discovery-passing configuration",
        })
        for controller in controllers:
            for seed in VALIDATION_SEEDS:
                summary, criterion, trace = run_episode(scenario, controller, seed)
                validation_rows.append(serialize({
                    "pathway": pathway,
                    "external_emission_scale": scale,
                    "co2_cleanup_capacity_fraction": cleanup_fraction,
                    "controller_id": controller["controller_id"],
                    "seed": seed,
                    **summary,
                    **criterion,
                }))
                for record in trace:
                    for region, values in enumerate(record["regions"]):
                        validation_trajectories.append({
                            "pathway": pathway,
                            "external_emission_scale": scale,
                            "co2_cleanup_capacity_fraction": cleanup_fraction,
                            "controller_id": controller["controller_id"],
                            "seed": seed,
                            "year": record["year"],
                            "region": region,
                            "PM2.5_ug_m3": values["PM2.5"],
                            "CO2_ppm": values["CO2"],
                            "Nitrate_N_mg_L": values["Nitrate-N"],
                            "Lead_mg_kg": values["Lead"],
                            "EDI": values["EDI"],
                            "currency": values["currency"],
                            "action": record["actions"][region],
                            "global_collapse": record["global_collapse"],
                            "regional_collapse": record["regional_collapse"][region],
                        })

    write_rows(OUTPUT / "selected_configurations.csv", selected_rows)
    write_rows(OUTPUT / "validation_episodes.csv", validation_rows)
    write_rows(OUTPUT / "validation_trajectories.csv", validation_trajectories)
    print(f"Wrote feasibility-oriented sensitivity results to {OUTPUT}")


if __name__ == "__main__":
    main()

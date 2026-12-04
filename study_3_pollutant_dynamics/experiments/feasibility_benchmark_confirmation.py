"""Ten-seed confirmation of the selected feasibility-oriented benchmark.

This is a no-catastrophe deterministic baseline check, not RL training. The
scenario and controller were selected using separate discovery/validation
seeds in feasibility_configuration_sweep.py. The seed panel below is fresh
and predeclared for this confirmation run.
"""
from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

from study_3_pollutant_dynamics.configuration.feasibility_oriented import apply_feasibility_overlay
from study_3_pollutant_dynamics.experiments import centralized_feedback_search as feedback
from study_3_pollutant_dynamics.experiments import feasibility_search as base
from study_3_pollutant_dynamics.run_training import _make_environment_v2


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / f"feasibility_benchmark_confirmation_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
SEEDS = (930001, 930002, 930003, 930004, 930005,
         930006, 930007, 930008, 930009, 930010)
SCENARIO = {
    "scenario": "external_favorable",
    "external": "favorable",
    "local_multiplier": 1.0,
    "initial_co2": None,
    "currency_multiplier": 1.0,
    "external_emission_scale": 1.0,
    "co2_cleanup_capacity_fraction": 0.30,
}
CONTROLLER = {
    "kind": "centralized_full_state", "profile": "full_state",
    "sector": "Technology", "mitigation_action": "mitigate_balanced",
    "mitigation_slots": 4, "local_risk_trigger": 0.45,
    "co2_trigger_ppm": 700.0, "sector_target_share": 0.80,
    "candidate_id": "F159",
}


def make_environment():
    settings = {
        "episode_years": base.HORIZON,
        "income_retention_fraction": 0.60,
        "local_pollution_scenario": "reference",
        "co2_external_condition": "favorable",
    }
    _, environment = _make_environment_v2("reference", settings)
    apply_feasibility_overlay(
        environment,
        SCENARIO["external_emission_scale"],
        SCENARIO["co2_cleanup_capacity_fraction"],
    )
    return environment


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_rows(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def serialize(row):
    return {
        key: json.dumps(value) if isinstance(value, (dict, list, tuple)) else value
        for key, value in row.items()
    }


def main():
    OUTPUT.mkdir(parents=True, exist_ok=False)
    files_to_fingerprint = (
        ROOT / "environment" / "integrated_v2.py",
        ROOT / "environment" / "pollutant_models.py",
        ROOT / "configuration" / "environment_v2_parameters.py",
        ROOT / "configuration" / "mitigation_parameters.py",
        ROOT / "configuration" / "feasibility_oriented.py",
        Path(__file__).resolve(),
    )
    settings = {
        "purpose": "Confirm deterministic feasibility gate for frozen-best centralized policy",
        "environment_equations_modified": False,
        "frozen_baseline_modified": False,
        "rl_training": False,
        "scenario_overlay": SCENARIO,
        "controller": CONTROLLER,
        "criterion": {
            "pollution_tier": "Critical", "settling_years": 40,
            "edi_floor_fraction": 0.50, "horizon_years": base.HORIZON,
        },
        "no_catastrophe": True,
        "predeclared_held_out_seeds": list(SEEDS),
        "source_sha256": {str(path.relative_to(ROOT)): sha256(path)
                          for path in files_to_fingerprint},
        "limitations": [
            "The no-catastrophe model is deterministic, so different seeds are expected to yield identical trajectories.",
            "This confirms the finite-horizon deterministic gate only; it does not establish catastrophe resilience or indefinite sustainability.",
            "The cleanup capacity is a synthetic feasibility parameter and is much higher than the frozen baseline value.",
        ],
    }
    (OUTPUT / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")

    episode_rows = []
    trajectory_rows = []
    for seed in SEEDS:
        environment = make_environment()
        observations = environment.reset(seed)
        environment.feasibility_initial_edi = [row["EDI"] for row in observations]
        trace = [base.initial_record(observations)]
        development_counts = [0] * 4
        while True:
            masks = environment.get_action_masks()
            actions, decisions = feedback.choose_actions(
                environment, observations, masks, CONTROLLER, development_counts
            )
            next_observations, terminated, truncated, info = environment.step(actions)
            record = base.annual_record(next_observations, info)
            record["decisions"] = decisions
            trace.append(record)
            observations = next_observations
            if terminated or truncated:
                break

        summary, criteria = base.evaluate_criteria(
            trace, environment.feasibility_initial_edi
        )
        criterion = next(
            row for row in criteria
            if row["pollution_tier"] == "Critical"
            and row["settling_years"] == 40
            and row["edi_floor_fraction"] == 0.50
        )
        episode_rows.append(serialize({"seed": seed, **summary, **criterion}))
        for record in trace:
            for region, values in enumerate(record["regions"]):
                trajectory_rows.append({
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

    write_rows(OUTPUT / "confirmation_episodes.csv", episode_rows)
    write_rows(OUTPUT / "confirmation_trajectories.csv", trajectory_rows)
    print(f"Wrote 10-seed benchmark confirmation to {OUTPUT}")


if __name__ == "__main__":
    main()

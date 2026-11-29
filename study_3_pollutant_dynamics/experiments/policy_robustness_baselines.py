"""Complete deterministic baseline comparisons for forced catastrophe scenarios."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from study_3_pollutant_dynamics.experiments.controlled_learning import baseline_action
from study_3_pollutant_dynamics.experiments.policy_robustness import (
    DETERMINISTIC_BASELINES, EVALUATION_SEEDS, FORCED_EVENT_REGION, FORCED_EVENT_STEP,
    FORCED_SEVERITIES, HAZARDS, evaluate, make_environment,
)

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "marl_policy_robustness_20261129_051148"


def main():
    path = OUTPUT / "deterministic_baseline_summary.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
        fields = list(rows[0])
    added = []
    for policy_name in DETERMINISTIC_BASELINES:
        for hazard in HAZARDS:
            for severity in FORCED_SEVERITIES:
                scenario = {
                    "scenario_family": "forced_catastrophe",
                    "scenario": f"{hazard}_{severity}",
                    "external_co2_condition": "adverse",
                    "initial_state": "baseline",
                    "forced_event": {"step": FORCED_EVENT_STEP, "hazard": hazard,
                                     "region": FORCED_EVENT_REGION[hazard], "severity": severity},
                }
                environment = make_environment("adverse", "baseline")

                def policy(observations, masks, name=policy_name):
                    return [baseline_action(name, observations[i], masks[i]) for i in range(4)]

                for eval_seed in EVALUATION_SEEDS:
                    summary, _ = evaluate(environment, policy, eval_seed, scenario,
                        {"algorithm": "deterministic", "reward_mode": "none", "formulation": "none",
                         "training_seed": "none", "policy_kind": policy_name}, retain_trajectory=False)
                    added.append(summary)
        print(f"Evaluated catastrophe baselines: {policy_name}", flush=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        writer.writerows(added)
    settings_path = OUTPUT / "settings.json"
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    settings["deterministic_baseline_scenario_count"] = 27
    settings["evaluation_episode_count_deterministic"] = len(DETERMINISTIC_BASELINES) * 27 * len(EVALUATION_SEEDS)
    settings["deterministic_baselines_include_forced_catastrophes"] = True
    settings_path.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    print(f"Appended {len(added)} forced-catastrophe baseline episodes to {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()

"""Evaluate saved MARL policies and deterministic baselines under a forced event.

This script only evaluates saved models; it does not train or modify them.
"""

from __future__ import annotations

import argparse
import csv
import json
import os

from study_3_pollutant_dynamics.agents.tabular import TabularQLearner
from study_3_pollutant_dynamics.agents.dqn import DQNAgent
from study_3_pollutant_dynamics.environment.integrated_v2 import ACTION_NAMES_V2
from study_3_pollutant_dynamics.training.rl_experiments import summarize_v2_episode_metrics
from study_3_pollutant_dynamics.training.formulation_v2 import STATE_BIN_EDGES_V2, make_state_encoder_v2
from study_3_pollutant_dynamics.run_training import _make_environment_v2
from study_3_pollutant_dynamics.training.tabular import load_q_table


FORCED_EVENT = {"hazard": "Wildfire", "region": "West", "step": 10, "severity": "moderate"}


def _rollout(environment, agents, algorithm, seed, forced_event=None, fixed_policy=None):
    observations = environment.reset(seed=seed, forced_catastrophe=forced_event)
    trajectory, actions_by_region = [], [[] for _ in environment.regions]
    while True:
        masks = environment.get_action_masks()
        actions = []
        for i, observation in enumerate(observations):
            if fixed_policy is not None:
                if fixed_policy == "maintain":
                    name = "maintain"
                elif fixed_policy == "development_only":
                    name = "develop_Services"
                elif fixed_policy == "prevention_only":
                    name = "mitigate_prevention"
                elif fixed_policy == "cleanup_only":
                    name = "mitigate_cleanup"
                elif fixed_policy == "balanced_mitigation":
                    name = "mitigate_balanced"
                else:
                    name = "mitigate_balanced" if observation["global_risk"] >= 0.60 else "develop_Services"
                if not masks[i][ACTION_NAMES_V2.index(name)]:
                    name = "maintain"
            else:
                encoder = (make_state_encoder_v2(environment.state_bin_edges)
                           if algorithm == "iql" else environment.encode_agent_observation)
                state = encoder(observation)
                action_index = agents[i].select_action(state, greedy=True, valid_actions=masks[i])
                name = environment.action_names[action_index]
            actions.append(name)
            actions_by_region[i].append(name)
        observations, terminated, truncated, info = environment.step(actions)
        trajectory.append(info)
        if terminated or truncated:
            break
    return trajectory, actions_by_region


def evaluate_saved_run(results_directory):
    with open(os.path.join(results_directory, "settings.json"), encoding="utf-8") as f:
        settings = json.load(f)
    if settings["training_episodes"] <= 0:
        raise ValueError("Settings do not contain a trained episode count")
    rows, traces = [], []
    options = settings["idqn"]
    for algorithm in ("iql", "idqn"):
        for reward_mode in ("local", "global", "mixed"):
            for training_seed in settings["training_seeds"]:
                agents = []
                for region in range(4):
                    filename = os.path.join(results_directory, "models",
                                            f"{algorithm}_{reward_mode}_seed{training_seed}_region{region}")
                    agent_seed = training_seed * 10 + region
                    if algorithm == "iql":
                        agent = TabularQLearner(len(ACTION_NAMES_V2), agent_seed, 0.2, 0.95, 0.0)
                        load_q_table(agent, filename + ".json")
                    else:
                        agent = DQNAgent(len(STATE_BIN_EDGES_V2), len(ACTION_NAMES_V2), agent_seed,
                                         options["learning_rate"], options["discount_factor"], 0.0,
                                         options["replay_buffer_size"], options["batch_size"],
                                         options["learning_starts"], options["train_frequency"],
                                         options["target_update_frequency"], options["hidden_size"])
                        agent.load(filename + ".pt")
                    agents.append(agent)
                eval_seed = 100000 + training_seed
                _, environment = _make_environment_v2("reference", {
                    "episode_years": settings["episode_years"], "income_retention_fraction": 0.6,
                    "local_pollution_scenario": settings["local_pollution_scenario"],
                    "co2_external_condition": settings["primary_external_condition"],
                })
                trajectory, action_names = _rollout(environment, agents, algorithm, eval_seed, FORCED_EVENT)
                summary = summarize_v2_episode_metrics(trajectory, environment)
                summary.update({"policy_type": "learned", "algorithm": algorithm, "reward_mode": reward_mode,
                                "training_seed": training_seed, "evaluation_seed": eval_seed,
                                "forced_event": f"{FORCED_EVENT['hazard']}:{FORCED_EVENT['region']}:{FORCED_EVENT['severity']}@{FORCED_EVENT['step']}",
                                "event_observed": any(info["catastrophe"] is not None for info in trajectory),
                                "assistance_action_count": sum(name.startswith("assist_") for actions in action_names for name in actions),
                                "catastrophe_PM25_release_tons": sum(info["catastrophe_emissions"]["PM2.5_tons"][3] for info in trajectory),
                                "catastrophe_CO2_release_gt": sum(info["catastrophe_emissions"]["CO2_gtco2_year"][3] for info in trajectory),
                                "peak_global_risk": max(info["global_risk"] for info in trajectory)})
                rows.append(summary)
                for year, info in enumerate(trajectory, 1):
                    traces.append({"policy_type": "learned", "algorithm": algorithm, "reward_mode": reward_mode,
                                   "training_seed": training_seed, "year": year,
                                   "global_risk": info["global_risk"], "CO2_ppm": info["stocks"]["CO2"],
                                   "catastrophe": json.dumps(info["catastrophe"], sort_keys=True),
                                   "catastrophe_emissions": json.dumps(info["catastrophe_emissions"], sort_keys=True),
                                   "regional_actions": json.dumps([info["regional_economy"][i]["action"] for i in range(4)])})

    for seed in settings["training_seeds"]:
        eval_seed = 100000 + seed
        for policy in ("maintain", "development_only", "prevention_only", "cleanup_only", "balanced_mitigation", "threshold_based"):
            _, environment = _make_environment_v2("reference", {
                "episode_years": settings["episode_years"], "income_retention_fraction": 0.6,
                "local_pollution_scenario": settings["local_pollution_scenario"],
                "co2_external_condition": settings["primary_external_condition"],
            })
            trajectory, _ = _rollout(environment, None, None, eval_seed, FORCED_EVENT, policy)
            summary = summarize_v2_episode_metrics(trajectory, environment)
            summary.update({"policy_type": "deterministic_baseline", "algorithm": "fixed", "reward_mode": "n/a",
                            "training_seed": seed, "evaluation_seed": eval_seed, "deterministic_policy": policy,
                            "event_observed": any(info["catastrophe"] is not None for info in trajectory),
                            "catastrophe_PM25_release_tons": sum(info["catastrophe_emissions"]["PM2.5_tons"][3] for info in trajectory),
                            "catastrophe_CO2_release_gt": sum(info["catastrophe_emissions"]["CO2_gtco2_year"][3] for info in trajectory),
                            "peak_global_risk": max(info["global_risk"] for info in trajectory)})
            rows.append(summary)
            for year, info in enumerate(trajectory, 1):
                traces.append({"policy_type": "deterministic_baseline", "algorithm": "fixed",
                               "reward_mode": "n/a", "training_seed": seed, "year": year,
                               "global_risk": info["global_risk"], "CO2_ppm": info["stocks"]["CO2"],
                               "catastrophe": json.dumps(info["catastrophe"], sort_keys=True),
                               "catastrophe_emissions": json.dumps(info["catastrophe_emissions"], sort_keys=True),
                               "regional_actions": json.dumps([info["regional_economy"][i]["action"] for i in range(4)])})
    summary_path = os.path.join(results_directory, "forced_catastrophe_evaluations_complete.csv")
    trace_path = os.path.join(results_directory, "forced_catastrophe_trajectories_complete.csv")
    if os.path.exists(summary_path) or os.path.exists(trace_path):
        raise FileExistsError("Forced-catastrophe output already exists; results are never overwritten")
    for path, data in ((summary_path, rows), (trace_path, traces)):
        with open(path, "w", newline="", encoding="utf-8") as f:
            fieldnames = list(dict.fromkeys(key for row in data for key in row))
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader(); writer.writerows(data)
    print("Wrote", summary_path, "and", trace_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results_directory")
    args = parser.parse_args()
    evaluate_saved_run(args.results_directory)


if __name__ == "__main__":
    main()

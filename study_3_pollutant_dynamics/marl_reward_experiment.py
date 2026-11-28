"""Reproducible IQL/IDQN comparison for local, global, and mixed rewards.

Run from the repository root. Writes each run into a fresh dated results folder;
never overwrites earlier Study 3 results.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import time
from collections import Counter
from datetime import datetime

from study_3_pollutant_dynamics.dqn_training import evaluate_dqn_agents, train_dqn_agents
from study_3_pollutant_dynamics.integrated_environment_v2 import ACTION_NAMES_V2
from study_3_pollutant_dynamics.rl_experiments import (evaluate_agent_policy, summarize_v2_episode_metrics,
                                                       train_agents_with_checkpoints)
from study_3_pollutant_dynamics.rl_formulation_v2 import decode_actions_v2, make_reward_function_v2, make_state_encoder_v2
from study_3_pollutant_dynamics.run_training import _make_environment_v2, _make_training_context
from study_3_pollutant_dynamics.train import save_q_table


REWARD_MODES = ("local", "global", "mixed")
ALGORITHMS = ("iql", "idqn")
BASE_REWARD = {"pollution_weight": 1.0, "mixed_local_weight": 0.7,
               "regional_collapse_penalty": 10.0, "global_collapse_penalty": 20.0}


def gini(values):
    values = [max(0.0, float(value)) for value in values]
    if not values or sum(values) == 0:
        return 0.0
    n = len(values)
    return sum(abs(a - b) for a in values for b in values) / (2 * n * sum(values))


def summarize_run(trajectory, environment, actions_by_region, train_history, training_seconds,
                  algorithm, reward_mode, seed, train_episodes):
    summary = summarize_v2_episode_metrics(trajectory, environment)
    final = trajectory[-1]
    economy = final["regional_economy"]
    all_economy = [row for info in trajectory for row in info["regional_economy"]]
    peak_global = max(info["global_risk"] for info in trajectory)
    risk_series = [info["global_risk"] for info in trajectory]
    summary.update({
        "algorithm": algorithm, "reward_mode": reward_mode, "training_seed": seed,
        "evaluation_seed": 100000 + seed, "training_episodes": train_episodes,
        "training_seconds": training_seconds,
        "episodes_per_second": train_episodes / training_seconds if training_seconds else math.inf,
        "final_EDI_gini": gini([row["EDI"] for row in economy]),
        "regional_final_EDI": json.dumps([row["EDI"] for row in economy]),
        "regional_final_currency": json.dumps([row["currency"] for row in economy]),
        "regional_collapse_by_region": json.dumps([row["collapsed"] for row in final["regional_collapse"]]),
        "peak_global_risk": peak_global,
        "peak_CO2_ppm": max(info["stocks"]["CO2"] for info in trajectory),
        "mean_CO2_ppm": statistics.mean(info["stocks"]["CO2"] for info in trajectory),
        "regional_collapse_years": json.dumps([
            next((i + 1 for i, info in enumerate(trajectory)
                  if info["regional_collapse"][region]["collapsed"]), None)
            for region in range(len(environment.regions))]),
        "years_until_global_collapse": len(trajectory) if final["global_collapse"]["collapsed"] else None,
        "cumulative_gross_income": sum(row["gross_income"] for row in all_economy),
        "mitigation_spending": sum(row["investment_cost"] for row in all_economy),
        "development_spending": sum(row["development_cost"] for row in all_economy),
        "preparedness_spending": sum(row["investment_cost"] for row in all_economy
                                      if row["investment_type"] == "preparedness"),
        "assistance_action_count": sum(count for region in actions_by_region
                                       for action, count in region.items() if action.startswith("assist_")),
        "action_counts": json.dumps([dict(row) for row in actions_by_region], sort_keys=True),
        "global_risk_first_10_mean": statistics.mean(risk_series[:10]),
        "global_risk_last_10_mean": statistics.mean(risk_series[-10:]),
        "training_reward_first_10_mean": statistics.mean(
            row["mean_cumulative_reward_per_region"] for row in train_history[:10]),
        "training_reward_last_10_mean": statistics.mean(
            row["mean_cumulative_reward_per_region"] for row in train_history[-10:]),
    })
    return summary


def evaluate_baseline(local_scenario, external_condition, policy, seed, years=40):
    _, env = _make_environment_v2("reference", {"episode_years": years, "income_retention_fraction": 0.6,
                                                 "local_pollution_scenario": local_scenario,
                                                 "co2_external_condition": external_condition})
    observations = env.reset(seed)
    trajectory = []
    counts = [Counter() for _ in env.regions]
    while True:
        masks = env.get_action_masks()
        actions = []
        for i, observation in enumerate(observations):
            if policy == "maintain":
                action = "maintain"
            elif policy == "development_only":
                action = "develop_Services"
            elif policy == "prevention_only":
                action = "mitigate_prevention"
            elif policy == "cleanup_only":
                action = "mitigate_cleanup"
            elif policy == "balanced_mitigation":
                action = "mitigate_balanced"
            elif policy == "threshold_based":
                action = "mitigate_balanced" if observation["global_risk"] >= 0.60 else "develop_Services"
            else:
                raise ValueError(policy)
            if not masks[i][ACTION_NAMES_V2.index(action)]:
                action = "maintain"
            actions.append(action)
            counts[i][action] += 1
        observations, terminated, truncated, info = env.step(actions)
        trajectory.append(info)
        if terminated or truncated:
            break
    return summarize_v2_episode_metrics(trajectory, env), trajectory, counts


def run_experiment(episodes=30, seeds=(11, 23, 37), condition="reference",
                   external_condition="adverse", output_directory=None):
    if output_directory is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_directory = os.path.join("study_3_pollutant_dynamics", "results", "marl_reward_" + stamp)
    os.makedirs(output_directory, exist_ok=False)
    settings = {"environment_version": "v2", "primary_external_condition": external_condition,
                "local_pollution_scenario": condition, "scenario_key": "reference",
                "episode_years": 40, "training_episodes": episodes,
                "training_seeds": list(seeds), "evaluation_seed_rule": "100000 + training seed",
                "reward_coefficients": BASE_REWARD,
                "reward_equations": {
                    "local_i": "dEDI_i - 1.0*dRegionalRisk_i - 10*newRegionalCollapse_i - 20*globalCollapse",
                    "global": "mean_i(local_i) - 1.0*dGlobalRisk; local_i includes both collapse penalties",
                    "mixed_i": "0.7*local_i + 0.3*global",
                },
                "iql": {"learning_rate": 0.2, "discount_factor": 0.95, "epsilon_start": 1.0,
                        "epsilon_minimum": 0.05, "epsilon_decay": (0.05 ** (1 / episodes))},
                "idqn": {"learning_rate": 0.001, "discount_factor": 0.95, "epsilon_start": 1.0,
                         "epsilon_minimum": 0.05, "epsilon_decay": (0.05 ** (1 / episodes)),
                         "replay_buffer_size": 20000, "batch_size": 64, "learning_starts": 256,
                         "train_frequency": 4, "target_update_frequency": 250, "hidden_size": 128},
                "action_names": list(ACTION_NAMES_V2),
                "observation": {"IQL": "discretized ordered bins", "IDQN": "continuous numerical features scaled by final feature edge and clipped to [0,2]"},
                "training_and_evaluation_seeds_separate": True,
                "limitations": ["Short training budget; do not infer convergence.",
                                "Single held-out deterministic evaluation seed per training seed.",
                                "No PPO or other algorithms are trained."]}
    with open(os.path.join(output_directory, "settings.json"), "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=2)

    rows = []
    history_rows = []
    trajectory_rows = []
    for seed in seeds:
        for algorithm in ALGORITHMS:
            for mode in REWARD_MODES:
                train_settings = {"environment_version": "v2", "training_scenarios": ["reference"],
                                  "episode_years": 40, "income_retention_fraction": 0.6,
                                  "local_pollution_scenario": condition,
                                  "co2_external_condition": external_condition,
                                  "v2_reward_coefficients": BASE_REWARD,
                                  "training_seed": seed, "training_episodes": episodes,
                                  "learning_rate": 0.2 if algorithm == "iql" else 0.001,
                                  "discount_factor": 0.95, "epsilon_start": 1.0,
                                  "epsilon_minimum": 0.05,
                                  "epsilon_decay": (0.05 ** (1 / episodes))}
                environments, reward_functions = _make_training_context(
                    {**train_settings, "reward_mode": mode})
                if algorithm == "iql":
                    _, environment = next(iter(environments.items()))
                    started = time.perf_counter()
                    checkpoints, history = train_agents_with_checkpoints(
                        environment, len(ACTION_NAMES_V2), seed, [episodes],
                        make_state_encoder_v2(environment.state_bin_edges), decode_actions_v2,
                        reward_functions["reference"], train_settings["learning_rate"], 0.95,
                        1.0, train_settings["epsilon_decay"], 0.05)
                    elapsed = time.perf_counter() - started
                    agents = checkpoints[episodes]
                    _, eval_env = _make_environment_v2(condition, train_settings)
                    evaluate = lambda: evaluate_agent_policy(
                        eval_env, agents, make_state_encoder_v2(eval_env.state_bin_edges),
                        decode_actions_v2, reward_functions["reference"], 100000 + seed)
                else:
                    options = settings["idqn"]
                    started = time.perf_counter()
                    agents, history = train_dqn_agents(
                        environments, reward_functions, seed, episodes,
                        learning_rate=options["learning_rate"], discount_factor=options["discount_factor"],
                        epsilon_start=options["epsilon_start"], epsilon_decay=settings["idqn"]["epsilon_decay"],
                        epsilon_minimum=options["epsilon_minimum"], replay_buffer_size=options["replay_buffer_size"],
                        batch_size=options["batch_size"], learning_starts=options["learning_starts"],
                        train_frequency=options["train_frequency"],
                        target_update_frequency=options["target_update_frequency"], hidden_size=options["hidden_size"])
                    elapsed = time.perf_counter() - started
                    eval_env = environments["reference"]
                    evaluate = lambda: evaluate_dqn_agents(eval_env, agents, reward_functions["reference"], 100000 + seed)
                run_id = f"{algorithm}_{mode}_seed{seed}"
                model_directory = os.path.join(output_directory, "models")
                os.makedirs(model_directory, exist_ok=True)
                for region, agent in enumerate(agents):
                    model_path = os.path.join(model_directory, f"{run_id}_region{region}")
                    if algorithm == "iql":
                        save_q_table(agent, model_path + ".json")
                    else:
                        agent.save(model_path + ".pt")
                for item in history:
                    history_rows.append({"algorithm": algorithm, "reward_mode": mode,
                                         "training_seed": seed, **item})
                _, eval_env = _make_environment_v2("reference", train_settings)
                started = time.perf_counter()
                eval_summary = evaluate()
                trajectory = eval_summary["trajectory"]
                action_counts = eval_summary["action_counts_by_region"]
                eval_elapsed = time.perf_counter() - started
                result = summarize_run(trajectory, eval_env, action_counts, history, elapsed,
                                      algorithm, mode, seed, episodes)
                result["training_state_counts"] = json.dumps([
                    len(agent.q_values) if hasattr(agent, "q_values") else len(agent.training_states)
                    for agent in agents])
                result["evaluation_seconds"] = eval_elapsed
                rows.append(result)
                for year, info in enumerate(trajectory, start=1):
                    for region, econ in enumerate(info["regional_economy"]):
                        trajectory_rows.append({
                            "policy_type": "learned", "algorithm": algorithm, "reward_mode": mode,
                            "training_seed": seed, "evaluation_seed": 100000 + seed, "year": year,
                            "region": econ["region"], "action": econ["action"], "EDI": econ["EDI"],
                            "currency": econ["currency"], "gross_income": econ["gross_income"],
                            "PM2.5_ug_m3": info["stocks"]["PM2.5"][region],
                            "CO2_ppm": info["stocks"]["CO2"],
                            "nitrate_mg_N_L": 1000 * info["stocks"]["Nitrate-N"][region] / eval_env.config.nitrate["water_volume_m3"],
                            "lead_total_kg": info["stocks"]["Lead"][region],
                            "regional_risk": info["regional_risk"][region], "global_risk": info["global_risk"],
                            "regional_collapsed": info["regional_collapse"][region]["collapsed"],
                            "global_collapsed": info["global_collapse"]["collapsed"],
                            "development_spending": econ["development_cost"],
                            "mitigation_spending": econ["investment_cost"],
                            "preparedness_spending": econ["investment_cost"] if econ["investment_type"] == "preparedness" else 0.0,
                            "assistance_ledger": json.dumps(info["transfer"]["ledger"]),
                            "catastrophe": json.dumps(info["catastrophe"], sort_keys=True),
                        })
                print(algorithm, mode, seed, result["years"], result["global_collapsed"],
                      round(result["final_mean_EDI"], 2), round(result["peak_global_risk"], 3),
                      round(elapsed, 2))
    if rows:
        with open(os.path.join(output_directory, "learned_policy_evaluations.csv"), "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
        numeric = ("final_mean_EDI", "final_min_EDI", "final_EDI_gini", "final_CO2_ppm",
                   "peak_global_risk", "mitigation_spending", "development_spending", "training_seconds")
        aggregate_rows = []
        for algorithm in ALGORITHMS:
            for mode in REWARD_MODES:
                group = [row for row in rows if row["algorithm"] == algorithm and row["reward_mode"] == mode]
                record = {"algorithm": algorithm, "reward_mode": mode,
                          "evaluation_count": len(group),
                          "global_collapse_rate": sum(bool(row["global_collapsed"]) for row in group) / len(group)}
                for key in numeric:
                    values = [float(row[key]) for row in group if row.get(key) is not None]
                    record[key + "_mean"] = statistics.mean(values) if values else None
                    record[key + "_sd"] = statistics.stdev(values) if len(values) > 1 else 0.0
                aggregate_rows.append(record)
        with open(os.path.join(output_directory, "reward_structure_summary.csv"), "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(aggregate_rows[0]))
            writer.writeheader(); writer.writerows(aggregate_rows)
    if history_rows:
        with open(os.path.join(output_directory, "training_history.csv"), "w", newline="", encoding="utf-8") as f:
            fieldnames = list(dict.fromkeys(key for row in history_rows for key in row))
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader(); writer.writerows(history_rows)
    baseline_rows = []
    for seed in seeds:
        eval_seed = 100000 + seed
        for policy in ("maintain", "development_only", "prevention_only", "cleanup_only", "balanced_mitigation", "threshold_based"):
            summary, trajectory, counts = evaluate_baseline(condition, external_condition, policy, eval_seed)
            summary["policy"] = policy
            final = trajectory[-1]
            edi_values = [region["EDI"] for region in final["regional_economy"]]
            baseline_rows.append({"policy": policy, "training_seed_pair": seed,
                                  **summary, "final_EDI_gini": gini(edi_values),
                                  "regional_final_EDI": json.dumps(edi_values),
                                  "peak_global_risk": max(info["global_risk"] for info in trajectory),
                                  "action_counts": json.dumps([dict(x) for x in counts], sort_keys=True)})
            _, baseline_env = _make_environment_v2("reference", {"episode_years": 40, "income_retention_fraction": 0.6,
                                                                  "local_pollution_scenario": condition,
                                                                  "co2_external_condition": external_condition})
            for year, info in enumerate(trajectory, start=1):
                for region, econ in enumerate(info["regional_economy"]):
                    trajectory_rows.append({
                        "policy_type": "deterministic_baseline", "algorithm": "fixed", "reward_mode": "n/a",
                        "training_seed": seed, "evaluation_seed": eval_seed, "year": year,
                        "region": econ["region"], "action": econ["action"], "EDI": econ["EDI"],
                        "currency": econ["currency"], "gross_income": econ["gross_income"],
                        "PM2.5_ug_m3": info["stocks"]["PM2.5"][region], "CO2_ppm": info["stocks"]["CO2"],
                        "nitrate_mg_N_L": 1000 * info["stocks"]["Nitrate-N"][region] / baseline_env.config.nitrate["water_volume_m3"],
                        "lead_total_kg": info["stocks"]["Lead"][region],
                        "regional_risk": info["regional_risk"][region], "global_risk": info["global_risk"],
                        "regional_collapsed": info["regional_collapse"][region]["collapsed"],
                        "global_collapsed": info["global_collapse"]["collapsed"],
                        "development_spending": econ["development_cost"], "mitigation_spending": econ["investment_cost"],
                        "preparedness_spending": econ["investment_cost"] if econ["investment_type"] == "preparedness" else 0.0,
                        "assistance_ledger": json.dumps(info["transfer"]["ledger"]),
                        "catastrophe": json.dumps(info["catastrophe"], sort_keys=True),
                    })
    with open(os.path.join(output_directory, "deterministic_baselines.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(baseline_rows[0]))
        writer.writeheader(); writer.writerows(baseline_rows)
    if trajectory_rows:
        with open(os.path.join(output_directory, "evaluation_trajectories.csv"), "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(trajectory_rows[0]))
            writer.writeheader(); writer.writerows(trajectory_rows)
    return output_directory


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--seeds", type=int, nargs="+", default=(11, 23, 37))
    parser.add_argument("--condition", choices=("low", "reference", "high"), default="reference",
                        help="Local pollutant severity scenario; held constant across conditions.")
    parser.add_argument("--external-condition", choices=("favorable", "reference", "adverse", "extreme"),
                        default="adverse", help="Synthetic external CO2 pathway; not a forecast.")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    print(run_experiment(args.episodes, tuple(args.seeds), args.condition,
                         args.external_condition, args.output))


if __name__ == "__main__":
    main()

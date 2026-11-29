"""Compare homogeneous and rotated heterogeneous regional reward priorities."""
from __future__ import annotations

import csv
import json
import random
import statistics
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

from study_3_pollutant_dynamics.agents import TabularQLearner
from study_3_pollutant_dynamics.dqn_agent import encode_dqn_observation
from study_3_pollutant_dynamics.integrated_environment_v2 import ACTION_NAMES_V2
from study_3_pollutant_dynamics.mappo_agent import MAPPOAgent
from study_3_pollutant_dynamics.marl_controlled_learning_experiment import baseline_action
from study_3_pollutant_dynamics.marl_reward_scale_learning_experiment import (
    CALIBRATION_SEEDS,
    EVAL_SEEDS,
    GAMMA,
    PPO_SETTINGS,
    SEEDS,
    transition_terms,
    write_csv,
)
from study_3_pollutant_dynamics.ppo_agent import PPOAgent
from study_3_pollutant_dynamics.rl_formulation_v2 import make_reward_function_v2
from study_3_pollutant_dynamics.run_training import _make_environment_v2


ROOT = Path(__file__).resolve().parent
SCALE_SOURCE = ROOT / "results" / "marl_reward_scale_learning_20261128_121601" / "settings.json"
OUTPUT = ROOT / "results" / f"marl_heterogeneous_objectives_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
MAX_TRAINING_EPISODES = 1100
TRAINING_INTERACTION_BUDGET = 40_000
HORIZON = 40
TRAINING_SCENARIO = {"episode_years": HORIZON, "income_retention_fraction": 0.6,
                     "local_pollution_scenario": "reference", "co2_external_condition": "adverse"}
BASELINES = ("maintain", "development_only", "prevention_only", "cleanup_only",
             "balanced_mitigation", "threshold_based")
PROFILES = {
    "economic_development": {"economic": 0.70, "environment": 0.20, "finance": 0.10},
    "environmental_sustainability": {"economic": 0.20, "environment": 0.70, "finance": 0.10},
    "financial_accumulation": {"economic": 0.25, "environment": 0.25, "finance": 0.50},
    "balanced": {"economic": 0.45, "environment": 0.45, "finance": 0.10},
    "homogeneous_team_mean": {"economic": 0.40, "environment": 0.40, "finance": 0.20},
}
HETEROGENEOUS_PROFILE_NAMES = ("economic_development", "environmental_sustainability",
                               "financial_accumulation", "balanced")
BALANCED_TEAM_MEAN = {"economic": 0.40, "environment": 0.40, "finance": 0.20}
REGIONS = ("Northeast", "Midwest", "South", "West")


def make_env(horizon: int = HORIZON):
    settings = dict(TRAINING_SCENARIO, episode_years=horizon)
    _, environment = _make_environment_v2("reference", settings)
    return environment


def finance_normalization_scale() -> float:
    changes = []
    for policy in BASELINES:
        for seed in CALIBRATION_SEEDS:
            environment = make_env()
            observations = environment.reset(seed)
            while True:
                masks = environment.get_action_masks()
                actions = [baseline_action(policy, observations[index], masks[index])
                           for index in range(len(observations))]
                next_observations, terminated, truncated, _ = environment.step(actions)
                changes.extend(abs(float(after["currency"] - before["currency"]))
                               for before, after in zip(observations, next_observations))
                observations = next_observations
                if terminated or truncated:
                    break
    return float(np.quantile(changes, 0.95))


def preference_map(rotation: int | None) -> list[str]:
    if rotation is None:
        return ["homogeneous_team_mean"] * len(REGIONS)
    names = list(HETEROGENEOUS_PROFILE_NAMES)
    return [names[(region + rotation) % len(names)] for region in range(len(REGIONS))]


def component_scores(observations, next_observations, info, scales, finance_scale):
    terms = transition_terms(observations, next_observations, info)
    global_delta = float(next_observations[0]["global_risk"] - observations[0]["global_risk"])
    scores = []
    for index, (before, after) in enumerate(zip(observations, next_observations)):
        economic = float(after["EDI"] - before["EDI"]) / scales["edi_change"]
        environmental = -0.5 * float(after["regional_risk"] - before["regional_risk"]) / scales["regional_risk_change"]
        environmental -= 0.5 * global_delta / scales["global_risk_change"]
        finance = float(after["currency"] - before["currency"]) / finance_scale
        scores.append({"economic": economic, "environment": environmental, "finance": finance,
                       "new_regional_collapse": bool(terms["rcollapse"][index])})
    return scores


def objective_rewards(scores, preferences, info):
    rewards = []
    for score, profile_name in zip(scores, preferences):
        weights = PROFILES[profile_name]
        reward = sum(weights[name] * score[name] for name in ("economic", "environment", "finance"))
        reward -= 10.0 * int(score["new_regional_collapse"])
        reward -= 20.0 * int(bool(info["global_collapse"]["collapsed"]))
        rewards.append(float(reward))
    return rewards


def make_agents(algorithm: str, seed: int, environment):
    options = PPO_SETTINGS
    if algorithm == "ippo":
        encoder = lambda observation: encode_dqn_observation(observation, environment.state_bin_edges)
        return [PPOAgent(len(environment.state_bin_edges), len(ACTION_NAMES_V2), seed * 10 + index,
                         options["learning_rate"], GAMMA, options["gae_lambda"], options["clip_ratio"],
                         options["entropy_coefficient"], options["value_coefficient"],
                         options["update_epochs"], options["minibatch_size"], options["hidden_size"], encoder)
                for index in range(len(REGIONS))]
    return [MAPPOAgent(len(environment.state_bin_edges), len(REGIONS), len(ACTION_NAMES_V2), seed * 10,
                       options["learning_rate"], GAMMA, options["gae_lambda"], options["clip_ratio"],
                       options["entropy_coefficient"], options["value_coefficient"],
                       options["update_epochs"], options["minibatch_size"], options["hidden_size"])]


def train(algorithm: str, seed: int, preferences: list[str], label: str, scales: dict,
          finance_scale: float):
    import torch

    torch.set_num_threads(1)
    rng = random.Random(seed)
    environment = make_env()
    agents = make_agents(algorithm, seed, environment)
    history = []
    started = time.perf_counter()
    episode = 0
    total_interactions = 0
    while total_interactions < TRAINING_INTERACTION_BUDGET:
        episode += 1
        if episode > MAX_TRAINING_EPISODES:
            raise RuntimeError(f"{algorithm} {label} seed {seed} exceeded episode cap before interaction budget")
        episode_seed = rng.randrange(1_000_000)
        observations = environment.reset(episode_seed)
        done = False
        reward_totals = [0.0] * len(REGIONS)
        action_counts = [Counter() for _ in REGIONS]
        component_totals = Counter()
        years = 0
        while not done:
            masks = environment.get_action_masks()
            if algorithm == "mappo":
                numerical = [environment.encode_agent_observation(observation) for observation in observations]
                states, indices, logps, values, saved_masks = agents[0].act(numerical, masks)
            else:
                decisions = [agent.act(observations[index], masks[index])
                             for index, agent in enumerate(agents)]
                indices = [decision[1] for decision in decisions]
            actions = [ACTION_NAMES_V2[index] for index in indices]
            next_observations, terminated, truncated, info = environment.step(actions)
            done = terminated or truncated
            components = component_scores(observations, next_observations, info, scales, finance_scale)
            rewards = objective_rewards(components, preferences, info)
            for index, reward in enumerate(rewards):
                reward_totals[index] += reward
                action_counts[index][actions[index]] += 1
            for index, component in enumerate(components):
                profile_weights = PROFILES[preferences[index]]
                for key in ("economic", "environment", "finance"):
                    component_totals[f"{REGIONS[index]}_{key}"] += profile_weights[key] * component[key]
            if algorithm == "mappo":
                active = [bool(observation["active"]) for observation in observations]
                agents[0].remember(states, indices, rewards, logps, values, saved_masks, active, done)
            else:
                for index, (agent, decision) in enumerate(zip(agents, decisions)):
                    state, action_index, logp, value, action_mask = decision
                    agent.remember(state, action_index, rewards[index], logp, value, done, action_mask)
            observations = next_observations
            years += 1
        for agent in agents:
            agent.update()
        history.append({
            "algorithm": algorithm, "condition": label, "training_seed": seed,
            "episode": episode, "episode_seed": episode_seed, "episode_years": years,
            "cumulative_environment_year_interactions": total_interactions + years,
            "global_collapsed": bool(info["global_collapse"]["collapsed"]),
            "mean_cumulative_agent_reward": statistics.mean(reward_totals),
            "mitigation_action_fraction": sum(count for regional in action_counts for action, count in regional.items()
                                              if action.startswith("mitigate_")) / (len(REGIONS) * years),
            "development_action_fraction": sum(count for regional in action_counts for action, count in regional.items()
                                                if action.startswith("develop_")) / (len(REGIONS) * years),
            **{f"rewarded_component_{key}": value for key, value in component_totals.items()},
        })
        total_interactions += years
        if episode % 200 == 0:
            print(f"{algorithm} {label} seed {seed} episode {episode}", flush=True)
    return agents, history, time.perf_counter() - started


def evaluate(algorithm: str, agents, training_seed: int, seed: int, preferences: list[str], label: str,
             scales: dict, finance_scale: float):
    environment = make_env()
    observations = environment.reset(seed)
    done = False
    trace, transfers = [], []
    actions_by_region = [Counter() for _ in REGIONS]
    reward_sums = [0.0] * len(REGIONS)
    sustainable_years = 0
    final_info = None
    while not done:
        masks = environment.get_action_masks()
        if algorithm == "mappo":
            numeric = [environment.encode_agent_observation(observation) for observation in observations]
            indices = agents[0].select_actions(numeric, masks, deterministic=True)
        else:
            indices = [agent.select_action(observations[index], deterministic=True, valid_actions=masks[index])
                       for index, agent in enumerate(agents)]
        actions = [ACTION_NAMES_V2[index] for index in indices]
        next_observations, terminated, truncated, info = environment.step(actions)
        done = terminated or truncated
        components = component_scores(observations, next_observations, info, scales, finance_scale)
        rewards = objective_rewards(components, preferences, info)
        reward_sums = [total + reward for total, reward in zip(reward_sums, rewards)]
        sustainable_years += int(info["global_risk"] < .65 and all(risk < .75 for risk in info["regional_risk"])
                                 and not any(row["collapsed"] for row in info["regional_collapse"]))
        for index, action in enumerate(actions):
            actions_by_region[index][action] += 1
            economy = info["regional_economy"][index]
            pollution = info["stocks"]
            transfer_info = info.get("transfer", {})
            donor_ledger = {row.get("donor"): row for row in transfer_info.get("ledger", [])}
            donor_row = donor_ledger.get(index, {})
            received = sum(row.get("recipient_credit", 0.0) for row in transfer_info.get("ledger", [])
                           if row.get("recipient") == index and row.get("accepted"))
            trace.append({
                "algorithm": algorithm, "condition": label, "reward_profile": preferences[index],
                "training_seed": training_seed, "evaluation_seed": seed,
                "year": info["step"], "region": REGIONS[index], "action": action,
                "EDI": economy["EDI"], "currency": economy["currency"],
                "development_spending": economy["development_cost"],
                "mitigation_spending": economy["investment_cost"],
                "transfer_sent": donor_row.get("amount", 0.0), "transfer_received": received,
                "PM2.5_ug_m3": pollution["PM2.5"][index], "CO2_ppm": pollution["CO2"],
                "nitrate_mg_N_L": 1000 * pollution["Nitrate-N"][index] / environment.config.nitrate["water_volume_m3"],
                "lead_total_kg": pollution["Lead"][index],
                "regional_risk": info["regional_risk"][index], "global_risk": info["global_risk"],
                "regional_collapsed": info["regional_collapse"][index]["collapsed"],
                "global_collapsed": info["global_collapse"]["collapsed"],
            })
        for row in info.get("transfer", {}).get("ledger", []):
            transfers.append({"algorithm": algorithm, "condition": label, "training_seed": training_seed,
                              "evaluation_seed": seed, "year": info["step"], **row})
        observations = next_observations
        final_info = info
    years = int(final_info["step"])
    final_rows = [row for row in trace if row["year"] == years]
    collapse_year = next((row["year"] for row in trace if row["global_collapsed"]), None)
    summary = {
        "algorithm": algorithm, "condition": label, "training_seed": training_seed,
        "evaluation_seed": seed, "years_observed": years,
        "global_collapsed": bool(final_info["global_collapse"]["collapsed"]),
        "global_collapse_year": collapse_year,
        "final_mean_EDI": statistics.mean(row["EDI"] for row in final_rows),
        "final_min_EDI": min(row["EDI"] for row in final_rows),
        "regional_EDI_gini": gini([row["EDI"] for row in final_rows]),
        "final_global_risk": final_info["global_risk"],
        "peak_global_risk": max(row["global_risk"] for row in trace),
        "mitigation_action_fraction": sum(count for regional in actions_by_region for action, count in regional.items()
                                          if action.startswith("mitigate_")) / (len(REGIONS) * years),
        "development_action_fraction": sum(count for regional in actions_by_region for action, count in regional.items()
                                            if action.startswith("develop_")) / (len(REGIONS) * years),
        "development_spending_total": sum(row["development_spending"] for row in trace),
        "mitigation_spending_total": sum(row["mitigation_spending"] for row in trace),
        "transfer_sent_total": sum(row.get("amount", 0.0) for row in transfers
                                    if row["training_seed"] == training_seed and row["evaluation_seed"] == seed),
        "transfer_received_total": sum(row.get("recipient_credit", 0.0) for row in transfers
                                        if row["training_seed"] == training_seed and row["evaluation_seed"] == seed),
        "sustainable_state_coverage": sustainable_years / max(1, years),
        "action_counts_by_region": json.dumps([dict(counts) for counts in actions_by_region], sort_keys=True),
        "cumulative_objective_reward_by_region": json.dumps(reward_sums),
    }
    return summary, trace, transfers


def gini(values):
    x = np.sort(np.maximum(np.asarray(values, dtype=float), 0))
    if len(x) == 0 or x.sum() == 0:
        return 0.0
    return float((2 * np.dot(np.arange(1, len(x) + 1), x) / (len(x) * x.sum())) - (len(x) + 1) / len(x))


def train_configurations(scales, finance_scale):
    summaries, trajectories, transfers, histories, timings = [], [], [], [], []
    conditions = [("homogeneous_balanced", None)] + [(f"heterogeneous_rotation_{rotation}", rotation)
                                                         for rotation in range(4)]
    for algorithm in ("ippo", "mappo"):
        for label, rotation in conditions:
            preferences = preference_map(rotation)
            for seed in SEEDS:
                print(f"START {algorithm} {label} seed {seed}", flush=True)
                agents, history, elapsed = train(algorithm, seed, preferences, label, scales, finance_scale)
                histories.extend(history)
                interactions = sum(row["episode_years"] for row in history)
                timings.append({"algorithm": algorithm, "condition": label, "training_seed": seed,
                                "episodes": len(history), "interaction_budget": TRAINING_INTERACTION_BUDGET,
                                "interaction_overshoot": interactions - TRAINING_INTERACTION_BUDGET,
                                "environment_year_interactions": interactions,
                                "training_seconds": elapsed})
                model_dir = OUTPUT / "models" / algorithm / label / f"seed_{seed}"
                model_dir.mkdir(parents=True)
                if algorithm == "ippo":
                    for region, agent in enumerate(agents):
                        agent.save(model_dir / f"region_{region}.pt")
                else:
                    import torch
                    torch.save({"actors": agents[0].actors.state_dict(), "critic": agents[0].critic.state_dict()},
                               model_dir / "region_0.pt")
                for evaluation_seed in EVAL_SEEDS:
                    summary, trace, transfer_rows = evaluate(algorithm, agents, seed, evaluation_seed, preferences,
                                                              label, scales, finance_scale)
                    summary["training_seed"] = seed
                    summaries.append(summary)
                    trajectories.extend(trace)
                    transfers.extend(transfer_rows)
                print(f"DONE {algorithm} {label} seed {seed}", flush=True)
                write_csv(OUTPUT / "evaluation_summary.csv", summaries)
                write_csv(OUTPUT / "evaluation_trajectories.csv", trajectories)
                write_csv(OUTPUT / "financial_transfers.csv", transfers)
                write_csv(OUTPUT / "training_history.csv", histories)
                write_csv(OUTPUT / "training_summary.csv", timings)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=False)
    source = json.loads(SCALE_SOURCE.read_text(encoding="utf-8"))
    scales = source["normalization_scales"]
    finance_scale = finance_normalization_scale()
    settings = {
        "objective": "Evaluate heterogeneous regional priorities against a homogeneous balanced team.",
        "environment": "Frozen Study 3 v2 adverse external CO2, local reference, 40-year episodes",
        "interaction_budget_environment_years": TRAINING_INTERACTION_BUDGET,
        "maximum_episodes_to_reach_budget": MAX_TRAINING_EPISODES, "training_seeds": list(SEEDS),
        "held_out_evaluation_seeds": list(EVAL_SEEDS), "calibration_seeds": list(CALIBRATION_SEEDS),
        "algorithms": ["IPPO", "MAPPO"], "reward_formulation": "P95-normalized component scores with fixed collapse penalties",
        "normalization_scales_frozen_from": str(SCALE_SOURCE), "normalization_scales": scales,
        "finance_normalization_p95_absolute_delta_currency": finance_scale,
        "finance_calibration_method": "95th percentile of absolute annual regional currency changes under six deterministic baselines across the designated calibration seeds; frozen before training/evaluation.",
        "equations": {
            "economic": "(EDI_next - EDI_previous) / frozen_p95_EDI_change",
            "environment": "-0.5*(regional_risk_change/frozen_p95_regional_risk_change) - 0.5*(global_risk_change/frozen_p95_global_risk_change)",
            "finance": "(currency_next - currency_previous) / calibration_p95_absolute_currency_change",
            "regional_reward": "w_economic*economic + w_environment*environment + w_finance*finance - 10*new_regional_collapse - 20*global_collapse",
        "homogeneous_weights": BALANCED_TEAM_MEAN,
            "heterogeneous_mean_weights": BALANCED_TEAM_MEAN,
        },
        "profiles": PROFILES,
        "rotations": {str(rotation): dict(zip(REGIONS, preference_map(rotation))) for rotation in range(4)},
        "environment_modified": False, "action_space_modified": False,
        "observation_space_modified": False, "policy_execution": "decentralized actors; MAPPO critic centralized during training only",
        "budget_note": "All conditions use a fixed 40,000 environment-year interaction budget per seed. Episodes run to global collapse or the 40-year time limit; final-episode overshoot is at most 39 environment-year interactions and actual totals are logged.",
    }
    (OUTPUT / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    train_configurations(scales, finance_scale)
    print(f"Saved heterogeneous objective experiment to {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()

"""Matched-budget IPPO/MAPPO observation ablation on frozen Study 3 v2."""
from __future__ import annotations

import csv
import json
import os
import random
import statistics
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

from study_3_pollutant_dynamics.integrated_environment_v2 import ACTION_NAMES_V2
from study_3_pollutant_dynamics.mappo_agent import MAPPOAgent
from study_3_pollutant_dynamics.marl_controlled_learning_experiment import baseline_action
from study_3_pollutant_dynamics.marl_reward_scale_learning_experiment import (
    GAMMA, PPO_SETTINGS, SEEDS, EVAL_SEEDS, write_csv,
)
from study_3_pollutant_dynamics.ppo_agent import PPOAgent
from study_3_pollutant_dynamics.rl_formulation_v2 import STATE_BIN_EDGES_V2, encode_dqn_observation_v2
from study_3_pollutant_dynamics.run_training import _make_environment_v2

ROOT = Path(__file__).resolve().parent
SCALE_SOURCE = ROOT / "results" / "marl_reward_scale_learning_20261128_121601" / "settings.json"
OUTPUT = Path(os.environ.get(
    "STUDY3_MARL_INFO_OUTPUT",
    str(ROOT / "results" / f"marl_information_availability_{datetime.now().strftime('%Y%m%d_%H%M%S')}"),
))
HORIZON = 40
INTERACTION_BUDGET = 40_000
MAX_EPISODES = 1_100
ENV_SETTINGS = {"episode_years": HORIZON, "income_retention_fraction": 0.60,
                "local_pollution_scenario": "reference", "co2_external_condition": "adverse"}
REGIONS = ("Northeast", "Midwest", "South", "West")
# Two adjacent/nearby regional peers per region, fixed before training.
NEIGHBORS = ((1, 2), (0, 2), (1, 3), (1, 2))
PROFILES = ("local_only", "local_plus_global_pollution", "local_plus_neighbor_information")
BASE_LOCAL_FEATURES = tuple(
    key for key in STATE_BIN_EDGES_V2 if key not in ("CO2_ppm", "global_risk")
)
NEIGHBOR_FEATURES = ("neighbor_1_EDI", "neighbor_1_regional_risk",
                     "neighbor_2_EDI", "neighbor_2_regional_risk")
PROFILE_BINS = {
    "local_only": {key: STATE_BIN_EDGES_V2[key] for key in BASE_LOCAL_FEATURES},
    "local_plus_global_pollution": dict(STATE_BIN_EDGES_V2),
    "local_plus_neighbor_information": {
        **{key: STATE_BIN_EDGES_V2[key] for key in BASE_LOCAL_FEATURES},
        "neighbor_1_EDI": STATE_BIN_EDGES_V2["EDI"],
        "neighbor_1_regional_risk": STATE_BIN_EDGES_V2["regional_risk"],
        "neighbor_2_EDI": STATE_BIN_EDGES_V2["EDI"],
        "neighbor_2_regional_risk": STATE_BIN_EDGES_V2["regional_risk"],
    },
}
BASELINES = ("maintain", "development_only", "prevention_only", "cleanup_only",
             "balanced_mitigation", "threshold_based")


def make_env():
    _, environment = _make_environment_v2("reference", dict(ENV_SETTINGS))
    return environment


def observation_views(observations):
    views = {profile: [] for profile in PROFILES}
    for region, observation in enumerate(observations):
        local = {key: observation[key] for key in BASE_LOCAL_FEATURES}
        views["local_only"].append(local)
        views["local_plus_global_pollution"].append(dict(observation))
        neighbor = dict(local)
        for slot, peer_index in enumerate(NEIGHBORS[region], start=1):
            peer = observations[peer_index]
            neighbor[f"neighbor_{slot}_EDI"] = peer["EDI"]
            neighbor[f"neighbor_{slot}_regional_risk"] = peer["regional_risk"]
        views["local_plus_neighbor_information"].append(neighbor)
    return views


def encode_view(profile, observation):
    return encode_dqn_observation_v2(observation, PROFILE_BINS[profile])


def make_agents(algorithm, profile, seed, environment):
    options = PPO_SETTINGS
    actor_size = len(PROFILE_BINS[profile])
    if algorithm == "ippo":
        return [PPOAgent(actor_size, len(ACTION_NAMES_V2), seed * 10 + i,
                         options["learning_rate"], GAMMA, options["gae_lambda"],
                         options["clip_ratio"], options["entropy_coefficient"],
                         options["value_coefficient"], options["update_epochs"],
                         options["minibatch_size"], options["hidden_size"], lambda x: x)
                for i in range(len(REGIONS))]
    return [MAPPOAgent(actor_size, len(REGIONS), len(ACTION_NAMES_V2), seed * 10,
                      options["learning_rate"], GAMMA, options["gae_lambda"],
                      options["clip_ratio"], options["entropy_coefficient"],
                      options["value_coefficient"], options["update_epochs"],
                      options["minibatch_size"], options["hidden_size"],
                      critic_state_size=len(environment.state_bin_edges))]


def global_normalized_reward(observations, next_observations, info, scales):
    newly_collapsed = [bool(info["regional_collapse"][i]["collapsed"])
                       and bool(observations[i]["active"])
                       for i in range(len(observations))]
    local = [
        (float(after["EDI"] - before["EDI"]) / scales["edi_change"]
         - float(after["regional_risk"] - before["regional_risk"]) / scales["regional_risk_change"]
         - 10.0 * int(newly_collapsed[i]))
        for i, (before, after) in enumerate(zip(observations, next_observations))
    ]
    global_delta = float(next_observations[0]["global_risk"] - observations[0]["global_risk"])
    global_reward = statistics.mean(local) - global_delta / scales["global_risk_change"]
    if info["global_collapse"]["collapsed"]:
        global_reward -= 20.0
    return [global_reward] * len(local)


def train(algorithm, profile, seed, scales):
    import torch
    torch.set_num_threads(1)
    rng = random.Random(seed)
    environment = make_env()
    agents = make_agents(algorithm, profile, seed, environment)
    history, total_interactions, episode = [], 0, 0
    started = time.perf_counter()
    while total_interactions < INTERACTION_BUDGET:
        episode += 1
        if episode > MAX_EPISODES:
            raise RuntimeError(f"Interaction budget not reached: {algorithm} {profile} seed {seed}")
        episode_seed = rng.randrange(1_000_000)
        observations = environment.reset(episode_seed)
        done, years = False, 0
        action_counts = Counter()
        while not done:
            views = observation_views(observations)[profile]
            actor_states = [encode_view(profile, view) for view in views]
            masks = environment.get_action_masks()
            if algorithm == "mappo":
                critic_states = [environment.encode_agent_observation(view) for view in observations]
                decision = agents[0].act(actor_states, masks, critic_observations=critic_states)
                states, indices, logps, values, saved_masks, stored_critic_states = decision
            else:
                decisions = [agents[i].act(actor_states[i], masks[i]) for i in range(len(REGIONS))]
                states = [item[0] for item in decisions]
                indices = [item[1] for item in decisions]
            actions = [ACTION_NAMES_V2[index] for index in indices]
            next_observations, terminated, truncated, info = environment.step(actions)
            done = terminated or truncated
            rewards = global_normalized_reward(observations, next_observations, info, scales)
            for action in actions:
                action_counts[action] += 1
            if algorithm == "mappo":
                active = [bool(observation["active"]) for observation in observations]
                agents[0].remember(states, indices, rewards, logps, values, saved_masks,
                                   active, done, stored_critic_states)
            else:
                for i, decision in enumerate(decisions):
                    agents[i].remember(decision[0], decision[1], rewards[i], decision[2],
                                       decision[3], done, decision[4])
            observations = next_observations
            years += 1
        for agent in agents:
            agent.update()
        total_interactions += years
        history.append({
            "algorithm": algorithm, "information_profile": profile, "training_seed": seed,
            "episode": episode, "episode_seed": episode_seed, "episode_years": years,
            "cumulative_environment_year_interactions": total_interactions,
            "global_collapsed": bool(info["global_collapse"]["collapsed"]),
            "mitigation_action_fraction": sum(v for k, v in action_counts.items() if k.startswith("mitigate_")) / (4 * years),
            "development_action_fraction": sum(v for k, v in action_counts.items() if k.startswith("develop_")) / (4 * years),
            "unique_actor_states": sum(len(agent.training_states) for agent in agents),
        })
        if episode % 200 == 0:
            print(f"{algorithm} {profile} seed {seed} episode {episode}", flush=True)
    elapsed = time.perf_counter() - started
    return agents, history, {"algorithm": algorithm, "information_profile": profile,
        "training_seed": seed, "episodes": episode, "budget": INTERACTION_BUDGET,
        "actual_environment_year_interactions": total_interactions,
        "interaction_overshoot": total_interactions - INTERACTION_BUDGET,
        "training_seconds": elapsed,
        "unique_actor_states": sum(len(agent.training_states) for agent in agents)}


def evaluate_policy(algorithm, agents, profile, training_seed, evaluation_seed):
    environment = make_env()
    observations = environment.reset(evaluation_seed)
    done, years = False, 0
    trace, action_counts = [], [Counter() for _ in REGIONS]
    while not done:
        views = observation_views(observations)[profile]
        actor_states = [encode_view(profile, view) for view in views]
        masks = environment.get_action_masks()
        if algorithm == "mappo":
            indices = agents[0].select_actions(actor_states, masks, deterministic=True)
        else:
            indices = [agents[i].select_action(actor_states[i], deterministic=True, valid_actions=masks[i])
                       for i in range(len(REGIONS))]
        actions = [ACTION_NAMES_V2[index] for index in indices]
        next_observations, terminated, truncated, info = environment.step(actions)
        done = terminated or truncated
        for i, action in enumerate(actions):
            action_counts[i][action] += 1
            economy = info["regional_economy"][i]
            trace.append({"algorithm": algorithm, "information_profile": profile,
                "training_seed": training_seed, "evaluation_seed": evaluation_seed,
                "year": info["step"], "region": REGIONS[i], "action": action,
                "EDI": economy["EDI"], "currency": economy["currency"],
                "development_spending": economy["development_cost"],
                "mitigation_spending": economy["investment_cost"],
                "global_risk": info["global_risk"], "regional_risk": info["regional_risk"][i],
                "CO2_ppm": info["stocks"]["CO2"],
                "global_collapsed": info["global_collapse"]["collapsed"],
                "regional_collapsed": info["regional_collapse"][i]["collapsed"]})
        observations = next_observations
        years += 1
    final = [row for row in trace if row["year"] == years]
    summary = {"algorithm": algorithm, "information_profile": profile,
        "training_seed": training_seed, "evaluation_seed": evaluation_seed,
        "years_observed": years, "global_collapsed": bool(info["global_collapse"]["collapsed"]),
        "global_collapse_year": years if info["global_collapse"]["collapsed"] else None,
        "final_mean_EDI": statistics.mean(row["EDI"] for row in final),
        "final_EDI_gini": gini([row["EDI"] for row in final]),
        "final_global_risk": info["global_risk"],
        "peak_global_risk": max(row["global_risk"] for row in trace),
        "mitigation_action_fraction": sum(v for row in action_counts for k, v in row.items()
                                          if k.startswith("mitigate_")) / (4 * years),
        "development_action_fraction": sum(v for row in action_counts for k, v in row.items()
                                            if k.startswith("develop_")) / (4 * years),
        "development_spending_total": sum(row["development_spending"] for row in trace),
        "mitigation_spending_total": sum(row["mitigation_spending"] for row in trace),
        "action_counts_by_region": json.dumps([dict(c) for c in action_counts], sort_keys=True)}
    return summary, trace


def gini(values):
    values = np.sort(np.maximum(np.asarray(values, dtype=float), 0))
    if not len(values) or values.sum() == 0:
        return 0.0
    n = len(values)
    return float(2 * np.dot(np.arange(1, n + 1), values) / (n * values.sum()) - (n + 1) / n)


def evaluate_baselines():
    rows, trajectories = [], []
    for policy in BASELINES:
        for seed in EVAL_SEEDS:
            environment = make_env()
            observations = environment.reset(seed)
            done, counts, trace = False, [Counter() for _ in REGIONS], []
            while not done:
                masks = environment.get_action_masks()
                actions = [baseline_action(policy, observations[i], masks[i]) for i in range(4)]
                next_observations, terminated, truncated, info = environment.step(actions)
                done = terminated or truncated
                for i, action in enumerate(actions):
                    counts[i][action] += 1
                    trace.append({"policy": policy, "evaluation_seed": seed, "year": info["step"],
                        "region": REGIONS[i], "action": action,
                        "EDI": info["regional_economy"][i]["EDI"],
                        "regional_risk": info["regional_risk"][i], "global_risk": info["global_risk"]})
                observations = next_observations
            years = int(info["step"])
            final = [row for row in trace if row["year"] == years]
            rows.append({"policy": policy, "evaluation_seed": seed, "years_observed": years,
                "global_collapsed": bool(info["global_collapse"]["collapsed"]),
                "final_mean_EDI": statistics.mean(row["EDI"] for row in final),
                "final_global_risk": info["global_risk"],
                "peak_global_risk": max(row["global_risk"] for row in trace),
                "action_counts_by_region": json.dumps([dict(c) for c in counts], sort_keys=True)})
            trajectories.extend(trace)
    return rows, trajectories


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    scales = json.loads(SCALE_SOURCE.read_text(encoding="utf-8"))["normalization_scales"]
    env = make_env()
    full_features = tuple(env.state_bin_edges)
    profile_metadata = {}
    for profile in PROFILES:
        bins = PROFILE_BINS[profile]
        profile_metadata[profile] = {
            "actor_features": list(bins), "actor_input_dimension": len(bins),
            "discrete_state_count_upper_bound": int(np.prod([len(edges) + 1 for edges in bins.values()])),
            "mappo_critic_features_per_region": list(full_features),
            "mappo_critic_state_size_per_region": len(full_features),
            "mappo_critic_information": "Full current observations of all regions, identical across profiles and available only during training.",
        }
    settings = {
        "objective": "Test actor information availability and decentralized coordination.",
        "environment": "Frozen Study 3 v2; adverse synthetic external CO2; reference local pollutants; 40 years.",
        "environment_modified": False, "reward_modified": False, "action_space_modified": False,
        "reward_mode": "global", "reward_formulation": "P95-normalized original global reward",
        "reward_equation": "r_i = mean_j(Delta EDI_j / s_EDI - Delta regional_risk_j / s_regional - 10*new regional collapse_j) - Delta global_risk / s_global - 20*global collapse; same reward for every region",
        "normalization_scales_frozen_from": str(SCALE_SOURCE), "normalization_scales": scales,
        "profiles": profile_metadata,
        "neighbor_map": {REGIONS[i]: [REGIONS[j] for j in NEIGHBORS[i]] for i in range(4)},
        "training_seeds": list(SEEDS), "held_out_evaluation_seeds": list(EVAL_SEEDS),
        "interaction_budget_environment_years_per_run": INTERACTION_BUDGET,
        "algorithm_budget_comparison": "Matched 40,000 environment-year interactions per training seed and condition, maximum logged overshoot < 40.",
        "gamma": GAMMA, "algorithms": ["IPPO", "MAPPO"],
        "mappo_information_split": "Decentralized actors receive only their profile view. Centralized critic receives the full 19-feature observation for each of the four regions in every condition; this privileged training-only critic input is held constant across conditions. Evaluation executes actors only.",
        "deterministic_baselines": list(BASELINES),
    }
    settings_path = OUTPUT / "settings.json"
    if settings_path.exists():
        previous_settings = json.loads(settings_path.read_text(encoding="utf-8"))
        if previous_settings.get("objective") != settings["objective"]:
            raise ValueError("Output directory already contains a different experiment")
    else:
        settings_path.write_text(json.dumps(settings, indent=2), encoding="utf-8")

    def existing_rows(filename):
        path = OUTPUT / filename
        if not path.exists():
            return []
        with path.open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    all_history = existing_rows("training_history.csv")
    training_summary = existing_rows("training_summary.csv")
    evaluation_rows = existing_rows("evaluation_summary.csv")
    trajectories = existing_rows("evaluation_trajectories.csv")
    model_rows = existing_rows("model_index.csv")
    # Baseline runs share held-out environment seeds with all learned profiles.
    if not (OUTPUT / "deterministic_baselines.csv").exists():
        baseline_rows, baseline_traces = evaluate_baselines()
        write_csv(OUTPUT / "deterministic_baselines.csv", baseline_rows)
        write_csv(OUTPUT / "baseline_trajectories.csv", baseline_traces)
    for algorithm in ("ippo", "mappo"):
        for profile in PROFILES:
            for seed in SEEDS:
                already_done = any(row["algorithm"] == algorithm and row["information_profile"] == profile
                                   and int(row["training_seed"]) == seed for row in training_summary)
                if already_done:
                    print(f"SKIP completed {algorithm} {profile} seed {seed}", flush=True)
                    continue
                print(f"START {algorithm} {profile} seed {seed}", flush=True)
                agents, history, timing = train(algorithm, profile, seed, scales)
                all_history.extend(history)
                training_summary.append(timing)
                model_dir = OUTPUT / "models" / algorithm / profile / f"seed_{seed}"
                model_dir.mkdir(parents=True)
                if algorithm == "ippo":
                    for region, agent in enumerate(agents):
                        path = model_dir / f"region_{region}.pt"
                        agent.save(path)
                        model_rows.append({"algorithm": algorithm, "profile": profile,
                                           "training_seed": seed, "region": region, "path": str(path)})
                else:
                    import torch
                    path = model_dir / "centralized_critic_and_actors.pt"
                    torch.save({"actors": agents[0].actors.state_dict(),
                                "critic": agents[0].critic.state_dict()}, path)
                    model_rows.append({"algorithm": algorithm, "profile": profile,
                                       "training_seed": seed, "region": "all", "path": str(path)})
                for eval_seed in EVAL_SEEDS:
                    summary, trace = evaluate_policy(algorithm, agents, profile, seed, eval_seed)
                    evaluation_rows.append(summary)
                    trajectories.extend(trace)
                write_csv(OUTPUT / "training_history.csv", all_history)
                write_csv(OUTPUT / "training_summary.csv", training_summary)
                write_csv(OUTPUT / "evaluation_summary.csv", evaluation_rows)
                write_csv(OUTPUT / "evaluation_trajectories.csv", trajectories)
                write_csv(OUTPUT / "model_index.csv", model_rows)
                print(f"DONE {algorithm} {profile} seed {seed}", flush=True)
    print(f"Saved information-availability experiment to {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()

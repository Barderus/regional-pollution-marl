"""Matched IQL/IDQN-baseline PPO comparison on frozen Study 3 v2.

Run from repository root:
    python -u -m study_3_pollutant_dynamics.marl_ppo_experiment

IPPO is trained first for all reward modes, followed by MAPPO. Output is saved
to a new timestamped experiment folder and never overwrites prior results.
"""
from __future__ import annotations

import csv
import json
import random
import statistics
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from study_3_pollutant_dynamics.integrated_environment_v2 import ACTION_NAMES_V2
from study_3_pollutant_dynamics.mappo_agent import MAPPOAgent
from study_3_pollutant_dynamics.ppo_agent import PPOAgent
from study_3_pollutant_dynamics.rl_formulation_v2 import make_reward_function_v2
from study_3_pollutant_dynamics.rl_experiments import summarize_v2_episode_metrics
from study_3_pollutant_dynamics.run_training import _make_environment_v2

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / ("marl_ppo_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
REWARD_MODES = ("local", "global", "mixed")
SEEDS = (11, 23, 37)
EVAL_SEEDS = tuple(100000 + seed for seed in SEEDS)
EPISODES = 1000
HORIZON = 40
GAMMA = 0.95
LEARNING_RATE = 3e-4
GAE_LAMBDA = 0.95
CLIP_RATIO = 0.2
ENTROPY_COEFFICIENT = 0.01
VALUE_COEFFICIENT = 0.5
UPDATE_EPOCHS = 4
MINIBATCH_SIZE = 64
HIDDEN_SIZE = 128
REWARD_COEFFICIENTS = {"pollution_weight": 1.0, "mixed_local_weight": 0.7,
                       "regional_collapse_penalty": 10.0, "global_collapse_penalty": 20.0}


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def make_environment(co2_condition="adverse"):
    _, environment = _make_environment_v2("reference", {
        "episode_years": HORIZON,
        "income_retention_fraction": 0.6,
        "local_pollution_scenario": "reference",
        "co2_external_condition": co2_condition,
    })
    return environment


def build_agents(algorithm: str, env, seed: int):
    torch = __import__("torch")
    torch.set_num_threads(1)
    n_agents = len(env.regions)
    obs_size = len(env.state_bin_edges)
    action_count = len(env.action_names)
    if algorithm == "ippo":
        return [PPOAgent(obs_size, action_count, seed * 10 + region,
            learning_rate=LEARNING_RATE, discount_factor=GAMMA, gae_lambda=GAE_LAMBDA,
            clip_ratio=CLIP_RATIO, entropy_coefficient=ENTROPY_COEFFICIENT,
            value_coefficient=VALUE_COEFFICIENT, update_epochs=UPDATE_EPOCHS,
            minibatch_size=MINIBATCH_SIZE, hidden_size=HIDDEN_SIZE,
            state_encoder=env.encode_agent_observation) for region in range(n_agents)]
    torch.manual_seed(seed * 10)
    return MAPPOAgent(obs_size, n_agents, action_count, seed * 10,
        learning_rate=LEARNING_RATE, discount_factor=GAMMA, gae_lambda=GAE_LAMBDA,
        clip_ratio=CLIP_RATIO, entropy_coefficient=ENTROPY_COEFFICIENT,
        value_coefficient=VALUE_COEFFICIENT, update_epochs=UPDATE_EPOCHS,
        minibatch_size=MINIBATCH_SIZE, hidden_size=HIDDEN_SIZE)


def run_ippo_training(reward_mode: str, seed: int, histories: list, action_records: list):
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    env = make_environment()
    reward_fn = make_reward_function_v2(reward_mode, **REWARD_COEFFICIENTS)
    agents = build_agents("ippo", env, seed)
    episode_rng = random.Random(seed)
    total_steps = total_agent_decisions = total_active_decisions = 0
    started = time.perf_counter()
    for episode in range(1, EPISODES + 1):
        episode_seed = episode_rng.randrange(1_000_000)
        observations = env.reset(episode_seed)
        rewards_sum = [0.0] * len(agents)
        episode_steps = active_decisions = 0
        action_counts = Counter()
        finished = False
        while not finished:
            masks = env.get_action_masks()
            decisions = [agent.act(observations[region], masks[region])
                         for region, agent in enumerate(agents)]
            actions = [env.action_names[decision[1]] for decision in decisions]
            next_observations, terminated, truncated, info = env.step(actions)
            rewards = reward_fn(observations, actions, info, next_observations)
            finished = terminated or truncated
            for region, (agent, decision) in enumerate(zip(agents, decisions)):
                state, action, log_probability, value, action_mask = decision
                agent.remember(state, action, rewards[region], log_probability, value,
                               finished, action_mask)
                rewards_sum[region] += rewards[region]
                action_counts[(region, actions[region], "policy_sample")] += 1
                active_decisions += int(bool(observations[region]["active"]))
            observations = next_observations
            episode_steps += 1
        for agent in agents:
            agent.update()
        total_steps += episode_steps
        total_agent_decisions += episode_steps * len(agents)
        total_active_decisions += active_decisions
        histories.append({"algorithm": "ippo", "reward_mode": reward_mode,
            "training_seed": seed, "episode": episode, "episode_seed": episode_seed,
            "episode_years": episode_steps, "global_collapsed": bool(info["global_collapse"]["collapsed"]),
            "mean_cumulative_reward_per_region": statistics.mean(rewards_sum),
            "unique_training_states": sum(len(agent.training_states) for agent in agents)})
        for (region, action, source), count in action_counts.items():
            action_records.append({"algorithm": "ippo", "reward_mode": reward_mode,
                "training_seed": seed, "episode": episode, "region": region,
                "action": action, "selection_source": source, "count": count})
        if episode % 100 == 0:
            print("IPPO", reward_mode, "seed", seed, "episode", episode,
                  "years", round(statistics.mean(row["episode_years"] for row in histories[-100:]), 2), flush=True)
    elapsed = time.perf_counter() - started
    interactions = {"environment_steps": total_steps, "agent_action_decisions": total_agent_decisions,
                    "active_agent_decisions": total_active_decisions, "training_seconds": elapsed}
    return agents, env, interactions


def run_mappo_training(reward_mode: str, seed: int, histories: list, action_records: list):
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    env = make_environment()
    reward_fn = make_reward_function_v2(reward_mode, **REWARD_COEFFICIENTS)
    agent = build_agents("mappo", env, seed)
    episode_rng = random.Random(seed)
    total_steps = total_agent_decisions = total_active_decisions = 0
    started = time.perf_counter()
    for episode in range(1, EPISODES + 1):
        episode_seed = episode_rng.randrange(1_000_000)
        observations = env.reset(episode_seed)
        rewards_sum = [0.0] * len(env.regions)
        episode_steps = active_decisions = 0
        action_counts = Counter()
        finished = False
        while not finished:
            masks = env.get_action_masks()
            encoded = [env.encode_agent_observation(obs) for obs in observations]
            active = [bool(obs["active"]) for obs in observations]
            states, indices, logps, values, stored_masks = agent.act(encoded, masks)
            actions = [env.action_names[index] for index in indices]
            next_observations, terminated, truncated, info = env.step(actions)
            rewards = reward_fn(observations, actions, info, next_observations)
            finished = terminated or truncated
            agent.remember(states, indices, rewards, logps, values, stored_masks,
                           active, finished)
            for region, action in enumerate(actions):
                rewards_sum[region] += rewards[region]
                action_counts[(region, action, "policy_sample")] += 1
                active_decisions += int(active[region])
            observations = next_observations
            episode_steps += 1
        agent.update()
        total_steps += episode_steps
        total_agent_decisions += episode_steps * len(env.regions)
        total_active_decisions += active_decisions
        histories.append({"algorithm": "mappo", "reward_mode": reward_mode,
            "training_seed": seed, "episode": episode, "episode_seed": episode_seed,
            "episode_years": episode_steps, "global_collapsed": bool(info["global_collapse"]["collapsed"]),
            "mean_cumulative_reward_per_region": statistics.mean(rewards_sum),
            "unique_training_states": sum(len(states) for states in agent.training_states)})
        for (region, action, source), count in action_counts.items():
            action_records.append({"algorithm": "mappo", "reward_mode": reward_mode,
                "training_seed": seed, "episode": episode, "region": region,
                "action": action, "selection_source": source, "count": count})
        if episode % 100 == 0:
            print("MAPPO", reward_mode, "seed", seed, "episode", episode,
                  "years", round(statistics.mean(row["episode_years"] for row in histories[-100:]), 2), flush=True)
    elapsed = time.perf_counter() - started
    interactions = {"environment_steps": total_steps, "agent_action_decisions": total_agent_decisions,
                    "active_agent_decisions": total_active_decisions, "training_seconds": elapsed}
    return agent, env, interactions


def evaluate(algorithm, agents, env, reward_mode: str, training_seed: int):
    reward_fn = make_reward_function_v2(reward_mode, **REWARD_COEFFICIENTS)
    evaluation_seed = 100000 + training_seed
    observations = env.reset(evaluation_seed)
    trajectory = []
    action_counts = [Counter() for _ in env.regions]
    cumulative_rewards = [0.0] * len(env.regions)
    interactions = 0
    finished = False
    while not finished:
        masks = env.get_action_masks()
        if algorithm == "ippo":
            indices = [agent.select_action(observations[region], deterministic=True,
                                            valid_actions=masks[region])
                       for region, agent in enumerate(agents)]
        else:
            encoded = [env.encode_agent_observation(obs) for obs in observations]
            indices = agents.select_actions(encoded, masks, deterministic=True)
        actions = [env.action_names[index] for index in indices]
        next_observations, terminated, truncated, info = env.step(actions)
        rewards = reward_fn(observations, actions, info, next_observations)
        for region, action in enumerate(actions):
            action_counts[region][action] += 1
            cumulative_rewards[region] += rewards[region]
        trajectory.append(info)
        observations = next_observations
        interactions += 1
        finished = terminated or truncated

    summary = summarize_v2_episode_metrics(trajectory, env)
    years = len(trajectory)
    final = trajectory[-1]
    edi = [row["EDI"] for row in final["regional_economy"]]
    summary.update({
        "algorithm": algorithm, "reward_mode": reward_mode,
        "training_seed": training_seed, "evaluation_seed": evaluation_seed,
        "years": years, "global_collapsed": bool(final["global_collapse"]["collapsed"]),
        "regional_collapsed_any": any(x["collapsed"] for x in final["regional_collapse"]),
        "final_mean_EDI": statistics.mean(edi), "final_min_EDI": min(edi),
        "final_EDI_gini": sum(abs(x-y) for x in edi for y in edi) / (2*len(edi)*sum(edi)) if sum(edi) else 0.0,
        "final_global_risk": final["global_risk"],
        "peak_global_risk": max(item["global_risk"] for item in trajectory),
        "final_CO2_ppm": final["stocks"]["CO2"],
        "final_mean_PM2.5": statistics.mean(final["stocks"]["PM2.5"]),
        "final_mean_nitrate_mg_N_L": statistics.mean(1000*x/env.config.nitrate["water_volume_m3"] for x in final["stocks"]["Nitrate-N"]),
        "final_mean_lead_kg": statistics.mean(final["stocks"]["Lead"]),
        "mitigation_action_count": sum(c for counts in action_counts for a,c in counts.items() if a.startswith("mitigate_")),
        "mitigation_action_fraction": sum(c for counts in action_counts for a,c in counts.items() if a.startswith("mitigate_"))/(years*len(env.regions)),
        "development_action_count": sum(c for counts in action_counts for a,c in counts.items() if a.startswith("develop_")),
        "development_action_fraction": sum(c for counts in action_counts for a,c in counts.items() if a.startswith("develop_"))/(years*len(env.regions)),
        "cumulative_return_mean_region": statistics.mean(cumulative_rewards),
        "evaluation_environment_steps": interactions,
        "action_distribution": json.dumps([dict(counts) for counts in action_counts]),
    })
    rows = []
    for year, info in enumerate(trajectory, start=1):
        for region, econ in enumerate(info["regional_economy"]):
            rows.append({"algorithm": algorithm, "reward_mode": reward_mode,
                "training_seed": training_seed, "evaluation_seed": evaluation_seed,
                "year": year, "region": econ["region"], "action": econ["action"],
                "EDI": econ["EDI"], "currency": econ["currency"],
                "development_spending": econ["development_cost"],
                "mitigation_spending": econ["investment_cost"],
                "CO2_ppm": info["stocks"]["CO2"], "PM2.5_ug_m3": info["stocks"]["PM2.5"][region],
                "nitrate_mg_N_L": 1000*info["stocks"]["Nitrate-N"][region]/env.config.nitrate["water_volume_m3"],
                "lead_total_kg": info["stocks"]["Lead"][region],
                "regional_risk": info["regional_risk"][region], "global_risk": info["global_risk"],
                "active": not bool(info["regional_collapse"][region]["collapsed"]),
                "regional_collapsed": info["regional_collapse"][region]["collapsed"],
                "global_collapsed": info["global_collapse"]["collapsed"]})
    return summary, rows


def main():
    import torch
    torch.set_num_threads(1)
    RESULTS.mkdir(parents=True, exist_ok=False)
    settings = {
        "environment": "Frozen Study 3 v2; local reference, adverse external CO2, 40 years",
        "algorithms": ["ippo", "mappo"], "reward_modes": list(REWARD_MODES),
        "episodes_per_run": EPISODES, "training_seeds": list(SEEDS),
        "heldout_evaluation_seeds": list(EVAL_SEEDS), "gamma": GAMMA,
        "ppo": {"learning_rate": LEARNING_RATE, "gae_lambda": GAE_LAMBDA,
            "clip_ratio": CLIP_RATIO, "entropy_coefficient": ENTROPY_COEFFICIENT,
            "value_coefficient": VALUE_COEFFICIENT, "update_epochs": UPDATE_EPOCHS,
            "minibatch_size": MINIBATCH_SIZE, "hidden_size": HIDDEN_SIZE},
        "reward_coefficients": REWARD_COEFFICIENTS,
        "observation": "Per-region 18-dimensional numerical observation scaled by existing v2 encoder; no discretization.",
        "actions": list(ACTION_NAMES_V2),
        "ippo": "Each regional actor and critic sees only that agent's local numerical observation.",
        "mappo": "Each regional actor sees only its local numerical observation. One centralized critic sees the concatenated four regional observations and outputs one value per region during training; actors use no critic or other-region observation during execution.",
        "termination": "Global termination/truncation ends each agent's GAE trace. Regional collapse does not terminate the joint episode; inactive-region masks permit only maintain. IPPO's masked policy has zero actor entropy/gradient on the forced action. MAPPO explicitly excludes inactive rows from actor and entropy losses while retaining critic value training and pre-collapse return credit.",
        "budget_reporting": "Count environment step calls, total region-action decisions, active region-action decisions, wall training time, and realized throughput.",
    }
    (RESULTS / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    history, action_records, evaluations, trajectories, run_metrics = [], [], [], [], []
    for algorithm in ("ippo", "mappo"):
        for reward_mode in REWARD_MODES:
            for seed in SEEDS:
                print("START", algorithm.upper(), reward_mode, "seed", seed, flush=True)
                if algorithm == "ippo":
                    agents, env, budget = run_ippo_training(reward_mode, seed, history, action_records)
                else:
                    agents, env, budget = run_mappo_training(reward_mode, seed, history, action_records)
                eval_summary, eval_rows = evaluate(algorithm, agents, env, reward_mode, seed)
                budget.update({"algorithm": algorithm, "reward_mode": reward_mode,
                    "training_seed": seed, "training_episodes": EPISODES,
                    "training_environment_steps": budget["environment_steps"],
                    "training_agent_action_decisions": budget["agent_action_decisions"],
                    "training_active_agent_decisions": budget["active_agent_decisions"],
                    "environment_steps_per_second": budget["environment_steps"] / budget["training_seconds"],
                    "training_action_decisions_per_second": budget["agent_action_decisions"] / budget["training_seconds"]})
                eval_summary.update({k: budget[k] for k in ("training_episodes", "training_environment_steps",
                    "training_agent_action_decisions", "training_active_agent_decisions",
                    "training_seconds", "environment_steps_per_second",
                    "training_action_decisions_per_second")})
                run_metrics.append(budget)
                evaluations.append(eval_summary)
                trajectories.extend(eval_rows)
                model_dir = RESULTS / "models" / algorithm / reward_mode / f"seed_{seed}"
                model_dir.mkdir(parents=True, exist_ok=True)
                if algorithm == "ippo":
                    for region, agent in enumerate(agents):
                        agent.save(str(model_dir / f"region_{region}.pt"))
                else:
                    agents.save(str(model_dir / "mappo.pt"))
                print("DONE", algorithm.upper(), reward_mode, "seed", seed,
                    "steps", budget["environment_steps"], "seconds", round(budget["training_seconds"], 1),
                    "collapse", eval_summary["global_collapsed"], "years", eval_summary["years"],
                    "EDI", round(eval_summary["final_mean_EDI"], 2),
                    "mitigation", round(eval_summary["mitigation_action_fraction"], 3), flush=True)
                # Persist incrementally: an interruption cannot discard completed runs.
                write_csv(RESULTS / "training_history.csv", history)
                write_csv(RESULTS / "training_action_frequencies.csv", action_records)
                write_csv(RESULTS / "evaluation_summary.csv", evaluations)
                write_csv(RESULTS / "evaluation_trajectories.csv", trajectories)
                write_csv(RESULTS / "training_budgets.csv", run_metrics)
    print("Saved IPPO/MAPPO results to", RESULTS, flush=True)


if __name__ == "__main__":
    main()

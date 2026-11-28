"""Separate IQL initialization experiment from sustainable threshold-policy returns.

Run from repository root:
    python -u -m study_3_pollutant_dynamics.marl_threshold_initialization

Each agent's Q table receives Monte Carlo discounted returns for state-action
pairs visited by the deterministic threshold policy in adverse conditions.
Action visit counters start at zero so this tests value initialization without
artificially reducing the standard learning rate.
"""
from __future__ import annotations

import csv
import json
import random
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

from study_3_pollutant_dynamics.agents import TabularQLearner
from study_3_pollutant_dynamics.integrated_environment_v2 import ACTION_NAMES_V2
from study_3_pollutant_dynamics.marl_controlled_learning_experiment import (
    COEFFICIENTS, HORIZON, REWARD_MODE, baseline_action,
    mixed_reward_components, select_action_logged,
)
from study_3_pollutant_dynamics.marl_curriculum_experiment import (
    EVAL_SEEDS, GAMMA, SEEDS,
    evaluate, make_condition_env, write_csv,
)
from study_3_pollutant_dynamics.rl_formulation_v2 import make_state_encoder_v2
from study_3_pollutant_dynamics.train import save_q_table

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "marl_threshold_init_20261128"
EPISODES = 1000
ALPHA = 0.2


def threshold_demonstrations(encoder):
    """Estimate Q(s,a) from adverse threshold-policy Monte Carlo returns."""
    samples = defaultdict(list)
    demo_rows = []
    demo_seeds = [200000 + seed for seed in SEEDS]
    for demo_seed in demo_seeds:
        env, observations = make_condition_env("adverse", demo_seed)
        steps = []
        while True:
            masks = env.get_action_masks()
            states = [tuple(encoder(obs)) for obs in observations]
            actions = [baseline_action("threshold_based", observations[r], masks[r])
                       for r in range(len(observations))]
            action_indices = [ACTION_NAMES_V2.index(action) for action in actions]
            next_observations, terminated, truncated, info = env.step(actions)
            rewards, _ = mixed_reward_components(observations, info, next_observations, GAMMA)
            steps.append((states, action_indices, rewards))
            observations = next_observations
            if terminated or truncated:
                break
        returns = [0.0] * len(steps)
        running = [0.0] * len(steps[-1][2])
        for t in range(len(steps) - 1, -1, -1):
            running = [steps[t][2][r] + GAMMA * running[r] for r in range(len(running))]
            returns[t] = list(running)
        for t, (states, action_indices, rewards) in enumerate(steps):
            for region, (state, action_index) in enumerate(zip(states, action_indices)):
                samples[(region, state, action_index)].append(returns[t][region])
        demo_rows.append({"demonstration_seed": demo_seed, "years": len(steps),
                          "global_collapsed": bool(info["global_collapse"]["collapsed"]),
                          "threshold_actions": len(steps) * len(steps[0][0])})
    values = {}
    for (region, state, action), returns in samples.items():
        values.setdefault(region, {})[(state, action)] = statistics.mean(returns)
    return values, demo_rows


def epsilon_for(episode):
    return max(0.05, 0.05 ** ((episode - 1) / EPISODES))


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    settings = {
        "experiment": "Threshold-policy Monte Carlo Q initialization",
        "environment": "Frozen Study 3 v2; adverse external CO2 for demonstrations, training and evaluations",
        "algorithm": "IQL", "reward_mode": REWARD_MODE, "gamma": GAMMA,
        "alpha": ALPHA, "episodes_per_training_seed": EPISODES,
        "training_seeds": list(SEEDS), "heldout_evaluation_seeds": list(EVAL_SEEDS),
        "demonstration_seeds": [200000 + seed for seed in SEEDS],
        "initialization": "Initialize each demonstrated Q(s,a) to the mean discounted Monte Carlo return-to-go (gamma=.95) across deterministic adverse threshold-policy demonstrations. Unvisited actions stay zero. Reset action_visits counters to zero, preserving the standard learning-rate schedule.",
        "epsilon_schedule": "Same geometric 1.0 to 0.05 schedule over 1,000 global training episodes.",
        "training": "Adverse condition only; same observation encoder, discrete action set, reward and training budget as direct-adverse IQL control.",
    }
    (RESULTS / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    all_history, all_actions, all_eval, all_trajectories, all_coverage, all_demo, all_init = [], [], [], [], [], [], []
    for seed in SEEDS:
        env, _ = make_condition_env("adverse", seed)
        encoder = make_state_encoder_v2(env.state_bin_edges)
        values, demo_rows = threshold_demonstrations(encoder)
        all_demo.extend(demo_rows)
        agents = [TabularQLearner(len(ACTION_NAMES_V2), seed * 10 + r, ALPHA, GAMMA, 1.0)
                  for r in range(4)]
        for region, table in values.items():
            for (state, action), value in table.items():
                agents[region].q_values.setdefault(state, [0.0] * len(ACTION_NAMES_V2))[action] = value
                # Do not count demonstration observations as TD updates.
                agents[region].action_visits.setdefault((state, action), 0)
                all_init.append({"training_seed": seed, "region": region, "state": json.dumps(state),
                                 "action": ACTION_NAMES_V2[action], "initial_q_value": value})
        # Replace the optional field above with observed initialization size,
        # then train using the same seeded episode sequence and epsilon schedule.
        init_size = [len(values.get(r, {})) for r in range(4)]
        print("INITIALIZED", seed, "state-action pairs", init_size, flush=True)
        env, _ = make_condition_env("adverse", seed)
        episode_rng = random.Random(seed)
        episode_counts = Counter()
        started = time.perf_counter()
        for episode in range(1, EPISODES + 1):
            epsilon = epsilon_for(episode)
            for agent in agents:
                agent.epsilon = epsilon
            episode_seed = episode_rng.randrange(1_000_000)
            observations = env.reset(episode_seed)
            terminated = truncated = False
            years = 0
            while not (terminated or truncated):
                masks = env.get_action_masks()
                states = [tuple(encoder(obs)) for obs in observations]
                selected = [select_action_logged(agents[r], states[r], masks[r], epsilon)
                            for r in range(4)]
                actions = [ACTION_NAMES_V2[index] for index, source in selected]
                next_observations, terminated, truncated, info = env.step(actions)
                rewards, _ = mixed_reward_components(observations, info, next_observations, GAMMA)
                finished = terminated or truncated
                next_states = [tuple(encoder(obs)) for obs in next_observations]
                next_masks = [None] * 4 if finished else env.get_action_masks()
                for r, (action_index, source) in enumerate(selected):
                    agents[r].update(states[r], action_index, rewards[r], next_states[r], finished, next_masks[r])
                    episode_counts[(episode, r, ACTION_NAMES_V2[action_index], source)] += 1
                observations = next_observations
                years += 1
            all_history.append({"approach": "threshold_q_initialization", "training_seed": seed,
                "episode": episode, "episode_seed": episode_seed, "epsilon": epsilon,
                "episode_years": years, "global_collapsed": bool(info["global_collapse"]["collapsed"]),
                "unique_states": sum(len(agent.q_values) for agent in agents),
                "unique_state_action_pairs": sum(len(agent.action_visits) for agent in agents)})
            if episode % 100 == 0:
                print("TRAIN", seed, "episode", episode, "mean years",
                      round(statistics.mean(row["episode_years"] for row in all_history[-100:]), 2), flush=True)
        elapsed = time.perf_counter() - started
        for (episode, region, action, source), count in episode_counts.items():
            all_actions.append({"approach": "threshold_q_initialization", "training_seed": seed,
                "episode": episode, "region": region, "action": action,
                "selection_source": source, "selection_count": count})
        model_dir = RESULTS / "models" / f"seed_{seed}"
        model_dir.mkdir(parents=True, exist_ok=True)
        for region, agent in enumerate(agents):
            save_q_table(agent, str(model_dir / f"region_{region}.json"))
        eval_seed = 100000 + seed
        summary, traces = evaluate(agents, encoder, eval_seed,
                                   "threshold_q_initialization", "final_adverse", "adverse")
        summary["training_seed"] = seed
        summary["training_seconds"] = elapsed
        summary["initial_state_action_pairs"] = sum(init_size)
        all_eval.append(summary)
        all_trajectories.extend(traces)
        all_coverage.append({"training_seed": seed, "initialized_pairs": sum(init_size),
                             "initialized_states": sum(len({state for state, action in table})
                                                        for table in values.values()),
                             "demonstration_survival": all(row["years"] == HORIZON for row in demo_rows)})
        print("DONE", seed, "collapse", summary["global_collapsed"], "years", summary["years"],
              "EDI", round(summary["final_mean_EDI"], 2), "mitigation",
              round(summary["mitigation_action_fraction"], 3), "seconds", round(elapsed, 1), flush=True)
    write_csv(RESULTS / "training_history.csv", all_history)
    write_csv(RESULTS / "training_action_frequencies.csv", all_actions)
    write_csv(RESULTS / "evaluation_summary.csv", all_eval)
    write_csv(RESULTS / "evaluation_trajectories.csv", all_trajectories)
    write_csv(RESULTS / "initialization_coverage.csv", all_coverage)
    write_csv(RESULTS / "demonstrations.csv", all_demo)
    write_csv(RESULTS / "initial_q_values.csv", all_init)
    print("Saved threshold-initialization results to", RESULTS, flush=True)


if __name__ == "__main__":
    main()

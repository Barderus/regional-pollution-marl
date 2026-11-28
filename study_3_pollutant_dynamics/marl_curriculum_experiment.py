"""Matched-budget IQL curriculum comparison for Study 3 v2.

Run from repository root:
    python -u -m study_3_pollutant_dynamics.marl_curriculum_experiment

All experimental outputs go to a new dated folder. Environment dynamics,
reward, state encoder, action set, learning rate, gamma, epsilon schedule, total
training episodes, training seeds, and held-out evaluation seeds are shared.
Only the external CO2 condition sequence differs.
"""
from __future__ import annotations

import csv
import json
import math
import random
import statistics
import time
from collections import Counter
from pathlib import Path

from study_3_pollutant_dynamics.agents import TabularQLearner
from study_3_pollutant_dynamics.integrated_environment_v2 import ACTION_NAMES_V2
from study_3_pollutant_dynamics.marl_controlled_learning_experiment import (
    COEFFICIENTS, EPISODES, HORIZON, REWARD_MODE,
    baseline_action, make_env, mixed_reward_components, select_action_logged,
)
from study_3_pollutant_dynamics.rl_formulation_v2 import make_state_encoder_v2
from study_3_pollutant_dynamics.run_training import _make_environment_v2
from study_3_pollutant_dynamics.train import save_q_table

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "marl_curriculum_20261128_b"
SEEDS = (11, 23, 37)
EVAL_SEEDS = tuple(100000 + seed for seed in SEEDS)
GAMMA = 0.95
ALPHA = 0.2
CONDITIONS = {
    "direct_adverse": (("adverse", 1000),),
    "progressive_favorable_reference_adverse": (("favorable", 333), ("reference", 333), ("adverse", 334)),
    "reference_then_adverse": (("reference", 500), ("adverse", 500)),
}


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def make_condition_env(co2_condition: str, seed: int):
    _, env = _make_environment_v2(
        "reference",
        {"episode_years": HORIZON, "income_retention_fraction": 0.6,
         "local_pollution_scenario": "reference", "co2_external_condition": co2_condition},
    )
    return env, env.reset(seed)


def epsilon_for(episode: int) -> float:
    return max(0.05, (0.05 ** ((episode - 1) / EPISODES)))


def deterministic_threshold_trace(eval_seed: int):
    env, observations = make_env(eval_seed)
    encoder = make_state_encoder_v2(env.state_bin_edges)
    trace = []
    while True:
        masks = env.get_action_masks()
        actions = [baseline_action("threshold_based", observations[i], masks[i])
                   for i in range(len(observations))]
        states = [tuple(encoder(obs)) for obs in observations]
        next_observations, terminated, truncated, info = env.step(actions)
        trace.append((states, actions))
        observations = next_observations
        if terminated or truncated:
            return trace


def evaluate(agents, encoder, seed: int, approach: str, stage_label: str,
             evaluation_condition: str = "adverse"):
    # Every checkpoint, including intermediate curriculum stages, is tested in
    # the exact same frozen adverse evaluation condition.
    env, observations = make_condition_env(evaluation_condition, seed)
    trajectories = []
    actions_count = Counter()
    discounted_return = 0.0
    cumulative_return = 0.0
    while True:
        masks = env.get_action_masks()
        states = [tuple(encoder(obs)) for obs in observations]
        actions = [ACTION_NAMES_V2[select_action_logged(agent, states[i], masks[i], 0.0)[0]]
                   for i, agent in enumerate(agents)]
        next_observations, terminated, truncated, info = env.step(actions)
        rewards, _ = mixed_reward_components(observations, info, next_observations, GAMMA)
        mean_reward = statistics.mean(rewards)
        year = int(next_observations[0]["year"])
        cumulative_return += mean_reward
        discounted_return += GAMMA ** (year - 1) * mean_reward
        rows = []
        for region, econ in enumerate(info["regional_economy"]):
            action = actions[region]
            actions_count[(region, action)] += 1
            rows.append({
                "approach": approach, "stage": stage_label,
                "evaluation_condition": evaluation_condition, "evaluation_seed": seed,
                "year": year, "region": econ["region"], "action": action,
                "EDI": econ["EDI"], "currency": econ["currency"],
                "mitigation_spending": econ["investment_cost"],
                "development_spending": econ["development_cost"],
                "CO2_ppm": info["stocks"]["CO2"],
                "PM2.5_ug_m3": info["stocks"]["PM2.5"][region],
                "nitrate_mg_N_L": 1000 * info["stocks"]["Nitrate-N"][region] / env.config.nitrate["water_volume_m3"],
                "lead_total_kg": info["stocks"]["Lead"][region],
                "regional_risk": info["regional_risk"][region], "global_risk": info["global_risk"],
                "regional_collapsed": info["regional_collapse"][region]["collapsed"],
                "global_collapsed": info["global_collapse"]["collapsed"],
            })
        trajectories.extend(rows)
        observations = next_observations
        if terminated or truncated:
            break

    final = info
    edi = [x["EDI"] for x in final["regional_economy"]]
    n = len(edi)
    gini = sum(abs(a-b) for a in edi for b in edi) / (2*n*sum(edi)) if sum(edi) else 0.0
    years = len(trajectories) // n
    peak_risk = max(row["global_risk"] for row in trajectories)
    mitigation = sum(count for (region, action), count in actions_count.items() if action.startswith("mitigate_"))
    total_actions = years * n
    summary = {
        "approach": approach, "stage": stage_label,
        "evaluation_condition": evaluation_condition, "evaluation_seed": seed,
        "years": years, "global_collapsed": bool(final["global_collapse"]["collapsed"]),
        "regional_collapsed_any": any(x["collapsed"] for x in final["regional_collapse"]),
        "final_mean_EDI": statistics.mean(edi), "final_min_EDI": min(edi), "final_EDI_gini": gini,
        "peak_global_risk": peak_risk, "final_global_risk": final["global_risk"],
        "final_CO2_ppm": final["stocks"]["CO2"],
        "final_mean_PM2.5": statistics.mean(final["stocks"]["PM2.5"]),
        "mitigation_action_fraction": mitigation / total_actions,
        "development_action_fraction": sum(c for (r, a), c in actions_count.items() if a.startswith("develop_")) / total_actions,
        "cumulative_return_mean_region": cumulative_return,
        "discounted_return_mean_region": discounted_return,
        "selected_actions": json.dumps({a: c for (r, a), c in actions_count.items()}),
    }
    return summary, trajectories


def run_approach(approach: str, stages: tuple[tuple[str, int], ...], seed: int,
                 history_out: list, action_out: list, eval_out: list, trajectory_out: list,
                 coverage_out: list, time_out: list):
    # Same agent initialization and RNG seeds across the three approaches.
    agents = [TabularQLearner(len(ACTION_NAMES_V2), seed * 10 + region, ALPHA, GAMMA, 1.0)
              for region in range(4)]
    episode_rng = random.Random(seed)
    encoder = None
    global_episode = 0
    for stage_number, (condition, stage_episodes) in enumerate(stages, start=1):
        env, _ = make_condition_env(condition, seed)
        encoder = make_state_encoder_v2(env.state_bin_edges)
        started = time.perf_counter()
        for local_episode in range(1, stage_episodes + 1):
            global_episode += 1
            epsilon = epsilon_for(global_episode)
            for agent in agents:
                agent.epsilon = epsilon
            episode_seed = episode_rng.randrange(1_000_000)
            observations = env.reset(episode_seed)
            counts = Counter()
            terminated = truncated = False
            episode_years = 0
            while not (terminated or truncated):
                masks = env.get_action_masks()
                states = [tuple(encoder(obs)) for obs in observations]
                selected = [select_action_logged(agents[r], states[r], masks[r], epsilon)
                            for r in range(len(agents))]
                actions = [ACTION_NAMES_V2[index] for index, source in selected]
                next_observations, terminated, truncated, info = env.step(actions)
                rewards, _ = mixed_reward_components(observations, info, next_observations, GAMMA)
                finished = terminated or truncated
                next_states = [tuple(encoder(obs)) for obs in next_observations]
                next_masks = [None] * len(agents) if finished else env.get_action_masks()
                for region, (action_index, source) in enumerate(selected):
                    agents[region].update(states[region], action_index, rewards[region],
                                          next_states[region], finished, next_masks[region])
                    counts[(region, ACTION_NAMES_V2[action_index], source)] += 1
                observations = next_observations
                episode_years += 1
            for (region, action, source), count in counts.items():
                action_out.append({"approach": approach, "training_seed": seed,
                    "global_episode": global_episode, "stage_number": stage_number,
                    "stage_condition": condition, "stage_episode": local_episode,
                    "region": region, "action": action, "selection_source": source,
                    "selection_count": count, "epsilon": epsilon})
            history_out.append({"approach": approach, "training_seed": seed,
                "global_episode": global_episode, "stage_number": stage_number,
                "stage_condition": condition, "stage_episode": local_episode,
                "episode_seed": episode_seed, "epsilon": epsilon,
                "episode_years": episode_years,
                "global_collapsed": bool(info["global_collapse"]["collapsed"]),
                "unique_states": sum(len(agent.q_values) for agent in agents),
                "unique_state_action_pairs": sum(len(agent.action_visits) for agent in agents)})
        elapsed = time.perf_counter() - started
        time_out.append({"approach": approach, "training_seed": seed,
                         "stage_number": stage_number, "stage_condition": condition,
                         "stage_episodes": stage_episodes, "training_seconds": elapsed})
        print("TRAINED", approach, "seed", seed, "stage", stage_number, condition,
              stage_episodes, "episodes", round(elapsed, 1), "seconds", flush=True)
        eval_seed = 100000 + seed
        # Measure acquisition within the current training condition and retain
        # adverse-only transfer evaluation at every checkpoint. The adverse
        # evaluation at the final stage also serves as the primary endpoint.
        conditions_to_evaluate = [condition]
        if condition != "adverse":
            conditions_to_evaluate.append("adverse")
        for evaluation_condition in conditions_to_evaluate:
            label = f"after_{condition}"
            summary, traces = evaluate(agents, encoder, eval_seed, approach, label,
                                       evaluation_condition=evaluation_condition)
            eval_out.append(summary)
            trajectory_out.extend(traces)
        # Measure state/action coverage for the sustainable deterministic policy
        # in the final adverse environment, after each learning stage.
        baseline = deterministic_threshold_trace(eval_seed)
        for region, agent in enumerate(agents):
            pairs = [(step[0][region], step[1][region]) for step in baseline]
            observed_state = sum(state in agent.q_values for state, action in pairs)
            observed_pair = sum(agent.action_visits.get((state, ACTION_NAMES_V2.index(action)), 0) > 0
                                for state, action in pairs)
            coverage_out.append({"approach": approach, "training_seed": seed,
                "stage_number": stage_number, "stage_condition": condition, "region": region,
                "threshold_policy_steps": len(pairs),
                "state_bin_seen_fraction": observed_state / max(len(pairs), 1),
                "state_action_seen_fraction": observed_pair / max(len(pairs), 1),
                "mean_visits_to_threshold_action": statistics.mean(
                    agent.action_visits.get((state, ACTION_NAMES_V2.index(action)), 0)
                    for state, action in pairs) if pairs else 0.0})
    model_dir = RESULTS / "models" / approach / f"seed_{seed}"
    model_dir.mkdir(parents=True, exist_ok=True)
    for region, agent in enumerate(agents):
        save_q_table(agent, str(model_dir / f"region_{region}.json"))


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    settings = {
        "environment": "Study 3 v2 frozen; local reference, 40-year episodes; final policy evaluation always adverse CO2",
        "algorithm": "Independent tabular Q-learning (IQL)", "reward_mode": REWARD_MODE,
        "gamma": GAMMA, "alpha": ALPHA, "total_episodes_per_approach_seed": EPISODES,
        "training_seeds": list(SEEDS), "heldout_evaluation_seeds": list(EVAL_SEEDS),
        "approaches": {name: [{"co2_condition": c, "episodes": e} for c, e in stages]
                       for name, stages in CONDITIONS.items()},
        "epsilon": "same geometric schedule 1.0 to 0.05 over global episode index 1..1000; never reset at stages",
        "same_state_encoder_action_space_reward_learning_rate_and_gamma": True,
        "environment_dynamics_modified": False,
        "evaluation": "Greedy policy evaluated under adverse external CO2 after each stage and at final stage; same paired held-out seed.",
        "caveat": "Small three-seed exploratory comparison; intermediate checkpoint evaluations are repeated measures, not independent seeds.",
    }
    (RESULTS / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    history, actions, evaluations, trajectories, coverage, timings = [], [], [], [], [], []
    for approach, stages in CONDITIONS.items():
        for seed in SEEDS:
            print("START", approach, "seed", seed, flush=True)
            run_approach(approach, stages, seed, history, actions, evaluations,
                         trajectories, coverage, timings)
    write_csv(RESULTS / "training_history.csv", history)
    write_csv(RESULTS / "training_action_frequencies.csv", actions)
    write_csv(RESULTS / "evaluation_summary.csv", evaluations)
    write_csv(RESULTS / "evaluation_trajectories.csv", trajectories)
    write_csv(RESULTS / "sustainable_state_coverage.csv", coverage)
    write_csv(RESULTS / "stage_training_times.csv", timings)
    print("Saved curriculum results to", RESULTS, flush=True)


if __name__ == "__main__":
    main()

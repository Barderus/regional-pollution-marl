"""Confirmatory IPPO/MAPPO comparisons on the feasible Study 3 overlay.

This executes the conditional protocol only after the deterministic benchmark
has passed its 10-seed gate. The frozen environment is not edited; the same
instance-local feasibility overlay is applied for every condition.
"""
from __future__ import annotations

import csv
import gzip
import json
import random
import statistics
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from study_3_pollutant_dynamics.agents.mappo import MAPPOAgent
from study_3_pollutant_dynamics.agents.ppo import PPOAgent
from study_3_pollutant_dynamics.configuration.feasibility_oriented import apply_feasibility_overlay
from study_3_pollutant_dynamics.experiments import centralized_feedback_search as feedback
from study_3_pollutant_dynamics.experiments import feasibility_search as base
from study_3_pollutant_dynamics.run_training import _make_environment_v2
from study_3_pollutant_dynamics.training.formulation_v2 import (
    ACTION_NAMES_V2,
    encode_dqn_observation_v2,
    make_reward_function_v2,
)


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / f"marl_feasibility_confirmatory_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
TRAINING_SEEDS = tuple(range(41001, 41021))
EVALUATION_SEEDS = tuple(range(510001, 510101))
TRANSITION_BUDGET = 200_000
HORIZON = 200
GAMMA = 0.99
LEARNING_RATE = 3e-4
GAE_LAMBDA = 0.95
CLIP_RATIO = 0.2
ENTROPY_COEFFICIENT = 0.01
VALUE_COEFFICIENT = 0.5
UPDATE_EPOCHS = 4
MINIBATCH_SIZE = 64
HIDDEN_SIZE = 128
REWARD_COEFFICIENTS = {
    "pollution_weight": 1.0,
    "mixed_local_weight": 0.7,
    "regional_collapse_penalty": 10.0,
    "global_collapse_penalty": 20.0,
}
OVERLAY = {
    "external": "favorable",
    "external_emission_scale": 1.0,
    "co2_cleanup_capacity_fraction": 0.30,
    "catastrophe_probability_per_episode": 0.0,
}
CONDITIONS = (
    {"condition": "ippo_base", "algorithm": "ippo", "reward": "local",
     "shared_global_info": False, "transfers_enabled": False},
    {"condition": "ippo_shared_objective", "algorithm": "ippo", "reward": "global",
     "shared_global_info": False, "transfers_enabled": False},
    {"condition": "ippo_shared_information", "algorithm": "ippo", "reward": "local",
     "shared_global_info": True, "transfers_enabled": False},
    {"condition": "ippo_transfers", "algorithm": "ippo", "reward": "local",
     "shared_global_info": False, "transfers_enabled": True},
    {"condition": "mappo_central_critic", "algorithm": "mappo", "reward": "local",
     "shared_global_info": False, "transfers_enabled": False},
)


def make_environment():
    settings = {
        "episode_years": HORIZON,
        "income_retention_fraction": 0.60,
        "local_pollution_scenario": "reference",
        "co2_external_condition": OVERLAY["external"],
    }
    _, environment = _make_environment_v2("reference", settings)
    apply_feasibility_overlay(
        environment,
        OVERLAY["external_emission_scale"],
        OVERLAY["co2_cleanup_capacity_fraction"],
    )
    return environment


def actor_encoder(observation, shared_global_info):
    visible = dict(observation)
    if not shared_global_info:
        # Keep the feature schema and network architecture fixed while removing
        # time-varying shared atmospheric/global-pressure information.
        visible["CO2_ppm"] = 425.62
        visible["global_risk"] = 0.5
    # The active-peer bit mask is also non-local; hold it at the all-active
    # value so actor information differs only by the declared global features.
    visible["peer_active_mask"] = 7
    return encode_dqn_observation_v2(visible)


def action_masks(environment, transfers_enabled):
    masks = [list(mask) for mask in environment.get_action_masks()]
    if not transfers_enabled:
        for region_mask in masks:
            for index, name in enumerate(ACTION_NAMES_V2):
                if name.startswith("assist_"):
                    region_mask[index] = False
    return masks


def build_ippo(environment, seed, shared_global_info):
    import torch
    torch.set_num_threads(1)
    state_size = len(environment.state_bin_edges)
    return [
        PPOAgent(
            state_size, len(environment.action_names), seed * 10 + region,
            learning_rate=LEARNING_RATE, discount_factor=GAMMA,
            gae_lambda=GAE_LAMBDA, clip_ratio=CLIP_RATIO,
            entropy_coefficient=ENTROPY_COEFFICIENT,
            value_coefficient=VALUE_COEFFICIENT, update_epochs=UPDATE_EPOCHS,
            minibatch_size=MINIBATCH_SIZE, hidden_size=HIDDEN_SIZE,
            state_encoder=lambda obs, shared=shared_global_info: actor_encoder(obs, shared),
        )
        for region in range(len(environment.regions))
    ]


def build_mappo(environment, seed):
    import torch
    torch.set_num_threads(1)
    return MAPPOAgent(
        len(environment.state_bin_edges), len(environment.regions),
        len(environment.action_names), seed * 10,
        learning_rate=LEARNING_RATE, discount_factor=GAMMA,
        gae_lambda=GAE_LAMBDA, clip_ratio=CLIP_RATIO,
        entropy_coefficient=ENTROPY_COEFFICIENT,
        value_coefficient=VALUE_COEFFICIENT, update_epochs=UPDATE_EPOCHS,
        minibatch_size=MINIBATCH_SIZE, hidden_size=HIDDEN_SIZE,
    )


def serialize(row):
    return {
        key: json.dumps(value) if isinstance(value, (dict, list, tuple)) else value
        for key, value in row.items()
    }


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def append_csv(path, rows):
    if not rows:
        return
    needs_header = not path.exists()
    with path.open("a" if path.exists() else "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        if needs_header:
            writer.writeheader()
        writer.writerows(rows)


def run_training(condition, seed, history_rows, action_frequency_rows):
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    environment = make_environment()
    if condition["algorithm"] == "ippo":
        agents = build_ippo(environment, seed, condition["shared_global_info"])
    else:
        agents = build_mappo(environment, seed)
    reward_function = make_reward_function_v2(condition["reward"], **REWARD_COEFFICIENTS)
    episode_rng = random.Random(seed)
    total_steps = total_action_decisions = total_active_decisions = 0
    episode = 0
    aggregate_actions = Counter()
    started = time.perf_counter()

    while total_steps < TRANSITION_BUDGET:
        episode += 1
        observations = environment.reset(episode_rng.randrange(1_000_000))
        reward_sums = [0.0] * len(environment.regions)
        episode_steps = 0
        action_counts = Counter()
        finished = False
        final_info = None
        while not finished:
            masks = action_masks(environment, condition["transfers_enabled"])
            if condition["algorithm"] == "ippo":
                decisions = [agents[region].act(observations[region], masks[region])
                             for region in range(len(agents))]
                indices = [decision[1] for decision in decisions]
                actions = [environment.action_names[index] for index in indices]
            else:
                actor_states = [actor_encoder(obs, False) for obs in observations]
                critic_states = [encode_dqn_observation_v2(obs) for obs in observations]
                states, indices, logps, values, stored_masks, critic = agents.act(
                    actor_states, masks, critic_observations=critic_states
                )
                actions = [environment.action_names[index] for index in indices]

            next_observations, terminated, truncated, info = environment.step(actions)
            finished = terminated or truncated
            rewards = reward_function(observations, actions, info, next_observations)
            if condition["algorithm"] == "ippo":
                for region, (agent, decision) in enumerate(zip(agents, decisions)):
                    state, action, logp, value, mask = decision
                    agent.remember(state, action, rewards[region], logp, value, finished, mask)
                    reward_sums[region] += rewards[region]
            else:
                active = [bool(obs["active"]) for obs in observations]
                agents.remember(states, indices, rewards, logps, values, stored_masks,
                                active, finished, critic_states=critic)
                for region, reward in enumerate(rewards):
                    reward_sums[region] += reward

            for region, action in enumerate(actions):
                action_counts[(region, action)] += 1
                aggregate_actions[(region, action)] += 1
                total_active_decisions += int(bool(observations[region]["active"]))
            observations = next_observations
            episode_steps += 1
            total_steps += 1
            total_action_decisions += len(environment.regions)
            final_info = info

        if condition["algorithm"] == "ippo":
            for agent in agents:
                agent.update()
        else:
            agents.update()
        history_rows.append({
            "condition": condition["condition"], "algorithm": condition["algorithm"],
            "training_seed": seed, "episode": episode, "episode_years": episode_steps,
            "cumulative_rewards_by_region": json.dumps(reward_sums),
            "mean_cumulative_reward": statistics.mean(reward_sums),
            "global_collapsed": bool(final_info["global_collapse"]["collapsed"]),
            "environment_steps_cumulative": total_steps,
            "action_counts": json.dumps({f"{region}:{action}": count
                                          for (region, action), count in action_counts.items()}),
        })

    elapsed = time.perf_counter() - started
    for (region, action), count in aggregate_actions.items():
        action_frequency_rows.append({
            "condition": condition["condition"], "algorithm": condition["algorithm"],
            "training_seed": seed, "region": region, "action": action,
            "count": count, "fraction_of_joint_steps": count / total_steps,
        })
    metrics = {
        "condition": condition["condition"], "algorithm": condition["algorithm"],
        "reward_mode": condition["reward"], "training_seed": seed,
        "transfers_enabled": condition["transfers_enabled"],
        "shared_global_info": condition["shared_global_info"],
        "target_environment_steps": TRANSITION_BUDGET,
        "actual_environment_steps": total_steps,
        "budget_overshoot_steps": total_steps - TRANSITION_BUDGET,
        "agent_action_decisions": total_action_decisions,
        "active_agent_action_decisions": total_active_decisions,
        "episodes": episode, "training_seconds": elapsed,
        "environment_steps_per_second": total_steps / elapsed,
    }
    return agents, environment, metrics


def evaluate(condition, agents, seed):
    environment = make_environment()
    observations = environment.reset(seed)
    initial_edi = [row["EDI"] for row in observations]
    trace = [base.initial_record(observations)]
    reward_function = make_reward_function_v2(condition["reward"], **REWARD_COEFFICIENTS)
    cumulative_rewards = [0.0] * len(environment.regions)
    finished = False
    while not finished:
        masks = action_masks(environment, condition["transfers_enabled"])
        if condition["algorithm"] == "ippo":
            actions = [
                environment.action_names[agents[region].select_action(
                    observations[region], deterministic=True, valid_actions=masks[region]
                )]
                for region in range(len(agents))
            ]
        else:
            actor_states = [actor_encoder(obs, False) for obs in observations]
            indices = agents.select_actions(actor_states, masks, deterministic=True)
            actions = [environment.action_names[index] for index in indices]
        next_observations, terminated, truncated, info = environment.step(actions)
        rewards = reward_function(observations, actions, info, next_observations)
        for region, reward in enumerate(rewards):
            cumulative_rewards[region] += reward
        row = base.annual_record(next_observations, info)
        row["decisions"] = [None] * len(environment.regions)
        trace.append(row)
        observations = next_observations
        finished = terminated or truncated

    summary, criteria = base.evaluate_criteria(trace, initial_edi)
    primary = next(row for row in criteria
                   if row["pollution_tier"] == "Critical"
                   and row["settling_years"] == 40
                   and row["edi_floor_fraction"] == 0.50)
    episode = {
        "condition": condition["condition"], "algorithm": condition["algorithm"],
        "evaluation_seed": seed, "cumulative_rewards_by_region": json.dumps(cumulative_rewards),
        **summary,
    }
    criteria_rows = [{"condition": condition["condition"], "evaluation_seed": seed, **row}
                     for row in criteria]
    trajectory_rows = []
    for record in trace:
        for region, values in enumerate(record["regions"]):
            trajectory_rows.append({
                "condition": condition["condition"], "evaluation_seed": seed,
                "year": record["year"], "region": region,
                "PM2.5_ug_m3": values["PM2.5"], "CO2_ppm": values["CO2"],
                "Nitrate_N_mg_L": values["Nitrate-N"], "Lead_mg_kg": values["Lead"],
                "EDI": values["EDI"], "currency": values["currency"],
                "action": record["actions"][region],
                "global_collapse": record["global_collapse"],
                "regional_collapse": record["regional_collapse"][region],
            })
    return episode, criteria_rows, trajectory_rows, primary


def deterministic_references():
    references = (
        {
            "reference_id": "centralized_F159",
            "kind": "centralized",
            "spec": {
                "kind": "centralized_full_state", "profile": "full_state",
                "sector": "Technology", "mitigation_action": "mitigate_balanced",
                "mitigation_slots": 4, "local_risk_trigger": 0.45,
                "co2_trigger_ppm": 700.0, "sector_target_share": 0.80,
                "candidate_id": "F159",
            },
        },
        {
            "reference_id": "independent_shared_global_threshold",
            "kind": "independent",
            "spec": {
                "kind": "independent_decentralized",
                "profile": "local_plus_global_pollution",
                "sector": "Technology", "mitigation_action": "mitigate_balanced",
                "local_risk_trigger": 0.45, "co2_trigger_ppm": 420.0,
                "edi_target_multiplier": 1.0, "development_sector": "Technology",
            },
        },
    )
    summaries, criteria_rows = [], []
    with gzip.open(RESULTS / "deterministic_reference_trajectories.csv.gz", "wt",
                   newline="", encoding="utf-8") as handle:
        trajectory_writer = None
        for reference in references:
            pass_count = 0
            for seed in EVALUATION_SEEDS:
                environment = make_environment()
                observations = environment.reset(seed)
                initial_edi = [row["EDI"] for row in observations]
                environment.feasibility_initial_edi = initial_edi
                trace = [base.initial_record(observations)]
                development_counts = [0] * len(environment.regions)
                finished = False
                while not finished:
                    masks = action_masks(environment, transfers_enabled=False)
                    if reference["kind"] == "centralized":
                        actions, decisions = feedback.choose_actions(
                            environment, observations, masks, reference["spec"], development_counts
                        )
                    else:
                        actions, decisions = base.choose_actions(
                            environment, observations, masks, reference["spec"]
                        )
                    next_observations, terminated, truncated, info = environment.step(actions)
                    row = base.annual_record(next_observations, info)
                    row["decisions"] = decisions
                    trace.append(row)
                    observations = next_observations
                    finished = terminated or truncated

                summary, criteria = base.evaluate_criteria(trace, initial_edi)
                primary = next(row for row in criteria
                               if row["pollution_tier"] == "Critical"
                               and row["settling_years"] == 40
                               and row["edi_floor_fraction"] == 0.50)
                summaries.append(serialize({
                    "reference_id": reference["reference_id"],
                    "evaluation_seed": seed,
                    "primary_joint_pass": primary["joint_finite_horizon_pass"],
                    **summary,
                }))
                criteria_rows.extend(serialize({
                    "reference_id": reference["reference_id"],
                    "evaluation_seed": seed,
                    **criterion,
                }) for criterion in criteria)
                pass_count += int(primary["joint_finite_horizon_pass"])
                trajectory_rows = []
                for record in trace:
                    for region, values in enumerate(record["regions"]):
                        trajectory_rows.append({
                            "reference_id": reference["reference_id"],
                            "evaluation_seed": seed,
                            "year": record["year"], "region": region,
                            "PM2.5_ug_m3": values["PM2.5"], "CO2_ppm": values["CO2"],
                            "Nitrate_N_mg_L": values["Nitrate-N"], "Lead_mg_kg": values["Lead"],
                            "EDI": values["EDI"], "currency": values["currency"],
                            "action": record["actions"][region],
                            "global_collapse": record["global_collapse"],
                            "regional_collapse": record["regional_collapse"][region],
                        })
                if trajectory_writer is None and trajectory_rows:
                    trajectory_writer = csv.DictWriter(handle, fieldnames=list(trajectory_rows[0]))
                    trajectory_writer.writeheader()
                trajectory_writer.writerows(trajectory_rows)
            print("REFERENCE", reference["reference_id"],
                  "primary_passes", pass_count, "of", len(EVALUATION_SEEDS), flush=True)
    write_csv(RESULTS / "deterministic_reference_episodes.csv", summaries)
    write_csv(RESULTS / "deterministic_reference_criteria.csv", criteria_rows)


def main():
    import torch
    torch.set_num_threads(1)
    RESULTS.mkdir(parents=True, exist_ok=False)
    settings = {
        "purpose": "Confirmatory decentralized-learning and coordination comparisons after the deterministic feasibility gate",
        "environment_configuration": "feasibility_oriented_instance_overlay_v1",
        "frozen_baseline_modified": False,
        "overlay": OVERLAY,
        "horizon_years": HORIZON,
        "target_joint_environment_transitions_per_training_seed": TRANSITION_BUDGET,
        "training_seeds": list(TRAINING_SEEDS),
        "held_out_evaluation_seeds": list(EVALUATION_SEEDS),
        "episodes_stop_at_boundaries": True,
        "maximum_budget_overshoot": HORIZON - 1,
        "gamma": GAMMA,
        "hyperparameters": {
            "learning_rate": LEARNING_RATE, "gae_lambda": GAE_LAMBDA,
            "clip_ratio": CLIP_RATIO, "entropy_coefficient": ENTROPY_COEFFICIENT,
            "value_coefficient": VALUE_COEFFICIENT, "update_epochs": UPDATE_EPOCHS,
            "minibatch_size": MINIBATCH_SIZE, "hidden_size": HIDDEN_SIZE,
        },
        "reward_coefficients": REWARD_COEFFICIENTS,
        "actor_observation": "Local v2 numerical observation; peer_active_mask is fixed at all-active. In ippo_shared_information only, varying shared CO2_ppm and global_risk are exposed. Other fields and dimensionality are identical.",
        "base_shared_feature_mask": {"CO2_ppm": 425.62, "global_risk": 0.5, "peer_active_mask": 7},
        "transfers": "Disabled by masking assist actions in all conditions except ippo_transfers; existing fixed transfer fractions apply when enabled.",
        "conditions": CONDITIONS,
        "mappo_critic": "Central critic receives the concatenated four raw regional observations; MAPPO actors receive the same local masked observation as ippo_base.",
        "evaluation": "Greedy/deterministic policies, same 100 evaluation seeds for every condition/training seed, full criterion grid and annual regional trajectories retained.",
        "catastrophes": "Disabled for deterministic feasibility-oriented comparisons; catastrophe resilience is separate.",
        "comparisons": {
            "learning_benefit": "Learned policies versus F159 and the independent shared-global deterministic threshold reference.",
            "shared_objective": "ippo_shared_objective versus ippo_base.",
            "information_availability": "ippo_shared_information versus ippo_base.",
            "resource_redistribution": "ippo_transfers versus ippo_base.",
            "centralized_training": "mappo_central_critic versus ippo_base.",
        },
        "deterministic_references": [
            "centralized_F159", "independent_shared_global_threshold",
        ],
        "limitations": [
            "The configuration is synthetic and uses a CO2 cleanup fraction 60 times the frozen per-project baseline.",
            "The 10-seed deterministic benchmark confirmation has identical trajectories because catastrophes are disabled.",
            "MARL results apply only to this finite-horizon Critical-tier condition and do not establish indefinite sustainability.",
        ],
    }
    (RESULTS / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")

    deterministic_references()

    history_rows = []
    action_frequency_rows = []
    evaluation_rows = []
    criterion_rows = []
    trajectory_header_written = False
    model_root = RESULTS / "models"
    model_root.mkdir()
    for condition in CONDITIONS:
        for seed in TRAINING_SEEDS:
            print("START", condition["condition"], "seed", seed, flush=True)
            history_start = len(history_rows)
            action_start = len(action_frequency_rows)
            agents, _, metrics = run_training(
                condition, seed, history_rows, action_frequency_rows
            )
            model_dir = model_root / condition["condition"] / f"seed_{seed}"
            model_dir.mkdir(parents=True)
            if condition["algorithm"] == "ippo":
                for region, agent in enumerate(agents):
                    agent.save(str(model_dir / f"region_{region}.pt"))
            else:
                agents.save(str(model_dir / "mappo.pt"))

            seed_passes = 0
            evaluation_start = len(evaluation_rows)
            criteria_start = len(criterion_rows)
            with gzip.open(RESULTS / "evaluation_trajectories.csv.gz", "at",
                           newline="", encoding="utf-8") as trajectory_handle:
                trajectory_writer = None
                for eval_seed in EVALUATION_SEEDS:
                    episode, criteria, trajectories, primary = evaluate(
                        condition, agents, eval_seed
                    )
                    episode["training_seed"] = seed
                    episode["joint_finite_horizon_pass"] = primary["joint_finite_horizon_pass"]
                    evaluation_rows.append(serialize(episode))
                    criterion_rows.extend(serialize(row | {"training_seed": seed})
                                          for row in criteria)
                    if primary["joint_finite_horizon_pass"]:
                        seed_passes += 1
                    if trajectory_writer is None and trajectories:
                        trajectory_writer = csv.DictWriter(
                            trajectory_handle, fieldnames=list(trajectories[0])
                        )
                        if not trajectory_header_written:
                            trajectory_writer.writeheader()
                            trajectory_header_written = True
                    if trajectory_writer:
                        trajectory_writer.writerows(trajectories)
            metrics["primary_criterion_passes_of_100"] = seed_passes
            print("DONE", condition["condition"], "seed", seed,
                  "steps", metrics["actual_environment_steps"],
                  "primary_passes", seed_passes, flush=True)
            append_csv(RESULTS / "training_history.csv", history_rows[history_start:])
            append_csv(RESULTS / "training_action_frequencies.csv", action_frequency_rows[action_start:])
            append_csv(RESULTS / "run_metrics.csv", [metrics])
            append_csv(RESULTS / "evaluation_episodes.csv", evaluation_rows[evaluation_start:])
            append_csv(RESULTS / "criterion_results.csv", criterion_rows[criteria_start:])
            del history_rows[history_start:]
            del action_frequency_rows[action_start:]
            del evaluation_rows[evaluation_start:]
            del criterion_rows[criteria_start:]

    print(f"Wrote confirmatory MARL results to {RESULTS}")


if __name__ == "__main__":
    main()

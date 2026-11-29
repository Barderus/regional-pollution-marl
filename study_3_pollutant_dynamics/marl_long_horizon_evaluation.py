"""Evaluate saved reward-scale policies on 40-, 100-, and 200-year episodes.

This script loads existing checkpoints and never calls an agent update method.
The environment equations and parameters remain unchanged. Horizon is the only
evaluation setting varied here. Results are written to a fresh dated folder.
"""
from __future__ import annotations

import csv
import json
import statistics
from collections import Counter
from datetime import datetime
from pathlib import Path

from study_3_pollutant_dynamics.agents import TabularQLearner
from study_3_pollutant_dynamics.dqn_agent import DQNAgent
from study_3_pollutant_dynamics.integrated_environment_v2 import ACTION_NAMES_V2
from study_3_pollutant_dynamics.mappo_agent import MAPPOAgent
from study_3_pollutant_dynamics.marl_controlled_learning_experiment import baseline_action
from study_3_pollutant_dynamics.ppo_agent import PPOAgent
from study_3_pollutant_dynamics.rl_formulation_v2 import (
    encode_dqn_observation_v2,
    encode_observation_v2,
)
from study_3_pollutant_dynamics.run_training import (
    DQN_SETTINGS,
    PPO_SETTINGS,
    _make_environment_v2,
)
from study_3_pollutant_dynamics.train import load_q_table


ROOT = Path(__file__).resolve().parent
INITIAL_RESULTS = ROOT / "results" / "marl_reward_scale_learning_20261128_121601"
FOLLOWUP_RESULTS = ROOT / "results" / "marl_reward_scale_followup_20261128_130739"
HORIZONS = (40, 100, 200)
TRAINING_SEEDS = (11, 23, 37)
EVALUATION_SEEDS = (100011, 100023, 100037)
FORMULATIONS = ("original", "normalized_p95", "normalized_p95_abs025")
BASELINES = (
    "maintain", "development_only", "prevention_only", "cleanup_only",
    "balanced_mitigation", "threshold_based",
)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def output_directory() -> Path:
    path = ROOT / "results" / ("marl_long_horizon_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    path.mkdir(parents=True, exist_ok=False)
    return path


def environment_for(horizon: int, seed: int):
    settings = {
        "episode_years": horizon,
        "income_retention_fraction": 0.60,
        "local_pollution_scenario": "reference",
        "co2_external_condition": "adverse",
    }
    _, environment = _make_environment_v2("reference", settings)
    observations = environment.reset(seed)
    return environment, observations


def checkpoint_directory(algorithm: str, reward_mode: str, formulation: str,
                         training_seed: int) -> Path:
    if algorithm in ("iql", "ippo") and reward_mode == "global":
        return INITIAL_RESULTS / "models" / algorithm / formulation / f"seed_{training_seed}"
    return FOLLOWUP_RESULTS / "models" / algorithm / reward_mode / formulation / f"seed_{training_seed}"


def load_policy(algorithm: str, reward_mode: str, formulation: str,
                training_seed: int, environment):
    import torch

    model_dir = checkpoint_directory(algorithm, reward_mode, formulation, training_seed)
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Missing saved checkpoint directory: {model_dir}")
    state_size = len(environment.state_bin_edges)
    action_count = len(ACTION_NAMES_V2)

    if algorithm == "iql":
        agents = []
        for region in range(4):
            agent = TabularQLearner(action_count, training_seed * 10 + region,
                                    learning_rate=0.2, discount_factor=0.95, epsilon=0.0)
            load_q_table(agent, str(model_dir / f"region_{region}.json"))
            agents.append(agent)
        return agents

    if algorithm == "idqn":
        agents = []
        for region in range(4):
            agent = DQNAgent(
                state_size, action_count, training_seed * 10 + region,
                DQN_SETTINGS["learning_rate"], 0.95, 0.0,
                DQN_SETTINGS["replay_buffer_size"], DQN_SETTINGS["batch_size"],
                DQN_SETTINGS["learning_starts"], DQN_SETTINGS["train_frequency"],
                DQN_SETTINGS["target_update_frequency"], DQN_SETTINGS["hidden_size"],
            )
            agent.load(str(model_dir / f"region_{region}.pt"))
            agents.append(agent)
        return agents

    if algorithm == "ippo":
        agents = []
        for region in range(4):
            agent = PPOAgent(
                state_size, action_count, training_seed * 10 + region,
                PPO_SETTINGS["learning_rate"], 0.95, PPO_SETTINGS["gae_lambda"],
                PPO_SETTINGS["clip_ratio"], PPO_SETTINGS["entropy_coefficient"],
                PPO_SETTINGS["value_coefficient"], PPO_SETTINGS["update_epochs"],
                PPO_SETTINGS["minibatch_size"], PPO_SETTINGS["hidden_size"],
                environment.encode_agent_observation,
            )
            agent.load(str(model_dir / f"region_{region}.pt"))
            agents.append(agent)
        return agents

    if algorithm == "mappo":
        agent = MAPPOAgent(
            state_size, 4, action_count, training_seed * 10,
            PPO_SETTINGS["learning_rate"], 0.95, PPO_SETTINGS["gae_lambda"],
            PPO_SETTINGS["clip_ratio"], PPO_SETTINGS["entropy_coefficient"],
            PPO_SETTINGS["value_coefficient"], PPO_SETTINGS["update_epochs"],
            PPO_SETTINGS["minibatch_size"], PPO_SETTINGS["hidden_size"],
        )
        checkpoint = torch.load(model_dir / "region_0.pt", map_location="cpu", weights_only=True)
        agent.actors.load_state_dict(checkpoint["actors"])
        agent.critic.load_state_dict(checkpoint["critic"])
        return [agent]

    raise ValueError(f"Unknown algorithm: {algorithm}")


def choose_policy_actions(algorithm: str, agents, observations, masks, environment):
    if algorithm == "mappo":
        numeric = [environment.encode_agent_observation(observation) for observation in observations]
        indices = agents[0].select_actions(numeric, masks, deterministic=True)
    elif algorithm == "ippo":
        indices = [agent.select_action(observations[index], deterministic=True, valid_actions=masks[index])
                   for index, agent in enumerate(agents)]
    elif algorithm == "iql":
        indices = [agent.select_action(encode_observation_v2(observations[index], environment.state_bin_edges),
                                       greedy=True, valid_actions=masks[index])
                   for index, agent in enumerate(agents)]
    else:
        indices = [agent.select_action(encode_dqn_observation_v2(observations[index], environment.state_bin_edges),
                                       greedy=True, valid_actions=masks[index])
                   for index, agent in enumerate(agents)]
    return [environment.action_names[index] for index in indices]


def _slope(values: list[float]) -> float | None:
    if len(values) < 2:
        return None
    xbar = (len(values) - 1) / 2
    ybar = statistics.mean(values)
    denominator = sum((index - xbar) ** 2 for index in range(len(values)))
    if denominator == 0:
        return 0.0
    return sum((index - xbar) * (value - ybar) for index, value in enumerate(values)) / denominator


def evaluate_episode(policy_kind: str, policy_label: str, horizon: int, seed: int,
                     algorithm: str | None = None, reward_mode: str | None = None,
                     formulation: str | None = None, training_seed: int | None = None,
                     source_dir: Path | None = None):
    environment, observations = environment_for(horizon, seed)
    agents = None
    if policy_kind == "learned":
        agents = load_policy(algorithm, reward_mode, formulation, training_seed, environment)

    trajectory, transfers = [], []
    action_counts = [Counter() for _ in environment.regions]
    first_40_fingerprints = [set() for _ in environment.regions]
    extension_fingerprints = [set() for _ in environment.regions]
    checkpoint_states = None
    if algorithm == "iql":
        checkpoint_states = [set(agent.q_values) for agent in agents]
    terminated = truncated = False
    final_info = None

    while not (terminated or truncated):
        year = environment.step_count + 1
        masks = environment.get_action_masks()
        active_at_start = tuple(observation["active"] for observation in observations)
        if policy_kind == "baseline":
            actions = [baseline_action(policy_label, observations[index], masks[index])
                       for index in range(len(environment.regions))]
        else:
            actions = choose_policy_actions(algorithm, agents, observations, masks, environment)

        fingerprints = []
        checkpoint_seen = [None] * len(environment.regions)
        for index, observation in enumerate(observations):
            if algorithm == "iql":
                fingerprint = tuple(encode_observation_v2(observation, environment.state_bin_edges))
                checkpoint_seen[index] = fingerprint in checkpoint_states[index]
            else:
                fingerprint = tuple(round(float(value), 6)
                                    for value in environment.encode_agent_observation(observation))
            fingerprints.append(fingerprint)
            if year <= 40:
                first_40_fingerprints[index].add(fingerprint)
            elif fingerprint not in first_40_fingerprints[index]:
                extension_fingerprints[index].add(fingerprint)

        next_observations, terminated, truncated, info = environment.step(actions)
        final_info = info
        economy = info["regional_economy"]
        transfer_info = info["transfer"]
        ledger_by_donor = {row["donor"]: row for row in transfer_info["ledger"]}
        for ledger_row in transfer_info["ledger"]:
            if "recipient" in ledger_row:
                transfers.append({
                    "policy": policy_label, "policy_kind": policy_kind, "algorithm": algorithm,
                    "reward_mode": reward_mode, "formulation": formulation,
                    "training_seed": training_seed, "evaluation_seed": seed, "horizon": horizon,
                    "year": year, "donor": environment.regions[ledger_row["donor"]],
                    "recipient": environment.regions[ledger_row["recipient"]],
                    "accepted": ledger_row.get("accepted", False),
                    "amount": ledger_row.get("amount", 0.0),
                    "recipient_credit": ledger_row.get("recipient_credit", 0.0),
                    "transaction_cost": ledger_row.get("transaction_cost", 0.0),
                    "reason": ledger_row.get("reason"),
                })
        for index, action in enumerate(actions):
            action_counts[index][action] += 1
            row = ledger_by_donor.get(index, {})

            observation_next = next_observations[index]
            stock = info["stocks"]
            trajectory.append({
                "policy": policy_label, "policy_kind": policy_kind, "algorithm": algorithm,
                "reward_mode": reward_mode, "formulation": formulation,
                "training_seed": training_seed, "evaluation_seed": seed, "horizon": horizon,
                "year": year, "region": environment.regions[index], "action": action,
                "active_at_start": active_at_start[index], "active_at_end": observation_next["active"],
                "EDI": economy[index]["EDI"], "currency": economy[index]["currency"],
                "retained_income": economy[index]["retained_income"],
                "development_spending": economy[index]["development_cost"],
                "mitigation_spending": economy[index]["investment_cost"],
                "financial_transfer_spent": ledger_by_donor.get(index, {}).get("amount", 0.0),
                "received_transfer": sum(row.get("recipient_credit", 0.0) for row in transfer_info["ledger"]
                                         if row.get("recipient") == index and row.get("accepted")),
                "PM2.5_ug_m3": stock["PM2.5"][index], "CO2_ppm": stock["CO2"],
                "nitrate_mg_N_L": 1000.0 * stock["Nitrate-N"][index] / environment.config.nitrate["water_volume_m3"],
                "lead_total_kg": stock["Lead"][index],
                "regional_risk": info["regional_risk"][index], "global_risk": info["global_risk"],
                "regional_collapsed": info["regional_collapse"][index]["collapsed"],
                "global_collapsed": info["global_collapse"]["collapsed"],
                "regional_countdown": info["regional_collapse"][index]["countdown_remaining"],
                "global_countdown": info["global_collapse"]["countdown_remaining"],
                "checkpoint_state_seen": checkpoint_seen[index],
                "state_seen_in_first40_of_eval": fingerprints[index] in first_40_fingerprints[index],
                "development_cost": economy[index]["development_cost"],
                "mitigation_cost": economy[index]["investment_cost"],
                "catastrophe_hazard": info["catastrophe"].get("hazard") if info["catastrophe"] else None,
                "catastrophe_severity": info["catastrophe"].get("severity") if info["catastrophe"] else None,
                "catastrophe_affected": environment.regions[index] in info["catastrophe"].get("regions", ())
                    if info["catastrophe"] else False,
            })

        observations = next_observations

    years = int(final_info["step"])
    years_global = [row for row in trajectory if row["region"] == environment.regions[0]]
    global_values = [row["global_risk"] for row in years_global]
    final_year_rows = [row for row in trajectory if row["year"] == years]
    regional_collapse_years = {}
    for region in environment.regions:
        collapsed_rows = [row for row in trajectory if row["region"] == region and row["regional_collapsed"]]
        regional_collapse_years[region] = min((row["year"] for row in collapsed_rows), default=None)
    regional_years = [year for year in regional_collapse_years.values() if year is not None]
    global_collapse_year = next((row["year"] for row in years_global if row["global_collapsed"]), None)
    first_regional_year = min(regional_years, default=None)
    window_start = max(0, years - 10)
    last_window_global = [row["global_risk"] for row in years_global if row["year"] > window_start]
    last_window_co2 = [row["CO2_ppm"] for row in years_global if row["year"] > window_start]
    final_edi = [row["EDI"] for row in final_year_rows]
    total_decisions = sum(sum(counts.values()) for counts in action_counts)
    mitigation_actions = sum(count for counts in action_counts for action, count in counts.items()
                             if action.startswith("mitigate_"))
    development_actions = sum(count for counts in action_counts for action, count in counts.items()
                              if action.startswith("develop_"))
    active_decisions = sum(row["active_at_start"] for row in trajectory)
    active_mitigation = sum(row["active_at_start"] and row["action"].startswith("mitigate_")
                            for row in trajectory)
    active_development = sum(row["active_at_start"] and row["action"].startswith("develop_")
                             for row in trajectory)
    unknown_checkpoint_state_rows = [row for row in trajectory if row["checkpoint_state_seen"] is False]
    sustainable_years = 0
    for year in range(1, years + 1):
        yearly = [row for row in trajectory if row["year"] == year]
        if (yearly and yearly[0]["global_risk"] < 0.65
                and all(row["regional_risk"] < 0.75 and not row["regional_collapsed"] for row in yearly)):
            sustainable_years += 1

    summary = {
        "policy": policy_label, "policy_kind": policy_kind, "algorithm": algorithm,
        "reward_mode": reward_mode, "formulation": formulation,
        "training_seed": training_seed, "evaluation_seed": seed, "horizon": horizon,
        "years_observed": years, "global_collapsed": bool(final_info["global_collapse"]["collapsed"]),
        "global_collapse_year": global_collapse_year,
        "regional_collapse_years": json.dumps(regional_collapse_years, sort_keys=True),
        "regional_collapse_before_global": first_regional_year is not None and
            (global_collapse_year is None or first_regional_year < global_collapse_year),
        "final_mean_EDI": statistics.mean(final_edi), "final_min_EDI": min(final_edi),
        "peak_global_risk": max(global_values), "final_global_risk": global_values[-1],
        "global_risk_final10_slope_per_year": _slope(last_window_global),
        "final_CO2_ppm": years_global[-1]["CO2_ppm"],
        "CO2_final10_slope_ppm_per_year": _slope(last_window_co2),
        "final_mean_PM2.5_ug_m3": statistics.mean(row["PM2.5_ug_m3"] for row in final_year_rows),
        "final_mean_nitrate_mg_N_L": statistics.mean(row["nitrate_mg_N_L"] for row in final_year_rows),
        "final_mean_lead_total_kg": statistics.mean(row["lead_total_kg"] for row in final_year_rows),
        "mitigation_action_fraction_all_decisions": mitigation_actions / max(1, total_decisions),
        "development_action_fraction_all_decisions": development_actions / max(1, total_decisions),
        "mitigation_action_fraction_active": active_mitigation / max(1, active_decisions),
        "development_action_fraction_active": active_development / max(1, active_decisions),
        "development_spending_total": sum(row["development_spending"] for row in trajectory),
        "mitigation_spending_total": sum(row["mitigation_spending"] for row in trajectory),
        "financial_transfer_spent_total": sum(row["financial_transfer_spent"] for row in trajectory),
        "financial_transfer_received_total": sum(row["received_transfer"] for row in trajectory),
        "sustainable_state_coverage": sustainable_years / max(1, years),
        "action_counts_by_region": json.dumps([dict(counts) for counts in action_counts], sort_keys=True),
        "unique_extension_states_not_seen_in_first40_by_region": json.dumps(
            [len(states) for states in extension_fingerprints]),
        "checkpoint_unseen_state_rows": len(unknown_checkpoint_state_rows) if algorithm == "iql" else None,
        "checkpoint_unseen_state_fraction": len(unknown_checkpoint_state_rows) / max(1, sum(row["active_at_start"] for row in trajectory))
            if algorithm == "iql" else None,
        "checkpoint_observation_support_available": algorithm == "iql",
        "catastrophe": json.dumps(environment.event_plan, sort_keys=True),
    }
    return summary, trajectory, transfers


def policy_specs():
    specs = []
    for algorithm in ("iql", "ippo"):
        for reward_mode in ("global", "local", "mixed"):
            for formulation in FORMULATIONS:
                for training_seed in TRAINING_SEEDS:
                    specs.append((algorithm, reward_mode, formulation, training_seed))
    for algorithm in ("idqn", "mappo"):
        for reward_mode in ("global", "local", "mixed"):
            for formulation in FORMULATIONS:
                for training_seed in TRAINING_SEEDS:
                    specs.append((algorithm, reward_mode, formulation, training_seed))
    return specs


def main() -> None:
    import torch

    torch.set_num_threads(1)
    output = output_directory()
    settings = json.loads((FOLLOWUP_RESULTS / "settings.json").read_text(encoding="utf-8"))
    settings["long_horizon_evaluation"] = {
        "source_followup": str(FOLLOWUP_RESULTS),
        "source_initial_global_iql_ippo": str(INITIAL_RESULTS),
        "horizons_years": list(HORIZONS), "training_seeds": list(TRAINING_SEEDS),
        "evaluation_seeds": list(EVALUATION_SEEDS), "formulations": list(FORMULATIONS),
        "baseline_policies": list(BASELINES), "training_performed": False,
        "environment_dynamics_modified": False,
        "observation_action_and_reward_training_definitions_modified": False,
        "event_sampling_note": "Each horizon uses the frozen 1% episode event probability; event year is drawn uniformly within that horizon.",
        "observation_novelty_note": "Only IQL Q-table states are directly identifiable as absent from the saved training table. Neural checkpoints preserve parameter weights but not full training observation support.",
    }
    (output / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")

    summaries, trajectories, transfer_rows = [], [], []
    specs = policy_specs()
    print(f"Evaluating {len(specs)} checkpoints, {len(BASELINES)} deterministic baselines, "
          f"{len(HORIZONS)} horizons, and {len(EVALUATION_SEEDS)} held-out seeds.", flush=True)

    for horizon in HORIZONS:
        for seed in EVALUATION_SEEDS:
            for policy in BASELINES:
                print(f"baseline {policy} | {horizon} years | seed {seed}", flush=True)
                summary, trace, transfers = evaluate_episode("baseline", policy, horizon, seed)
                summaries.append(summary)
                trajectories.extend(trace)
                transfer_rows.extend(transfers)
            for algorithm, reward_mode, formulation, training_seed in specs:
                label = f"{algorithm}_{reward_mode}_{formulation}_train{training_seed}"
                print(f"policy {label} | {horizon} years | seed {seed}", flush=True)
                summary, trace, transfers = evaluate_episode(
                    "learned", label, horizon, seed, algorithm, reward_mode,
                    formulation, training_seed,
                )
                summaries.append(summary)
                trajectories.extend(trace)
                transfer_rows.extend(transfers)
        write_csv(output / "episode_summary.csv", summaries)
        write_csv(output / "trajectories.csv", trajectories)
        write_csv(output / "financial_transfers.csv", transfer_rows)
    print(f"Saved evaluation results to {output}", flush=True)


if __name__ == "__main__":
    main()

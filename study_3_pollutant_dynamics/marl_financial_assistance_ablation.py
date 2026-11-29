"""Compare saved assistance-enabled policies with matched retrained no-aid policies."""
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
from study_3_pollutant_dynamics.marl_controlled_learning_experiment import baseline_action
from study_3_pollutant_dynamics.marl_reward_scale_followup_experiment import reward_components
from study_3_pollutant_dynamics.marl_reward_scale_learning_experiment import (
    GAMMA, PPO_SETTINGS, SEEDS, EVAL_SEEDS, write_csv,
)
from study_3_pollutant_dynamics.ppo_agent import PPOAgent
from study_3_pollutant_dynamics.run_training import _make_environment_v2

ROOT = Path(__file__).resolve().parent
INITIAL_RESULTS = ROOT / "results" / "marl_reward_scale_learning_20261128_121601"
FOLLOWUP_RESULTS = ROOT / "results" / "marl_reward_scale_followup_20261128_130739"
SCALE_SOURCE = INITIAL_RESULTS / "settings.json"
OUTPUT = ROOT / "results" / f"marl_financial_assistance_ablation_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
FORMULATION = "normalized_p95"
REWARD_MODES = ("local", "global", "mixed")
ALGORITHMS = ("ippo", "mappo")
HORIZON = 40
INTERACTION_BUDGET = 40_000
MAX_EPISODES = 1_100
ENV_SETTINGS = {"episode_years": HORIZON, "income_retention_fraction": 0.60,
                "local_pollution_scenario": "reference", "co2_external_condition": "adverse"}
REGIONS = ("Northeast", "Midwest", "South", "West")
ASSIST_INDICES = tuple(i for i, name in enumerate(ACTION_NAMES_V2) if name.startswith("assist_"))
BASELINES = ("maintain", "development_only", "prevention_only", "cleanup_only",
             "balanced_mitigation", "threshold_based")


def make_env():
    _, environment = _make_environment_v2("reference", dict(ENV_SETTINGS))
    return environment


def action_masks(environment, assistance_enabled):
    masks = [list(row) for row in environment.get_action_masks()]
    if not assistance_enabled:
        for mask in masks:
            for index in ASSIST_INDICES:
                mask[index] = False
    return masks


def load_enabled_agents(algorithm, mode, seed, environment):
    import torch
    options = PPO_SETTINGS
    state_size = len(environment.state_bin_edges)
    if algorithm == "ippo":
        folder = (INITIAL_RESULTS / "models" / "ippo" / FORMULATION / f"seed_{seed}"
                  if mode == "global" else
                  FOLLOWUP_RESULTS / "models" / "ippo" / mode / FORMULATION / f"seed_{seed}")
        agents = []
        for region in range(4):
            agent = PPOAgent(state_size, len(ACTION_NAMES_V2), seed * 10 + region,
                options["learning_rate"], GAMMA, options["gae_lambda"], options["clip_ratio"],
                options["entropy_coefficient"], options["value_coefficient"], options["update_epochs"],
                options["minibatch_size"], options["hidden_size"], environment.encode_agent_observation)
            agent.load(folder / f"region_{region}.pt")
            agents.append(agent)
        return agents
    folder = FOLLOWUP_RESULTS / "models" / "mappo" / mode / FORMULATION / f"seed_{seed}"
    agent = MAPPOAgent(state_size, 4, len(ACTION_NAMES_V2), seed * 10,
        options["learning_rate"], GAMMA, options["gae_lambda"], options["clip_ratio"],
        options["entropy_coefficient"], options["value_coefficient"], options["update_epochs"],
        options["minibatch_size"], options["hidden_size"])
    checkpoint = torch.load(folder / "region_0.pt", map_location="cpu", weights_only=True)
    agent.actors.load_state_dict(checkpoint["actors"])
    agent.critic.load_state_dict(checkpoint["critic"])
    return [agent]


def make_new_agents(algorithm, seed, environment):
    options = PPO_SETTINGS
    state_size = len(environment.state_bin_edges)
    if algorithm == "ippo":
        return [PPOAgent(state_size, len(ACTION_NAMES_V2), seed * 10 + i,
            options["learning_rate"], GAMMA, options["gae_lambda"], options["clip_ratio"],
            options["entropy_coefficient"], options["value_coefficient"], options["update_epochs"],
            options["minibatch_size"], options["hidden_size"], environment.encode_agent_observation)
            for i in range(4)]
    return [MAPPOAgent(state_size, 4, len(ACTION_NAMES_V2), seed * 10,
        options["learning_rate"], GAMMA, options["gae_lambda"], options["clip_ratio"],
        options["entropy_coefficient"], options["value_coefficient"], options["update_epochs"],
        options["minibatch_size"], options["hidden_size"])]


def training_run(algorithm, mode, seed, scales):
    import torch
    torch.set_num_threads(1)
    rng = random.Random(seed)
    environment = make_env()
    agents = make_new_agents(algorithm, seed, environment)
    histories, total_interactions, episode = [], 0, 0
    started = time.perf_counter()
    while total_interactions < INTERACTION_BUDGET:
        episode += 1
        if episode > MAX_EPISODES:
            raise RuntimeError(f"Could not reach budget for {algorithm}/{mode}/seed {seed}")
        observations = environment.reset(rng.randrange(1_000_000))
        done, years, action_counts = False, 0, Counter()
        while not done:
            masks = action_masks(environment, assistance_enabled=False)
            if algorithm == "mappo":
                numeric = [environment.encode_agent_observation(x) for x in observations]
                states, ids, logps, values, saved_masks = agents[0].act(numeric, masks)
                decisions = None
            else:
                decisions = [agents[i].act(observations[i], masks[i]) for i in range(4)]
                states = [row[0] for row in decisions]
                ids = [row[1] for row in decisions]
            actions = [ACTION_NAMES_V2[index] for index in ids]
            next_observations, terminated, truncated, info = environment.step(actions)
            done = terminated or truncated
            rewards, _ = reward_components(observations, next_observations, info,
                                            mode, FORMULATION, scales)
            for name in actions:
                action_counts[name] += 1
            if algorithm == "mappo":
                active = [bool(row["active"]) for row in observations]
                agents[0].remember(states, ids, rewards, logps, values, saved_masks, active, done)
            else:
                for region, row in enumerate(decisions):
                    agents[region].remember(row[0], row[1], rewards[region], row[2], row[3], done, row[4])
            observations = next_observations
            years += 1
        for agent in agents:
            agent.update()
        total_interactions += years
        histories.append({"algorithm": algorithm, "reward_mode": mode, "training_seed": seed,
            "assistance_enabled": False, "episode": episode, "episode_years": years,
            "cumulative_environment_year_interactions": total_interactions,
            "global_collapsed": bool(info["global_collapse"]["collapsed"]),
            "mitigation_action_fraction": sum(v for k, v in action_counts.items() if k.startswith("mitigate_"))/(4*years),
            "development_action_fraction": sum(v for k, v in action_counts.items() if k.startswith("develop_"))/(4*years),
            "assistance_action_fraction": sum(v for k, v in action_counts.items() if k.startswith("assist_"))/(4*years),
        })
        if episode % 200 == 0:
            print(f"DISABLED {algorithm} {mode} seed {seed} episode {episode}", flush=True)
    timing = {"algorithm": algorithm, "reward_mode": mode, "training_seed": seed,
        "assistance_enabled": False, "episodes": episode, "interaction_budget": INTERACTION_BUDGET,
        "actual_environment_year_interactions": total_interactions,
        "interaction_overshoot": total_interactions - INTERACTION_BUDGET,
        "training_seconds": time.perf_counter() - started}
    return agents, histories, timing


def evaluate(algorithm, agents, mode, condition, training_seed, eval_seed, scales):
    enabled = condition == "enabled"
    environment = make_env()
    observations = environment.reset(eval_seed)
    done, years, actions_by_region = False, 0, [Counter() for _ in REGIONS]
    trajectories, transfers, reward_parts = [], [], Counter()
    pending_transfers = []
    while not done:
        masks = action_masks(environment, assistance_enabled=enabled)
        if algorithm == "mappo":
            numeric = [environment.encode_agent_observation(x) for x in observations]
            ids = agents[0].select_actions(numeric, masks, deterministic=True)
        else:
            ids = [agents[i].select_action(observations[i], deterministic=True, valid_actions=masks[i])
                   for i in range(4)]
        actions = [ACTION_NAMES_V2[index] for index in ids]
        for record in pending_transfers:
            record["recipient_action_next_year"] = actions[record["recipient_index"]]
        pending_transfers = []
        next_observations, terminated, truncated, info = environment.step(actions)
        done = terminated or truncated
        _, components = reward_components(observations, next_observations, info,
                                           mode, FORMULATION, scales)
        for key, value in components.items():
            reward_parts[key] += value
        ledger = info.get("transfer", {}).get("ledger", [])
        for row in ledger:
            if not row.get("accepted"):
                continue
            donor, recipient = int(row["donor"]), int(row["recipient"])
            record = {"algorithm": algorithm, "reward_mode": mode, "condition": condition,
                "training_seed": training_seed, "evaluation_seed": eval_seed,
                "year": info["step"], "donor_index": donor, "donor_region": REGIONS[donor],
                "recipient_index": recipient, "recipient_region": REGIONS[recipient],
                "transfer_tier": row["tier"], "amount_debited": row["amount"],
                "recipient_credit": row["recipient_credit"], "transaction_cost": row["transaction_cost"],
                "donor_currency_before": observations[donor]["currency"],
                "recipient_currency_before": observations[recipient]["currency"],
                "donor_EDI_before": observations[donor]["EDI"],
                "recipient_EDI_before": observations[recipient]["EDI"],
                "donor_regional_risk_before": observations[donor]["regional_risk"],
                "recipient_regional_risk_before": observations[recipient]["regional_risk"],
                "global_risk_before": observations[0]["global_risk"],
                "recipient_action_same_year": actions[recipient],
                "recipient_action_next_year": "episode_ended" if done else "pending"}
            transfers.append(record)
            if not done:
                pending_transfers.append(record)
        for region, action in enumerate(actions):
            actions_by_region[region][action] += 1
            economy = info["regional_economy"][region]
            ledger_out = next((row for row in ledger if row.get("accepted") and row.get("donor") == region), None)
            received = [row for row in ledger if row.get("accepted") and row.get("recipient") == region]
            trajectories.append({"algorithm": algorithm, "reward_mode": mode, "condition": condition,
                "training_seed": training_seed, "evaluation_seed": eval_seed, "year": info["step"],
                "region": REGIONS[region], "action": action, "EDI": economy["EDI"],
                "currency": economy["currency"], "regional_risk": info["regional_risk"][region],
                "global_risk": info["global_risk"], "development_spending": economy["development_cost"],
                "mitigation_spending": economy["investment_cost"],
                "transfer_sent": ledger_out["amount"] if ledger_out else 0.0,
                "transfer_received": sum(row["recipient_credit"] for row in received),
                "PM2.5_ug_m3": info["stocks"]["PM2.5"][region], "CO2_ppm": info["stocks"]["CO2"],
                "nitrate_mg_N_L": 1000 * info["stocks"]["Nitrate-N"][region] / environment.config.nitrate["water_volume_m3"],
                "lead_total_kg": info["stocks"]["Lead"][region],
                "global_collapsed": bool(info["global_collapse"]["collapsed"]),
                "regional_collapsed": bool(info["regional_collapse"][region]["collapsed"]),
            })
        observations = next_observations
        years += 1
    final = [row for row in trajectories if row["year"] == years]
    total_decisions = 4 * years
    summary = {"algorithm": algorithm, "reward_mode": mode, "condition": condition,
        "assistance_enabled": enabled, "training_seed": training_seed, "evaluation_seed": eval_seed,
        "years_observed": years, "global_collapsed": bool(info["global_collapse"]["collapsed"]),
        "global_collapse_year": years if info["global_collapse"]["collapsed"] else "",
        "final_mean_EDI": statistics.mean(row["EDI"] for row in final),
        "final_EDI_gini": gini([row["EDI"] for row in final]),
        "final_mean_currency": statistics.mean(row["currency"] for row in final),
        "final_currency_gini": gini([row["currency"] for row in final]),
        "final_global_risk": info["global_risk"], "peak_global_risk": max(row["global_risk"] for row in trajectories),
        "mitigation_action_fraction": sum(v for counts in actions_by_region for a,v in counts.items() if a.startswith("mitigate_"))/total_decisions,
        "development_action_fraction": sum(v for counts in actions_by_region for a,v in counts.items() if a.startswith("develop_"))/total_decisions,
        "assistance_action_fraction": sum(v for counts in actions_by_region for a,v in counts.items() if a.startswith("assist_"))/total_decisions,
        "assistance_events": len(transfers), "transfer_amount_total": sum(row["amount_debited"] for row in transfers),
        "recipient_credit_total": sum(row["recipient_credit"] for row in transfers),
        "transaction_cost_total": sum(row["transaction_cost"] for row in transfers),
        "development_spending_total": sum(row["development_spending"] for row in trajectories),
        "mitigation_spending_total": sum(row["mitigation_spending"] for row in trajectories),
        "reward_component_sums": json.dumps(dict(reward_parts), sort_keys=True),
        "action_counts_by_region": json.dumps([dict(row) for row in actions_by_region], sort_keys=True),
    }
    return summary, trajectories, transfers


def gini(values):
    import numpy as np
    x = np.sort(np.maximum(np.asarray(values, dtype=float), 0))
    if not len(x) or x.sum() == 0:
        return 0.0
    n = len(x)
    return float(2 * np.dot(np.arange(1, n + 1), x) / (n * x.sum()) - (n + 1) / n)


def evaluate_baselines():
    rows = []
    for condition in ("enabled", "disabled"):
        for policy in BASELINES:
            for seed in EVAL_SEEDS:
                environment = make_env()
                observations = environment.reset(seed)
                done = False
                while not done:
                    masks = action_masks(environment, condition == "enabled")
                    actions = [baseline_action(policy, observations[i], masks[i]) for i in range(4)]
                    observations, terminated, truncated, info = environment.step(actions)
                    done = terminated or truncated
                rows.append({"policy": policy, "assistance_condition": condition,
                    "evaluation_seed": seed, "years_observed": info["step"],
                    "global_collapsed": bool(info["global_collapse"]["collapsed"]),
                    "final_global_risk": info["global_risk"],
                    "final_mean_EDI": statistics.mean(x["EDI"] for x in info["regional_economy"]),
                    "assistance_events": sum(1 for action in actions if action.startswith("assist_"))})
    return rows


def main():
    import torch
    torch.set_num_threads(1)
    OUTPUT.mkdir(parents=True, exist_ok=False)
    scales = json.loads(SCALE_SOURCE.read_text(encoding="utf-8"))["normalization_scales"]
    settings = {"objective": "Estimate the effect of allowing voluntary assistance actions under the same frozen dynamics.",
        "environment": "Frozen v2 reference local pollutants, adverse synthetic external CO2, 40-year episodes.",
        "environment_dynamics_modified": False,
        "intervention": "The disabled condition masks assistance actions from policy selection; currency transfer equations, fee, and all other dynamics are unchanged.",
        "reward_formulation": FORMULATION, "reward_modes": list(REWARD_MODES),
        "reward_equations_source": "marl_reward_scale_followup_experiment.reward_components; existing P95-normalized equations and fixed collapse penalties.",
        "normalization_scales_frozen_from": str(SCALE_SOURCE), "normalization_scales": scales,
        "algorithms": list(ALGORITHMS), "training_seeds": list(SEEDS),
        "held_out_evaluation_seeds": list(EVAL_SEEDS), "interaction_budget_environment_years": INTERACTION_BUDGET,
        "enabled_policies": "Reused saved normalized_p95 policies from the previous reward-scale experiments; their logged training interactions are within the same approximate budget and preserved in source folders.",
        "disabled_policies": "Retrained from scratch for exactly 40,000 environment-year interactions (final episode overshoot under 40), same seeds, architecture, reward, observations, action indices, and feasible-action mask except assistance unavailable.",
        "transfer_equations": "Donor pays 5% or 20% of start-year currency; recipient receives 90% of debit; 10% is an explicit transaction cost. Same-year incoming aid cannot fund outgoing aid.",
        "interpretation": "Compare shared environmental/economic outcomes and transfers; transfer counts alone do not establish cooperation.",
    }
    (OUTPUT / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    baseline_rows = evaluate_baselines()
    write_csv(OUTPUT / "deterministic_baselines.csv", baseline_rows)
    histories, timings, summaries, trajectories, transfers = [], [], [], [], []
    for algorithm in ALGORITHMS:
        for mode in REWARD_MODES:
            for seed in SEEDS:
                print(f"START {algorithm} {mode} seed {seed}", flush=True)
                environment = make_env()
                enabled_agents = load_enabled_agents(algorithm, mode, seed, environment)
                for eval_seed in EVAL_SEEDS:
                    result, trace, ledger = evaluate(algorithm, enabled_agents, mode, "enabled", seed, eval_seed, scales)
                    summaries.append(result); trajectories.extend(trace); transfers.extend(ledger)
                disabled_agents, history, timing = training_run(algorithm, mode, seed, scales)
                histories.extend(history); timings.append({**timing, "source_enabled_training_interactions": "from source training histories"})
                model_dir = OUTPUT / "models" / algorithm / mode / f"seed_{seed}"
                model_dir.mkdir(parents=True, exist_ok=True)
                if algorithm == "ippo":
                    for region, agent in enumerate(disabled_agents):
                        agent.save(model_dir / f"region_{region}.pt")
                else:
                    import torch
                    torch.save({"actors": disabled_agents[0].actors.state_dict(),
                                "critic": disabled_agents[0].critic.state_dict()}, model_dir / "region_0.pt")
                for eval_seed in EVAL_SEEDS:
                    result, trace, ledger = evaluate(algorithm, disabled_agents, mode, "disabled", seed, eval_seed, scales)
                    summaries.append(result); trajectories.extend(trace); transfers.extend(ledger)
                write_csv(OUTPUT / "training_history.csv", histories)
                write_csv(OUTPUT / "training_summary.csv", timings)
                write_csv(OUTPUT / "evaluation_summary.csv", summaries)
                write_csv(OUTPUT / "evaluation_trajectories.csv", trajectories)
                write_csv(OUTPUT / "financial_transfers.csv", transfers)
                print(f"DONE {algorithm} {mode} seed {seed}", flush=True)
    print(f"Saved financial assistance ablation to {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()

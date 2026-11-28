"""Read-only diagnostics of saved IPPO/MAPPO policies that collapsed.

This script does not train, update, or overwrite models. It replays every saved
checkpoint on its paired adverse evaluation seed, measures masked policy
probabilities/action availability, recomputes reward components, and compares
critic values with realized discounted returns.
"""
from __future__ import annotations

import csv
import json
import statistics
from collections import Counter
from pathlib import Path

import torch

from study_3_pollutant_dynamics.marl_ppo_experiment import (
    REWARD_COEFFICIENTS, REWARD_MODES, SEEDS,
    build_agents, make_environment,
)
from study_3_pollutant_dynamics.rl_formulation_v2 import make_reward_function_v2

ROOT = Path(__file__).resolve().parent
MODEL_RESULTS = ROOT / "results" / "marl_ppo_20261128_103102"
OUTPUT = ROOT / "results" / "marl_ppo_failure_audit_20261128"
GAMMA = 0.95


def write_csv(path: Path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_agents(algorithm, reward_mode, seed, env):
    agents = build_agents(algorithm, env, seed)
    folder = MODEL_RESULTS / "models" / algorithm / reward_mode / f"seed_{seed}"
    if algorithm == "ippo":
        for region, agent in enumerate(agents):
            agent.load(str(folder / f"region_{region}.pt"))
    else:
        checkpoint = torch.load(folder / "mappo.pt", map_location="cpu", weights_only=True)
        agents.actors.load_state_dict(checkpoint["actors"])
        agents.critic.load_state_dict(checkpoint["critic"])
    return agents


def probability_record(algorithm, agents, env, observations, masks):
    encoded = [env.encode_agent_observation(obs) for obs in observations]
    if algorithm == "mappo":
        joint = torch.as_tensor(encoded, dtype=torch.float32).reshape(1, -1)
        with torch.no_grad():
            values = agents.critic(joint).squeeze(0).tolist()
    else:
        values = []
    rows = []
    actions = []
    for region, observation in enumerate(observations):
        if algorithm == "ippo":
            agent = agents[region]
            state = torch.as_tensor(agent._encode(observation), dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                logits, value = agent._policy_and_value(state)
                masked_logits = agent._masked_logits(logits, masks[region])
                distribution = torch.distributions.Categorical(logits=masked_logits)
                probabilities = distribution.probs.squeeze(0).cpu().tolist()
                entropy = float(distribution.entropy().item())
                value = float(value.item())
        else:
            actor = agents.actors[region]
            state = torch.as_tensor(encoded[region], dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                logits = actor["head"](actor["body"](state))
                masked_logits = agents._masked_logits(logits, masks[region])
                distribution = torch.distributions.Categorical(logits=masked_logits)
                probabilities = distribution.probs.squeeze(0).cpu().tolist()
                entropy = float(distribution.entropy().item())
            value = float(values[region])
        action_index = int(max(range(len(probabilities)), key=probabilities.__getitem__))
        action = env.action_names[action_index]
        valid_count = sum(bool(x) for x in masks[region])
        groups = {
            "develop": sum(p for p, name in zip(probabilities, env.action_names) if name.startswith("develop_")),
            "mitigate": sum(p for p, name in zip(probabilities, env.action_names) if name.startswith("mitigate_")),
            "assist": sum(p for p, name in zip(probabilities, env.action_names) if name.startswith("assist_")),
            "prepare": sum(p for p, name in zip(probabilities, env.action_names) if name.startswith("prepare_")),
            "maintain": probabilities[env.action_names.index("maintain")],
        }
        rows.append({"region": region, "state": encoded[region], "active": bool(observation["active"]),
            "action": action, "chosen_probability": probabilities[action_index],
            "policy_entropy_nats": entropy,
            "normalized_entropy": entropy / max(1e-12, __import__("math").log(valid_count)) if valid_count > 1 else 0.0,
            "valid_action_count": valid_count,
            "mitigation_valid_count": sum(bool(masks[region][i]) for i, name in enumerate(env.action_names) if name.startswith("mitigate_")),
            "any_mitigation_valid": any(bool(masks[region][i]) for i, name in enumerate(env.action_names) if name.startswith("mitigate_")),
            "critic_value": value, **{f"prob_{key}": value for key, value in groups.items()}})
        actions.append(action)
    return actions, rows


def reward_components(observations, next_observations, info):
    count = len(observations)
    edi = [float(nxt["EDI"] - old["EDI"]) for old, nxt in zip(observations, next_observations)]
    regional_risk = [-float(nxt["regional_risk"] - old["regional_risk"])
                     for old, nxt in zip(observations, next_observations)]
    regional_collapse = [
        -REWARD_COEFFICIENTS["regional_collapse_penalty"]
        if info["regional_collapse"][i]["collapsed"] and observations[i]["active"] else 0.0
        for i in range(count)]
    global_collapse = [-REWARD_COEFFICIENTS["global_collapse_penalty"]
                       if info["global_collapse"]["collapsed"] else 0.0] * count
    global_risk = [-float(next_observations[0]["global_risk"] - observations[0]["global_risk"])] * count
    local = [edi[i] + regional_risk[i] + regional_collapse[i] + global_collapse[i]
             for i in range(count)]
    shared = statistics.mean(local) + global_risk[0]
    mixed = [REWARD_COEFFICIENTS["mixed_local_weight"] * local[i]
             + (1 - REWARD_COEFFICIENTS["mixed_local_weight"]) * shared for i in range(count)]
    return {"edi_change": edi, "regional_risk_change": regional_risk,
            "regional_collapse_penalty": regional_collapse,
            "global_collapse_penalty": global_collapse,
            "global_risk_change": global_risk,
            "local_reward": local, "global_reward": [shared] * count,
            "mixed_reward": mixed}


def audit_run(algorithm, reward_mode, seed):
    env = make_environment("adverse")
    agents = load_agents(algorithm, reward_mode, seed, env)
    eval_seed = 100000 + seed
    observations = env.reset(eval_seed)
    reward_function = make_reward_function_v2(reward_mode, **REWARD_COEFFICIENTS)
    policy_rows, component_rows = [], []
    step_rewards, step_values = [], []
    selected_actions = Counter()
    year = 0
    terminated = truncated = False
    while not (terminated or truncated):
        masks = env.get_action_masks()
        actions, diagnostics = probability_record(algorithm, agents, env, observations, masks)
        next_observations, terminated, truncated, info = env.step(actions)
        rewards = reward_function(observations, actions, info, next_observations)
        parts = reward_components(observations, next_observations, info)
        reconstructed = parts[{"local": "local_reward", "global": "global_reward", "mixed": "mixed_reward"}[reward_mode]]
        if any(abs(a - b) > 1e-9 for a, b in zip(rewards, reconstructed)):
            raise AssertionError("Reward component reconstruction diverged from frozen v2 reward")
        year += 1
        for region, record in enumerate(diagnostics):
            record.update({"algorithm": algorithm, "reward_mode": reward_mode,
                "training_seed": seed, "evaluation_seed": eval_seed, "year": year,
                "regional_risk": next_observations[region]["regional_risk"],
                "global_risk": next_observations[region]["global_risk"],
                "reward": rewards[region], "action": actions[region]})
            policy_rows.append(record)
            selected_actions[actions[region]] += 1
        component_rows.append({"algorithm": algorithm, "reward_mode": reward_mode,
            "training_seed": seed, "evaluation_seed": eval_seed, "year": year,
            **{f"{name}_mean": statistics.mean(values) for name, values in parts.items()}})
        step_rewards.append(rewards)
        step_values.append([row["critic_value"] for row in diagnostics])
        observations = next_observations

    # Compare each critic's state-value estimate to the realized discounted
    # return under the same deterministic evaluation trajectory.
    value_errors = []
    returns = [[0.0] * len(env.regions) for _ in step_rewards]
    running = [0.0] * len(env.regions)
    for t in range(len(step_rewards) - 1, -1, -1):
        running = [step_rewards[t][i] + GAMMA * running[i] for i in range(len(env.regions))]
        returns[t] = list(running)
    for t, values in enumerate(step_values):
        for i in range(len(env.regions)):
            value_errors.append({"algorithm": algorithm, "reward_mode": reward_mode,
                "training_seed": seed, "year": t + 1, "region": i,
                "critic_value": values[i], "realized_discounted_return": returns[t][i],
                "error": values[i] - returns[t][i]})

    final = info
    summary = {"algorithm": algorithm, "reward_mode": reward_mode,
        "training_seed": seed, "evaluation_seed": eval_seed, "years": year,
        "global_collapsed": bool(final["global_collapse"]["collapsed"]),
        "regional_collapse_any": any(row["collapsed"] for row in final["regional_collapse"]),
        "mitigation_valid_fraction_of_region_steps": statistics.mean(
            row["any_mitigation_valid"] for row in policy_rows),
        "mitigation_probability_mean": statistics.mean(row["prob_mitigate"] for row in policy_rows),
        "development_probability_mean": statistics.mean(row["prob_develop"] for row in policy_rows),
        "chosen_action_probability_mean": statistics.mean(row["chosen_probability"] for row in policy_rows),
        "normalized_entropy_mean": statistics.mean(row["normalized_entropy"] for row in policy_rows),
        "critic_value_mean": statistics.mean(row["critic_value"] for row in policy_rows),
        "realized_return_mean": statistics.mean(v for step in returns for v in step),
        "critic_rmse": (statistics.mean((row["error"])**2 for row in value_errors))**0.5,
        "action_distribution": json.dumps(dict(selected_actions))}
    for row in policy_rows:
        row["episode_global_collapsed"] = summary["global_collapsed"]
    return summary, policy_rows, component_rows, value_errors


def main():
    torch.set_num_threads(1)
    OUTPUT.mkdir(parents=True, exist_ok=False)
    summaries, policies, components, value_rows = [], [], [], []
    for algorithm in ("ippo", "mappo"):
        for reward_mode in REWARD_MODES:
            for seed in SEEDS:
                summary, policy, component, values = audit_run(algorithm, reward_mode, seed)
                summaries.append(summary)
                policies.extend(policy)
                components.extend(component)
                value_rows.extend(values)
                print("AUDITED", algorithm, reward_mode, seed,
                      "actions", summary["action_distribution"],
                      "mitigation probability", round(summary["mitigation_probability_mean"], 4),
                      "mask availability", round(summary["mitigation_valid_fraction_of_region_steps"], 3),
                      "normalized entropy", round(summary["normalized_entropy_mean"], 3), flush=True)
    write_csv(OUTPUT / "policy_probabilities.csv", policies)
    write_csv(OUTPUT / "reward_components.csv", components)
    write_csv(OUTPUT / "critic_value_errors.csv", value_rows)
    write_csv(OUTPUT / "diagnostic_summary.csv", summaries)
    print("Saved read-only PPO failure audit to", OUTPUT, flush=True)


if __name__ == "__main__":
    main()

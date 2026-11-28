"""Deterministic reward-scale and action-marginal audit; no agent training.

Run from the repository root:
    python -u -m study_3_pollutant_dynamics.marl_reward_scaling_audit

The script changes no production reward function or environmental dynamics.
Candidate reward equations are applied offline to existing transition fields.
Counterfactual one-step actions are branched from identical deep-copied states.
"""
from __future__ import annotations

import copy
import csv
import json
import math
import statistics
from collections import Counter
from pathlib import Path

import numpy as np

from study_3_pollutant_dynamics.integrated_environment_v2 import ACTION_NAMES_V2
from study_3_pollutant_dynamics.marl_controlled_learning_experiment import (
    ACTION_POLICIES, COEFFICIENTS, HORIZON, EVAL_SEEDS, SEEDS,
    baseline_action, make_env,
)
from study_3_pollutant_dynamics.rl_formulation_v2 import make_reward_function_v2

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "results" / "marl_reward_scaling_audit_20261128_b"
REWARD_MODES = ("local", "global", "mixed")
REGIONAL_COLLAPSE_COST = COEFFICIENTS["regional_collapse_penalty"]
GLOBAL_COLLAPSE_COST = COEFFICIENTS["global_collapse_penalty"]

FORMULATIONS = {
    "original": {"kind": "change", "economic_weight": 1.0, "environment_weight": 1.0},
    "normalized_changes": {"kind": "normalized", "economic_weight": 1.0, "environment_weight": 1.0},
    "environment_weight_5": {"kind": "change", "economic_weight": 1.0, "environment_weight": 5.0},
    "environment_weight_10": {"kind": "change", "economic_weight": 1.0, "environment_weight": 10.0},
    "absolute_risk_025": {"kind": "change", "economic_weight": 1.0, "environment_weight": 1.0, "absolute_risk_weight": 0.25},
    "absolute_risk_050": {"kind": "change", "economic_weight": 1.0, "environment_weight": 1.0, "absolute_risk_weight": 0.50},
    "absolute_risk_100": {"kind": "change", "economic_weight": 1.0, "environment_weight": 1.0, "absolute_risk_weight": 1.0},
    "progressive_half": {"kind": "change", "economic_weight": 1.0, "environment_weight": 1.0,
                         "progressive_fraction": 0.5},
    "progressive_full": {"kind": "change", "economic_weight": 1.0, "environment_weight": 1.0,
                         "progressive_fraction": 1.0},
    "combined_normalized_absolute_progressive": {
        "kind": "normalized", "economic_weight": 1.0, "environment_weight": 1.0,
        "absolute_risk_weight": 0.25, "progressive_fraction": 0.10},
    "extreme_economic": {"kind": "change", "economic_weight": 100.0, "environment_weight": 0.0},
    "extreme_environmental": {"kind": "change", "economic_weight": 0.01, "environment_weight": 100.0,
                               "absolute_risk_weight": 10.0, "progressive_fraction": 1.0},
}


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def barrier(risk: float, threshold: float) -> float:
    """Quadratic proximity cost: zero below 60% of threshold, one at threshold."""
    start = 0.60 * threshold
    if risk <= start:
        return 0.0
    return min(1.0, max(0.0, (risk - start) / (threshold - start))) ** 2


def transition_terms(old_obs, new_obs, info):
    n = len(old_obs)
    return {
        "edi_change": [float(new["EDI"] - old["EDI"]) for old, new in zip(old_obs, new_obs)],
        "regional_risk_change": [float(new["regional_risk"] - old["regional_risk"])
                                 for old, new in zip(old_obs, new_obs)],
        "regional_risk_next": [float(new["regional_risk"]) for new in new_obs],
        "global_risk_change": float(new_obs[0]["global_risk"] - old_obs[0]["global_risk"]),
        "global_risk_next": float(new_obs[0]["global_risk"]),
        "regional_new_collapse": [bool(info["regional_collapse"][i]["collapsed"])
                                  and bool(old_obs[i]["active"]) for i in range(n)],
        "global_collapse": bool(info["global_collapse"]["collapsed"]),
    }


def reward_vectors(terms, spec, mode, scales):
    n = len(terms["edi_change"])
    eco = spec.get("economic_weight", 1.0)
    env = spec.get("environment_weight", 1.0)
    if spec["kind"] == "normalized":
        eco_scale = scales["edi_change"]
        regional_scale = scales["regional_risk_change"]
        global_scale = scales["global_risk_change"]
    else:
        eco_scale = regional_scale = global_scale = 1.0
    abs_weight = spec.get("absolute_risk_weight", 0.0)
    prog_fraction = spec.get("progressive_fraction", 0.0)
    local = []
    local_components = []
    for i in range(n):
        economic = eco * terms["edi_change"][i] / eco_scale
        region_change = -env * terms["regional_risk_change"][i] / regional_scale
        abs_region = -abs_weight * terms["regional_risk_next"][i]
        region_barrier = -prog_fraction * REGIONAL_COLLAPSE_COST * barrier(
            terms["regional_risk_next"][i], 0.75)
        regional_collapse = -REGIONAL_COLLAPSE_COST if terms["regional_new_collapse"][i] else 0.0
        global_collapse = -GLOBAL_COLLAPSE_COST if terms["global_collapse"] else 0.0
        component = {"economic": economic, "regional_risk_change": region_change,
            "regional_absolute_risk": abs_region, "regional_progressive_barrier": region_barrier,
            "regional_collapse": regional_collapse, "global_collapse": global_collapse}
        local_components.append(component)
        local.append(sum(component.values()))
    global_env_change = -env * terms["global_risk_change"] / global_scale
    global_absolute = -abs_weight * terms["global_risk_next"]
    global_barrier = -prog_fraction * GLOBAL_COLLAPSE_COST * barrier(terms["global_risk_next"], 0.65)
    shared = statistics.mean(local) + global_env_change + global_absolute + global_barrier
    if mode == "local":
        rewards = local
    elif mode == "global":
        rewards = [shared] * n
    elif mode == "mixed":
        alpha = COEFFICIENTS["mixed_local_weight"]
        rewards = [alpha * local[i] + (1 - alpha) * shared for i in range(n)]
    else:
        raise ValueError(mode)
    global_components = {"global_risk_change": global_env_change,
        "global_absolute_risk": global_absolute, "global_progressive_barrier": global_barrier}
    return rewards, local_components, global_components


def official_components(old_obs, actions, info, new_obs, mode):
    """Reconstruct the original reward decomposition for exact regression check."""
    terms = transition_terms(old_obs, new_obs, info)
    local = [terms["edi_change"][i] - terms["regional_risk_change"][i]
             - REGIONAL_COLLAPSE_COST * terms["regional_new_collapse"][i]
             - GLOBAL_COLLAPSE_COST * terms["global_collapse"] for i in range(len(old_obs))]
    global_reward = statistics.mean(local) - terms["global_risk_change"]
    if mode == "local":
        return local
    if mode == "global":
        return [global_reward] * len(local)
    alpha = COEFFICIENTS["mixed_local_weight"]
    return [alpha * local[i] + (1-alpha) * global_reward for i in range(len(local))]


def deterministic_trace(policy: str, eval_seed: int, keep_states=False):
    env, observations = make_env(eval_seed)
    steps = []
    retained = []
    seen_thresholds = set()
    while True:
        year = env.step_count + 1
        masks = env.get_action_masks()
        actions = [baseline_action(policy, observations[i], masks[i]) for i in range(len(observations))]
        if keep_states:
            risk = float(observations[0]["global_risk"])
            tags = []
            if year in (1, 10, 20, 25):
                tags.append(f"year_{year}")
            for target in (0.40, 0.50, 0.55, 0.60, 0.63, 0.65):
                if target not in seen_thresholds and risk >= target:
                    seen_thresholds.add(target)
                    tags.append(f"first_global_risk_ge_{target:.2f}")
            if tags:
                retained.append({"policy": policy, "eval_seed": eval_seed, "year": year,
                    "tags": tags, "environment": copy.deepcopy(env),
                    "observations": copy.deepcopy(observations), "masks": masks,
                    "peer_actions": actions})
        new_obs, terminated, truncated, info = env.step(actions)
        steps.append({"year": year, "observations": observations, "actions": actions,
            "next_observations": new_obs, "info": info})
        observations = new_obs
        if terminated or truncated:
            return steps, retained


def build_scale_estimates(traces):
    edis, regional, global_risks = [], [], []
    for trace in traces:
        for step in trace:
            terms = transition_terms(step["observations"], step["next_observations"], step["info"])
            edis.extend(abs(x) for x in terms["edi_change"])
            regional.extend(abs(x) for x in terms["regional_risk_change"])
            global_risks.append(abs(terms["global_risk_change"]))
    def p95(values):
        result = float(np.quantile(values, 0.95))
        return max(result, 1e-8)
    return {"edi_change": p95(edis), "regional_risk_change": p95(regional),
            "global_risk_change": p95(global_risks)}


def main():
    OUTPUT.mkdir(parents=True, exist_ok=False)
    traces = {}
    states = []
    for policy in ACTION_POLICIES:
        for seed, eval_seed in zip(SEEDS, EVAL_SEEDS):
            trace, retained = deterministic_trace(policy, eval_seed, keep_states=(policy == "threshold_based"))
            traces[(policy, seed)] = trace
            states.extend(retained)
    scales = build_scale_estimates(list(traces.values()))
    with (OUTPUT / "settings.json").open("w", encoding="utf-8") as handle:
        json.dump({"environment": "Frozen Study 3 v2; local reference, adverse external CO2; 40-year horizon",
            "policies": list(ACTION_POLICIES), "reward_modes": list(REWARD_MODES),
            "reward_coefficients_original": COEFFICIENTS, "normalization_scales_p95": scales,
            "risk_barrier_equation": "phi(risk, tau) = 0 if risk <= .60*tau; otherwise min(1, ((risk-.60*tau)/(.40*tau))^2)",
            "regional_threshold": 0.75, "global_threshold": 0.65,
            "collapse_costs_unchanged": {"regional": REGIONAL_COLLAPSE_COST, "global": GLOBAL_COLLAPSE_COST},
            "normalized_scale_method": "95th percentile absolute per-step component change across all six deterministic policies x three held-out seeds; no survival target used",
            "counterfactual_protocol": "From threshold-policy adverse states, deep-copy the exact environment state, hold peer actions fixed to threshold policy actions, change only the target region action, and replay the same environment RNG state.",
            "environment_modified": False, "agent_training": False}, handle, indent=2)

    episode_rows, trajectory_rows, component_rows = [], [], []
    official = {mode: make_reward_function_v2(mode, **COEFFICIENTS) for mode in REWARD_MODES}
    for (policy, seed), trace in traces.items():
        for formulation, spec in FORMULATIONS.items():
            for mode in REWARD_MODES:
                cumulative = 0.0
                discounted = 0.0
                parts_totals = Counter()
                for t, step in enumerate(trace):
                    terms = transition_terms(step["observations"], step["next_observations"], step["info"])
                    rewards, local_parts, global_parts = reward_vectors(terms, spec, mode, scales)
                    if formulation == "original":
                        exact = official[mode](step["observations"], step["actions"], step["info"], step["next_observations"])
                        assert all(abs(a-b) < 1e-9 for a,b in zip(rewards, exact)), (policy, seed, mode)
                    mean_reward = statistics.mean(rewards)
                    cumulative += mean_reward
                    discounted += (0.95 ** t) * mean_reward
                    for name in local_parts[0]:
                        parts_totals[name] += (0.95 ** t) * statistics.mean(row[name] for row in local_parts)
                    for name, value in global_parts.items():
                        parts_totals[name] += (0.95 ** t) * value
                    trajectory_rows.append({"policy": policy, "training_seed_pair": seed,
                        "evaluation_seed": EVAL_SEEDS[SEEDS.index(seed)], "formulation": formulation,
                        "reward_mode": mode, "year": step["year"],
                        "immediate_reward_mean_region": mean_reward,
                        "cumulative_reward_mean_region": cumulative,
                        "discounted_return_so_far_mean_region": discounted,
                        "mean_EDI_change": statistics.mean(terms["edi_change"]),
                        "mean_regional_risk_change": statistics.mean(terms["regional_risk_change"]),
                        "global_risk": terms["global_risk_next"],
                        "collapsed": terms["global_collapse"]})
                episode_rows.append({"policy": policy, "training_seed_pair": seed,
                    "evaluation_seed": EVAL_SEEDS[SEEDS.index(seed)], "years": len(trace),
                    "global_collapsed": trace[-1]["info"]["global_collapse"]["collapsed"],
                    "formulation": formulation, "reward_mode": mode,
                    "cumulative_return_mean_region": cumulative,
                    "discounted_return_mean_region": discounted,
                    **{f"discounted_{name}": value for name, value in parts_totals.items()}})

    # Same-state one-step action counterfactuals: original transitions among
    # available development/mitigation actions, all formulations evaluated.
    marginal_rows = []
    actions_to_compare = ("develop_Services", "mitigate_prevention", "mitigate_cleanup", "mitigate_balanced")
    for context in states:
        env = context["environment"]
        observations = context["observations"]
        masks = context["masks"]
        peers = list(context["peer_actions"])
        for region in range(len(env.regions)):
            feasible = [action for action in actions_to_compare
                        if masks[region][ACTION_NAMES_V2.index(action)]]
            # Keep only states where both action families are available.
            if not any(action.startswith("develop_") for action in feasible) or not any(
                    action.startswith("mitigate_") for action in feasible):
                continue
            action_outcomes = {}
            for action in feasible:
                branch = copy.deepcopy(env)
                joint_actions = list(peers)
                joint_actions[region] = action
                next_obs, terminated, truncated, info = branch.step(joint_actions)
                action_outcomes[action] = (next_obs, info, joint_actions)
            for action, (next_obs, info, joint_actions) in action_outcomes.items():
                terms = transition_terms(observations, next_obs, info)
                for formulation, spec in FORMULATIONS.items():
                    for mode in REWARD_MODES:
                        rewards, _, _ = reward_vectors(terms, spec, mode, scales)
                        marginal_rows.append({"baseline_state_policy": context["policy"],
                            "evaluation_seed": context["eval_seed"], "state_year": context["year"],
                            "state_tags": ";".join(context["tags"]),
                            "global_risk_before": observations[0]["global_risk"],
                            "region": env.regions[region], "action": action,
                            "formulation": formulation, "reward_mode": mode,
                            "immediate_reward_target_region": rewards[region],
                            "immediate_reward_mean_region": statistics.mean(rewards),
                            "global_risk_after": next_obs[0]["global_risk"],
                            "regional_risk_after": next_obs[region]["regional_risk"],
                            "EDI_after": next_obs[region]["EDI"],
                            "global_terminated": bool(terminated), "global_truncated": bool(truncated)})
    # Attach matched development-minus-mitigation action deltas.
    pair_keys = ["baseline_state_policy", "evaluation_seed", "state_year", "region", "formulation", "reward_mode"]
    marginal_df = __import__("pandas").DataFrame(marginal_rows)
    if not marginal_df.empty:
        dev = marginal_df[marginal_df.action == "develop_Services"].set_index(pair_keys)["immediate_reward_target_region"]
        for mitigation in ("mitigate_prevention", "mitigate_cleanup", "mitigate_balanced"):
            series = marginal_df[marginal_df.action == mitigation].set_index(pair_keys)["immediate_reward_target_region"]
            difference = dev.subtract(series, fill_value=float("nan"))
            map_values = difference.to_dict()
            marginal_df[f"develop_minus_{mitigation}_target_reward"] = [
                map_values.get(tuple(row[key] for key in pair_keys), float("nan")) for _, row in marginal_df.iterrows()]
    write_csv(OUTPUT / "deterministic_returns.csv", episode_rows)
    write_csv(OUTPUT / "reward_trajectories.csv", trajectory_rows)
    write_csv(OUTPUT / "reward_components_discounted.csv", episode_rows)
    write_csv(OUTPUT / "counterfactual_marginals.csv", marginal_df.to_dict("records"))
    print("Saved deterministic reward audit to", OUTPUT, "normalization scales", scales,
          "retained same-state contexts", len(states), "marginal rows", len(marginal_rows), flush=True)


if __name__ == "__main__":
    main()

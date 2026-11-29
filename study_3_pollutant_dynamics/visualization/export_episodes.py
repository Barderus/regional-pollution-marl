"""Export replayable Study 3 v2 episodes for the static browser visualizer.

This script evaluates existing deterministic baselines and saved P95 IPPO/MAPPO
checkpoints. It never trains or saves agent parameters.
"""
from __future__ import annotations

import json
from pathlib import Path

from study_3_pollutant_dynamics.catastrophes import REGIONAL_NEIGHBORS
from study_3_pollutant_dynamics.environment_v2_parameters import REGIONS
from study_3_pollutant_dynamics.integrated_environment_v2 import ACTION_NAMES_V2
from study_3_pollutant_dynamics.marl_controlled_learning_experiment import baseline_action
from study_3_pollutant_dynamics.marl_financial_assistance_ablation import (
    FORMULATION, INITIAL_RESULTS, FOLLOWUP_RESULTS, load_enabled_agents,
)
from study_3_pollutant_dynamics.marl_reward_scale_followup_experiment import reward_components
from study_3_pollutant_dynamics.marl_reward_scale_learning_experiment import EVAL_SEEDS
from study_3_pollutant_dynamics.run_training import _make_environment_v2


ROOT = Path(__file__).resolve().parent
STUDY_ROOT = ROOT.parent
OUTPUT = ROOT / "data"
TRAIN_SEED = 11
EVALUATION_SEED = int(EVAL_SEEDS[0])
HORIZON = 40
EXTERNAL_CO2 = "adverse"
LOCAL_POLLUTION = "reference"
INCOME_RETENTION = 0.60
REWARD_MODES = ("local", "global", "mixed")
ALGORITHMS = ("ippo", "mappo")
BASELINES = ("maintain", "development_only", "prevention_only", "cleanup_only",
             "balanced_mitigation", "threshold_based")
SCALE_SOURCE = INITIAL_RESULTS / "settings.json"
REGION_NAMES = tuple(REGIONS)
POLLUTANT_LABELS = {
    "PM2.5": ("PM2.5", "µg/m³", "PM2.5_ug_m3"),
    "CO2": ("CO₂", "ppm", "CO2_ppm"),
    "Nitrate-N": ("Nitrate-N", "mg N/L", "Nitrate-N_mg_L"),
    "Lead": ("Lead in soil", "mg Pb/kg soil", "Lead_total_mg_kg"),
}


def environment():
    settings = {"episode_years": HORIZON, "income_retention_fraction": INCOME_RETENTION,
                "local_pollution_scenario": LOCAL_POLLUTION,
                "co2_external_condition": EXTERNAL_CO2}
    return _make_environment_v2("reference", settings)


def json_value(value):
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(item) for item in value]
    if hasattr(value, "item"):
        return value.item()
    return value


def pollutant_snapshot(env, region_index, observation, severity):
    lead_mg_kg = observation["Lead_total_kg"] / env.config.lead["soil_mass_kg"] * 1_000_000
    values = {
        "PM2.5": observation["PM2.5_ug_m3"],
        "CO2": observation["CO2_ppm"],
        "Nitrate-N": observation["Nitrate-N_mg_L"],
        "Lead": lead_mg_kg,
    }
    result = {}
    for key, (label, unit, _) in POLLUTANT_LABELS.items():
        assessment = severity[region_index][key]
        result[key] = {"label": label, "value": float(values[key]), "unit": unit,
                       "score": float(assessment["score"]), "category": assessment["category"],
                       "category_thresholds": json_value(assessment["category_thresholds"])}
    result["Lead"]["total_mass_kg"] = float(observation["Lead_total_kg"])
    return result


def state_record(env, observations, year, info=None, actions=None, rewards=None):
    if info is None:
        global_risk = env.global_risk
        regional_risk = env.regional_risks
        severity = env.severity
        active = env.active
        income = env.income_base
        collapsed_regions = [tracker.collapsed for tracker in env.regional_collapse]
        regional_countdowns = [tracker.countdown_remaining for tracker in env.regional_collapse]
        global_collapsed = env.global_collapse.collapsed
        global_countdown = env.global_collapse.countdown_remaining
        catastrophe = None
        transfer = {"ledger": [], "transaction_cost_total": 0.0}
    else:
        global_risk = info["global_risk"]
        regional_risk = info["regional_risk"]
        severity = info["severity"]
        active = info["active_regions"]
        income = [row["gross_income"] for row in info["regional_economy"]]
        collapsed_regions = [row["collapsed"] for row in info["regional_collapse"]]
        regional_countdowns = [row["countdown_remaining"] for row in info["regional_collapse"]]
        global_collapsed = info["global_collapse"]["collapsed"]
        global_countdown = info["global_collapse"]["countdown_remaining"]
        catastrophe = info.get("catastrophe")
        transfer = info.get("transfer", {"ledger": [], "transaction_cost_total": 0.0})

    regions = []
    for index, name in enumerate(REGION_NAMES):
        observation = observations[index]
        if info is None:
            economic = {"gross_income": float(income[index]), "development_cost": 0.0,
                        "investment_cost": 0.0, "DPI": float(env.dpi[index]),
                        "sector_shares": dict(env.sector_shares[index]),
                        "damage_by_pollutant": dict(env.exposure_memory[index]),
                        "potential_growth": None, "pollution_productivity": None,
                        "pollution_regression": None, "event_edi_loss": None,
                        "net_edi_change": None}
            executed_action = None
        else:
            economic = info["regional_economy"][index]
            executed_action = economic["action"]
        regions.append({
            "id": name,
            "EDI": float(observation["EDI"]),
            "currency": float(observation["currency"]),
            "income": float(economic["gross_income"]),
            "income_label": "initial annual income base" if info is None else "gross income this year",
            "regional_risk": float(regional_risk[index]),
            "regional_risk_threshold": float(env.parameters["regional_critical_threshold"]),
            "active": bool(active[index]),
            "collapsed": bool(collapsed_regions[index]),
            "collapse_countdown": regional_countdowns[index],
            "DPI": float(observation["DPI"]),
            "sector_shares": json_value(economic["sector_shares"]),
            "environmental_damage_memory": json_value(economic["damage_by_pollutant"]),
            "growth_effects": {
                "potential_growth_edi_points": json_value(economic["potential_growth"]),
                "pollution_productivity_factor": json_value(economic["pollution_productivity"]),
                "risk_regression_edi_points": json_value(economic["pollution_regression"]),
                "catastrophe_edi_loss_points": json_value(economic["event_edi_loss"]),
                "net_edi_change_points": json_value(economic["net_edi_change"]),
            },
            "pollutants": pollutant_snapshot(env, index, observation, severity),
            "action": None if actions is None else {
                "selected": actions[index], "executed": executed_action,
                "reward": None if rewards is None else float(rewards[index]),
            },
            "spending": {"development": float(economic["development_cost"]),
                         "mitigation": float(economic["investment_cost"])},
        })

    transfer_rows = []
    for entry in transfer.get("ledger", ()):
        if entry.get("accepted"):
            transfer_rows.append({
                "donor": REGION_NAMES[entry["donor"]],
                "recipient": REGION_NAMES[entry["recipient"]],
                "amount_debited": float(entry["amount"]),
                "amount_credited": float(entry["recipient_credit"]),
                "transaction_cost": float(entry["transaction_cost"]),
            })
    return {
        "year": int(year), "global_risk": float(global_risk),
        "global_risk_threshold": float(env.parameters["global_critical_threshold"]),
        "average_EDI": sum(region["EDI"] for region in regions) / len(regions),
        "global_collapsed": bool(global_collapsed),
        "global_collapse_countdown": global_countdown,
        "catastrophe": json_value(catastrophe),
        "transfer_ledger": transfer_rows,
        "regions": regions,
    }


def policy_catalog(scales):
    from study_3_pollutant_dynamics.marl_financial_assistance_ablation import (
        make_env as make_loading_env,
    )
    checkpoint_env = make_loading_env()
    policies = []
    for algorithm in ALGORITHMS:
        for mode in REWARD_MODES:
            agents = load_enabled_agents(algorithm, mode, TRAIN_SEED, checkpoint_env)
            if algorithm == "ippo":
                def choose(observations, masks, agents=agents):
                    return [ACTION_NAMES_V2[agents[i].select_action(
                        observations[i], deterministic=True, valid_actions=masks[i])]
                        for i in range(len(REGION_NAMES))]
            else:
                agent = agents[0]
                def choose(observations, masks, agent=agent, checkpoint_env=checkpoint_env):
                    encoded = [checkpoint_env.encode_agent_observation(row) for row in observations]
                    indices = agent.select_actions(encoded, masks, deterministic=True)
                    return [ACTION_NAMES_V2[index] for index in indices]
            policies.append({"id": f"{algorithm}_{mode}", "label": f"{algorithm.upper()} · {mode} reward",
                             "algorithm": algorithm, "reward_mode": mode,
                             "kind": "learned checkpoint", "train_seed": TRAIN_SEED,
                             "choose": choose, "reward_mode_for_display": mode,
                             "reward_scales": scales})
    for name in BASELINES:
        def choose_baseline(observations, masks, policy_name=name):
            return [baseline_action(policy_name, observations[index], masks[index])
                    for index in range(len(REGION_NAMES))]
        label = name.replace("_", " ").title()
        policies.append({"id": "baseline_" + name, "label": f"Baseline · {label}",
                         "algorithm": "deterministic", "reward_mode": None,
                         "kind": "deterministic baseline", "train_seed": None,
                         "choose": choose_baseline, "reward_mode_for_display": None,
                         "reward_scales": scales})
    return policies


def record_policy(policy, scales):
    config, env = environment()
    observations = env.reset(EVALUATION_SEED)
    metadata = {
        "study": "Study 3", "environment_version": "Study3IntegratedEnvironmentV2",
        "policy_id": policy["id"], "policy": policy["label"],
        "policy_kind": policy["kind"], "algorithm": policy["algorithm"],
        "reward_mode": policy["reward_mode"], "reward_formulation": FORMULATION if policy["reward_mode"] else None,
        "training_seed": policy["train_seed"], "evaluation_seed": EVALUATION_SEED,
        "episode_horizon_years": HORIZON, "external_CO2_condition": EXTERNAL_CO2,
        "local_pollution_scenario": LOCAL_POLLUTION,
        "income_retention_fraction": INCOME_RETENTION,
        "normalization_scales": scales if policy["reward_mode"] else None,
        "regions": list(REGION_NAMES), "regional_neighbors": REGIONAL_NEIGHBORS,
        "regional_neighbor_link_note": "Coarse regional adjacency used for catastrophe footprint expansion; lines do not represent measured pollutant transfer.",
        "pollutants": {key: {"label": value[0], "unit": value[1], "severity_score_scale": [0, 1]}
                       for key, value in POLLUTANT_LABELS.items()},
        "visualization_scales": {"EDI": [0, 100], "pollutant_severity_score": [0, 1],
                                 "regional_risk": [0, 1], "global_risk": [0, 1]},
        "thresholds": {"regional_collapse": env.parameters["regional_critical_threshold"],
                       "global_collapse": env.parameters["global_critical_threshold"]},
        "pollutant_transfers_recorded": False,
        "episode_catastrophe_plan": json_value(env.event_plan),
    }
    frames = [state_record(env, observations, 0)]
    terminated = truncated = False
    while not (terminated or truncated):
        masks = env.get_action_masks()
        actions = policy["choose"](observations, masks)
        next_observations, terminated, truncated, info = env.step(actions)
        rewards = None
        if policy["reward_mode"]:
            rewards, _ = reward_components(observations, next_observations, info,
                                           policy["reward_mode"], FORMULATION, scales)
        frames.append(state_record(env, next_observations, info["step"], info, actions, rewards))
        observations = next_observations
    metadata.update({
        "actual_years": frames[-1]["year"], "global_collapse": frames[-1]["global_collapsed"],
        "catastrophe_triggered": bool(env.event_plan["triggered"]),
        "catastrophe_hazard": env.event_plan["hazard"],
        "catastrophe_regions": list(env.event_plan["regions"]),
        "catastrophe_year": env.event_plan["step"],
        "final_global_risk": frames[-1]["global_risk"],
        "final_average_EDI": frames[-1]["average_EDI"],
    })
    return {"metadata": metadata, "frames": frames}


def main():
    global EVALUATION_SEED, HORIZON
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=EVALUATION_SEED,
                        help="Held-out evaluation seed; does not train agents.")
    parser.add_argument("--horizon", type=int, default=HORIZON)
    args = parser.parse_args()
    if args.horizon < 1:
        parser.error("--horizon must be positive")
    EVALUATION_SEED, HORIZON = args.seed, args.horizon
    import torch
    torch.set_num_threads(1)
    if not SCALE_SOURCE.exists():
        raise FileNotFoundError(f"Frozen P95 calibration settings not found: {SCALE_SOURCE}")
    scales = json.loads(SCALE_SOURCE.read_text(encoding="utf-8"))["normalization_scales"]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    policies = policy_catalog(scales)
    manifest = {"title": "Study 3 v2 episode recordings", "episodes": []}
    for index, policy in enumerate(policies, start=1):
        episode = record_policy(policy, scales)
        filename = f"episode_{index:02d}_{policy['id']}_seed_{EVALUATION_SEED}.json"
        (OUTPUT / filename).write_text(json.dumps(episode, indent=2, ensure_ascii=False), encoding="utf-8")
        manifest["episodes"].append({
            "id": policy["id"], "label": policy["label"], "file": filename,
            "algorithm": policy["algorithm"], "reward_mode": policy["reward_mode"],
            "kind": policy["kind"], "seed": EVALUATION_SEED,
            "years": episode["metadata"]["actual_years"],
            "collapse": episode["metadata"]["global_collapse"],
            "catastrophe": episode["metadata"]["catastrophe_hazard"],
        })
        print(f"Exported {filename}: {episode['metadata']['actual_years']} years; "
              f"collapse={episode['metadata']['global_collapse']}", flush=True)
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(manifest['episodes'])} episodes to {OUTPUT}")


if __name__ == "__main__":
    main()

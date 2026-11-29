"""Matched-state action-probability probes for saved IPPO/MAPPO policies."""
from __future__ import annotations

import csv
import json
import os
import statistics
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

from study_3_pollutant_dynamics.integrated_environment_v2 import ACTION_NAMES_V2
from study_3_pollutant_dynamics.mappo_agent import MAPPOAgent
from study_3_pollutant_dynamics.marl_information_availability_experiment import (
    ENV_SETTINGS, EVAL_SEEDS, NEIGHBORS, PROFILE_BINS, PROFILES, REGIONS,
    encode_view, make_env, observation_views,
)
from study_3_pollutant_dynamics.ppo_agent import PPOAgent
from study_3_pollutant_dynamics.run_training import PPO_SETTINGS

ROOT = Path(__file__).resolve().parent
INFO_RESULTS = Path(os.environ.get(
    "STUDY3_MARL_INFO_OUTPUT",
    str(ROOT / "results" / "marl_information_availability_20261129_021213"),
))
OUTPUT = ROOT / "results" / f"marl_matched_state_probes_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
TRAIN_SEEDS = (11, 23, 37)
PROBE_YEARS = (5, 15, 25, 35)
FEATURE_LEVELS = {
    "EDI": (65.0, 80.0, 95.0),
    "currency": (0.0, 300.0, 1200.0, 2400.0),
    "PM2.5_ug_m3": (5.0, 15.0, 35.0, 70.0),
    "CO2_ppm": (350.0, 420.0, 560.0, 840.0),
    "Nitrate-N_mg_L": (1.0, 3.0, 10.0, 30.0, 60.0),
    "Lead_total_mg_kg": (18.1, 44.5, 200.0, 600.0, 1200.0),
    "Lead_mobile_kg": (0.0, 0.005, 0.02),
    "regional_risk": (0.2, 0.4, 0.6, 0.75, 0.9),
    "global_risk": (0.2, 0.4, 0.6, 0.75, 0.9),
    "collapse_countdown": (0.0, 1.0, 3.0, 6.0, 9.0),
    "permanent_damage": (0.0, 1.5, 4.5, 7.5),
    "DPI": (0.0, 20.0, 60.0, 100.0),
    "dominant_sector_index": (0.0, 1.0, 2.0, 3.0, 4.0),
    "sector_diversity": (0.0, 0.2, 0.6, 1.0),
    "recovery_years_remaining": (0.0, 1.0, 2.0, 4.0),
    "neighbor_1_EDI": (65.0, 80.0, 95.0),
    "neighbor_1_regional_risk": (0.2, 0.4, 0.6, 0.75, 0.9),
    "neighbor_2_EDI": (65.0, 80.0, 95.0),
    "neighbor_2_regional_risk": (0.2, 0.4, 0.6, 0.75, 0.9),
}
ACTION_FAMILIES = {
    "maintain": lambda name: name == "maintain",
    "development": lambda name: name.startswith("develop_"),
    "mitigation": lambda name: name.startswith("mitigate_"),
    "preparedness": lambda name: name.startswith("prepare_"),
    "assistance": lambda name: name.startswith("assist_"),
}


def write_rows(path: Path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_agents(algorithm, profile, seed, environment):
    import torch

    options = PPO_SETTINGS
    state_size = len(PROFILE_BINS[profile])
    model_dir = INFO_RESULTS / "models" / algorithm / profile / f"seed_{seed}"
    if algorithm == "ippo":
        agents = []
        for region in range(len(REGIONS)):
            agent = PPOAgent(state_size, len(ACTION_NAMES_V2), seed * 10 + region,
                             options["learning_rate"], 0.95, options["gae_lambda"],
                             options["clip_ratio"], options["entropy_coefficient"],
                             options["value_coefficient"], options["update_epochs"],
                             options["minibatch_size"], options["hidden_size"], lambda x: x)
            agent.load(model_dir / f"region_{region}.pt")
            agents.append(agent)
        return agents
    agent = MAPPOAgent(state_size, len(REGIONS), len(ACTION_NAMES_V2), seed * 10,
                       options["learning_rate"], 0.95, options["gae_lambda"],
                       options["clip_ratio"], options["entropy_coefficient"],
                       options["value_coefficient"], options["update_epochs"],
                       options["minibatch_size"], options["hidden_size"],
                       critic_state_size=len(environment.state_bin_edges))
    checkpoint = torch.load(model_dir / "centralized_critic_and_actors.pt",
                            map_location="cpu", weights_only=True)
    agent.actors.load_state_dict(checkpoint["actors"])
    agent.critic.load_state_dict(checkpoint["critic"])
    return [agent]


def policy_probabilities(agent, algorithm, region, profile, view, action_mask):
    torch = agent.torch
    encoded = encode_view(profile, view)
    state = torch.tensor([encoded], dtype=torch.float32, device=agent.device)
    mask = torch.as_tensor(action_mask, dtype=torch.bool, device=agent.device)
    with torch.no_grad():
        if algorithm == "ippo":
            features = agent.network(state)
            logits = agent.policy_head(features)
        else:
            actor = agent.actors[region]
            logits = actor["head"](actor["body"](state))
        probabilities = torch.softmax(logits.masked_fill(~mask.unsqueeze(0), -torch.inf), dim=-1)[0]
    values = probabilities.cpu().tolist()
    return {family: sum(values[i] for i, action in enumerate(ACTION_NAMES_V2) if predicate(action))
            for family, predicate in ACTION_FAMILIES.items()}


def probe_features(profile):
    available = set(PROFILE_BINS[profile])
    return [name for name in FEATURE_LEVELS if name in available]


def main():
    import torch
    torch.set_num_threads(1)
    OUTPUT.mkdir(parents=True, exist_ok=False)
    settings = {
        "objective": "Measure saved actors' local action-probability sensitivity to one observation feature at a time.",
        "source_checkpoints": str(INFO_RESULTS),
        "environment": "Frozen Study 3 v2; reference local pollutants, adverse synthetic external CO2; actor probes use states visited by the saved policy.",
        "algorithms": ["IPPO", "MAPPO"], "profiles": list(PROFILES),
        "training_seeds": list(TRAIN_SEEDS), "held_out_state_generation_seeds": list(EVAL_SEEDS),
        "state_years_sampled": list(PROBE_YEARS),
        "matched_state_method": "At each sampled real policy state, replace one feature in the actor's encoded observation while every other feature and the original valid-action mask remain fixed. Recompute categorical action probabilities.",
        "action_groups": list(ACTION_FAMILIES), "probed_features": {profile: probe_features(profile) for profile in PROFILES},
        "unobserved_gaps": ["Mitigation project status is not an actor observation and cannot be probed directly."],
        "interpretation_warning": "Counterfactual feature values may be physically inconsistent with the rest of the state. Probes measure policy sensitivity, not causal environment response or beneficial behavior.",
    }
    (OUTPUT / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    detailed = []
    for algorithm in ("ippo", "mappo"):
        for profile in PROFILES:
            for train_seed in TRAIN_SEEDS:
                environment = make_env()
                agents = load_agents(algorithm, profile, train_seed, environment)
                for eval_seed in EVAL_SEEDS:
                    observations = environment.reset(eval_seed)
                    done = False
                    while not done:
                        year = int(environment.current_step) if hasattr(environment, "current_step") else None
                        if year is None:
                            year = int(observations[0].get("year", 0))
                        views = observation_views(observations)[profile]
                        masks = environment.get_action_masks()
                        actor_inputs = [encode_view(profile, view) for view in views]
                        if algorithm == "mappo":
                            action_indices = agents[0].select_actions(actor_inputs, masks, deterministic=True)
                        else:
                            action_indices = [agents[i].select_action(actor_inputs[i], deterministic=True,
                                        valid_actions=masks[i]) for i in range(len(REGIONS))]
                        if year in PROBE_YEARS:
                            for region, original_view in enumerate(views):
                                if not observations[region]["active"]:
                                    continue
                                agent = agents[region] if algorithm == "ippo" else agents[0]
                                for feature in probe_features(profile):
                                    baseline_probability = policy_probabilities(
                                        agent, algorithm, region, profile, original_view, masks[region])
                                    for level_index, value in enumerate(FEATURE_LEVELS[feature]):
                                        altered = dict(original_view)
                                        altered[feature] = value
                                        changed_probability = policy_probabilities(
                                            agent, algorithm, region, profile, altered, masks[region])
                                        for family in ACTION_FAMILIES:
                                            detailed.append({
                                                "algorithm": algorithm, "information_profile": profile,
                                                "training_seed": train_seed, "evaluation_seed": eval_seed,
                                                "year": year, "region": REGIONS[region],
                                                "feature": feature, "probe_level_index": level_index,
                                                "probe_value": value, "reference_value": original_view[feature],
                                                "action_family": family,
                                                "reference_probability": baseline_probability[family],
                                                "probe_probability": changed_probability[family],
                                                "probability_change": changed_probability[family] - baseline_probability[family],
                                            })
                        actions = [ACTION_NAMES_V2[index] for index in action_indices]
                        next_observations, terminated, truncated, _ = environment.step(actions)
                        done = terminated or truncated
                        observations = next_observations
                print(f"Probed {algorithm} {profile} seed {train_seed}", flush=True)
    write_rows(OUTPUT / "matched_state_probe_rows.csv", detailed)

    # First average within each trained policy over regions, years, and held-out states;
    # then report variability across the three independent training seeds.
    grouped = defaultdict(list)
    for row in detailed:
        key = (row["algorithm"], row["information_profile"], row["training_seed"],
               row["feature"], row["probe_level_index"], row["probe_value"], row["action_family"])
        grouped[key].append(float(row["probability_change"]))
    seed_rows = []
    for key, values in grouped.items():
        algorithm, profile, seed, feature, level_index, value, family = key
        seed_rows.append({"algorithm": algorithm, "information_profile": profile,
            "training_seed": seed, "feature": feature, "probe_level_index": level_index,
            "probe_value": value, "action_family": family,
            "mean_probability_change_within_seed": statistics.mean(values),
            "state_probe_count": len(values)})
    write_rows(OUTPUT / "probe_summary_by_training_seed.csv", seed_rows)
    final_groups = defaultdict(list)
    for row in seed_rows:
        key = (row["algorithm"], row["information_profile"], row["feature"],
               row["probe_level_index"], row["probe_value"], row["action_family"])
        final_groups[key].append(float(row["mean_probability_change_within_seed"]))
    summary = []
    for key, values in final_groups.items():
        algorithm, profile, feature, level_index, value, family = key
        summary.append({"algorithm": algorithm, "information_profile": profile,
            "feature": feature, "probe_level_index": level_index, "probe_value": value,
            "action_family": family, "mean_probability_change": statistics.mean(values),
            "sd_across_training_seeds": statistics.stdev(values) if len(values) > 1 else 0.0,
            "training_seeds": len(values)})
    write_rows(OUTPUT / "probe_summary.csv", summary)
    print(f"Saved {len(detailed)} matched-state probes to {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()

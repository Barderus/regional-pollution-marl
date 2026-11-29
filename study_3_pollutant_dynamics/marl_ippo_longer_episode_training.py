"""Train IPPO with a longer episode horizon after long-run checkpoint failure.

The environment, reward scales, observations, action set, gamma, and PPO
hyperparameters stay frozen. The comparison control is the saved 40-year IPPO
checkpoint from the original P95 global-reward experiment.
"""
from __future__ import annotations

import json
import statistics
from datetime import datetime
from pathlib import Path

from study_3_pollutant_dynamics import marl_reward_scale_learning_experiment as experiment


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "results" / "marl_reward_scale_learning_20261128_121601"
TRAIN_SEEDS = (11, 23, 37)
EVAL_SEEDS = (100011, 100023, 100037)
HORIZONS = (40, 100, 200)
TRAINING_HORIZON = 100
OUTPUT = ROOT / "results" / f"marl_ippo_longer_episodes_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def main() -> None:
    import torch

    torch.set_num_threads(1)
    OUTPUT.mkdir(parents=True, exist_ok=False)
    source_settings = json.loads((SOURCE / "settings.json").read_text(encoding="utf-8"))
    scales = source_settings["normalization_scales"]
    experiment.FORMULATIONS = ("normalized_p95",)
    experiment.ENV_SETTINGS["episode_years"] = TRAINING_HORIZON
    experiment.HORIZON = TRAINING_HORIZON

    settings = {
        "objective": "Test whether IPPO trained with 100-year maximum episodes learns behavior that transfers beyond the original 40-year horizon.",
        "environment": "Frozen Study 3 v2 adverse external CO2, local reference",
        "training_horizon_years": TRAINING_HORIZON,
        "evaluation_horizons_years": list(HORIZONS),
        "training_seeds": list(TRAIN_SEEDS),
        "held_out_evaluation_seeds": list(EVAL_SEEDS),
        "reward_mode": "global",
        "reward_formulation": "normalized_p95",
        "normalization_scales_frozen_from": str(SOURCE / "settings.json"),
        "normalization_scales": scales,
        "episodes_per_seed": 1000,
        "gamma": experiment.GAMMA,
        "ppo_hyperparameters": experiment.PPO_SETTINGS,
        "environment_modified": False,
        "reward_modified": False,
        "observations_modified": False,
        "action_space_modified": False,
        "training_comparison_note": "Existing 40-year P95 IPPO global checkpoints are reused as the control. Each condition uses 1000 training episodes; realized environment interaction counts are reported because collapse can end an episode early.",
    }
    (OUTPUT / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    histories, evaluations, trajectories, timings = [], [], [], []

    for seed in TRAIN_SEEDS:
        print(f"Training 100-year IPPO, seed {seed}", flush=True)
        agents, history, elapsed = experiment.train_ippo(seed, "normalized_p95", scales)
        histories.extend(history)
        timings.append({
            "training_seed": seed,
            "episodes": len(history),
            "environment_year_interactions": sum(row["episode_years"] for row in history),
            "mean_episode_years": statistics.mean(row["episode_years"] for row in history),
            "training_seconds": elapsed,
        })
        model_dir = OUTPUT / "models" / f"seed_{seed}"
        model_dir.mkdir(parents=True)
        for region, agent in enumerate(agents):
            agent.save(model_dir / f"region_{region}.pt")

        for horizon in HORIZONS:
            experiment.HORIZON = horizon
            experiment.ENV_SETTINGS["episode_years"] = horizon
            for evaluation_seed in EVAL_SEEDS:
                summary, trace = experiment.evaluate(
                    "ippo", agents, evaluation_seed, "normalized_p95", scales, seed
                )
                summary["training_horizon_years"] = TRAINING_HORIZON
                summary["evaluation_horizon"] = horizon
                evaluations.append(summary)
                for row in trace:
                    row["training_horizon_years"] = TRAINING_HORIZON
                    row["evaluation_horizon"] = horizon
                trajectories.extend(trace)
                print(f"Evaluated seed {seed} on {horizon} years, held-out {evaluation_seed}", flush=True)
        experiment.HORIZON = TRAINING_HORIZON
        experiment.ENV_SETTINGS["episode_years"] = TRAINING_HORIZON

    experiment.write_csv(OUTPUT / "training_history.csv", histories)
    experiment.write_csv(OUTPUT / "training_summary.csv", timings)
    experiment.write_csv(OUTPUT / "evaluation_summary.csv", evaluations)
    experiment.write_csv(OUTPUT / "evaluation_trajectories.csv", trajectories)
    print(f"Saved 100-year episode training results to {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()

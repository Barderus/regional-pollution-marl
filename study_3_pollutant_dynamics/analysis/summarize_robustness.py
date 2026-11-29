"""Summarize checkpoint-only policy robustness results for notebooks and reports."""
from __future__ import annotations

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "marl_policy_robustness_20261129_051148"


def main():
    learned = pd.read_csv(RESULTS / "learned_evaluation_summary.csv")
    baseline = pd.read_csv(RESULTS / "deterministic_baseline_summary.csv")
    metrics = ["global_collapsed", "regional_collapse_count", "years_observed", "final_mean_EDI",
               "final_EDI_gini", "final_global_risk", "peak_global_risk", "peak_CO2_ppm",
               "sustainable_state_coverage", "mitigation_action_fraction",
               "development_action_fraction", "assistance_action_fraction",
               "preparedness_action_fraction"]
    learned["global_survived"] = ~learned["global_collapsed"].astype(bool)
    group_cols = ["scenario_family", "scenario", "algorithm", "reward_mode"]
    aggregate = learned.groupby(group_cols)[metrics].agg(["mean", "std", "count"])
    aggregate.to_csv(RESULTS / "learned_scenario_summary.csv")
    baseline.groupby(["scenario_family", "scenario", "policy_kind"])[metrics].agg(
        ["mean", "std", "count"]).to_csv(RESULTS / "baseline_scenario_summary.csv")
    print("Learned episodes:", len(learned), "Deterministic episodes:", len(baseline))
    print("\\nBy scenario family (episode-weighted; variability includes seeds/policies):")
    print(learned.groupby("scenario_family").agg(
        episodes=("global_collapsed", "size"), collapse_rate=("global_collapsed", "mean"),
        mean_EDI=("final_mean_EDI", "mean"), EDI_gini=("final_EDI_gini", "mean"),
        final_risk=("final_global_risk", "mean"), peak_CO2=("peak_CO2_ppm", "mean"),
        mitigation=("mitigation_action_fraction", "mean"), development=("development_action_fraction", "mean"),
        sustainable_coverage=("sustainable_state_coverage", "mean")).round(4).to_string())
    print("\\nExternal pathways by algorithm/reward:")
    print(learned[learned.scenario_family == "external_CO2"].groupby(
        ["scenario", "algorithm", "reward_mode"]).agg(
            episodes=("global_collapsed", "size"), collapse_rate=("global_collapsed", "mean"),
            mean_EDI=("final_mean_EDI", "mean"), final_risk=("final_global_risk", "mean"),
            peak_CO2=("peak_CO2_ppm", "mean"), mitigation=("mitigation_action_fraction", "mean")).round(4).to_string())
    print("\\nInitial-state shifts:")
    print(learned[learned.scenario_family == "initial_state"].groupby("scenario").agg(
        episodes=("global_collapsed", "size"), collapse_rate=("global_collapsed", "mean"),
        mean_EDI=("final_mean_EDI", "mean"), final_risk=("final_global_risk", "mean"),
        peak_CO2=("peak_CO2_ppm", "mean")).round(4).to_string())
    cats = learned[learned.scenario_family == "forced_catastrophe"].groupby("scenario").agg(
        episodes=("global_collapsed", "size"), collapse_rate=("global_collapsed", "mean"),
        mean_EDI=("final_mean_EDI", "mean"), final_risk=("final_global_risk", "mean"),
        triggered=("catastrophe_triggered", "mean")).round(4)
    cats.to_csv(RESULTS / "catastrophe_scenario_summary.csv")
    print("\\nForced catastrophe learned-policy outcomes:")
    print(cats.to_string())
    print("\\nDeterministic baseline outcomes by family:")
    print(baseline.groupby(["scenario_family", "policy_kind"]).agg(
        episodes=("global_collapsed", "size"), collapse_rate=("global_collapsed", "mean"),
        mean_EDI=("final_mean_EDI", "mean"), final_risk=("final_global_risk", "mean"),
        mitigation=("mitigation_action_fraction", "mean")).round(4).to_string())
    # Training-seed spread is the key replication unit; each seed has 3 held-out episodes.
    seed_means = learned.groupby(["scenario_family", "scenario", "algorithm", "reward_mode", "training_seed"])[
        ["global_collapsed", "final_mean_EDI", "final_global_risk", "mitigation_action_fraction"]].mean()
    seed_means.to_csv(RESULTS / "learned_training_seed_means.csv")


if __name__ == "__main__":
    main()

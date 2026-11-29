"""Aggregate matched-seed results for the observation-information ablation."""

from __future__ import annotations
from study_3_pollutant_dynamics.analysis.common import read_csv_rows


import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "marl_information_availability_20261129_021213"
PROFILES = ("local_only", "local_plus_global_pollution", "local_plus_neighbor_information")
ALGORITHMS = ("ippo", "mappo")
METRICS = (
    "global_collapsed", "years_observed", "final_mean_EDI", "final_EDI_gini",
    "final_global_risk", "peak_global_risk", "mitigation_action_fraction",
    "development_action_fraction", "development_spending_total", "mitigation_spending_total",
)



def mean_sd(values):
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0



def main():
    evaluations = read_csv_rows(RESULTS / "evaluation_summary.csv")
    train = read_csv_rows(RESULTS / "training_summary.csv")
    seed_rows = []
    for algorithm in ALGORITHMS:
        for profile in PROFILES:
            for seed in (11, 23, 37):
                group = [row for row in evaluations if row["algorithm"] == algorithm
                         and row["information_profile"] == profile
                         and int(row["training_seed"]) == seed]
                if len(group) != 3:
                    continue
                row = {"algorithm": algorithm, "information_profile": profile, "training_seed": seed,
                       "evaluation_seeds": 3,
                       "collapse_rate": sum(r["global_collapsed"].lower() == "true" for r in group) / len(group)}
                for metric in METRICS:
                    if metric == "global_collapsed":
                        continue
                    row[f"mean_{metric}"] = statistics.mean(float(r[metric]) for r in group)
                row["mean_collapse_year_if_collapsed"] = statistics.mean(
                    float(r["global_collapse_year"]) for r in group
                    if r["global_collapsed"].lower() == "true" and r["global_collapse_year"] not in ("", "None")
                ) if any(r["global_collapsed"].lower() == "true" for r in group) else ""
                seed_rows.append(row)
    write_csv_rows(RESULTS / "evaluation_by_training_seed.csv", seed_rows, first_row_fields=True)

    summary_rows = []
    for algorithm in ALGORITHMS:
        for profile in PROFILES:
            group = [r for r in seed_rows if r["algorithm"] == algorithm and r["information_profile"] == profile]
            if len(group) != 3:
                continue
            row = {"algorithm": algorithm, "information_profile": profile,
                   "training_seeds": len(group), "held_out_evaluations_per_training_seed": 3}
            for metric in ("collapse_rate",) + tuple(f"mean_{m}" for m in METRICS if m != "global_collapsed"):
                avg, sd = mean_sd([float(r[metric]) for r in group])
                row[f"{metric}_mean_across_training_seeds"] = avg
                row[f"{metric}_sd_across_training_seeds"] = sd
            timing = [r for r in train if r["algorithm"] == algorithm and r["information_profile"] == profile]
            row["training_interactions_mean"] = statistics.mean(float(r["actual_environment_year_interactions"]) for r in timing)
            row["training_seconds_mean"] = statistics.mean(float(r["training_seconds"]) for r in timing)
            row["training_seconds_sd"] = statistics.stdev(float(r["training_seconds"]) for r in timing)
            summary_rows.append(row)
    write_csv_rows(RESULTS / "profile_summary.csv", summary_rows, first_row_fields=True)

    baseline = read_csv_rows(RESULTS / "deterministic_baselines.csv")
    baseline_summary = []
    for policy in sorted({row["policy"] for row in baseline}):
        group = [row for row in baseline if row["policy"] == policy]
        row = {"policy": policy, "evaluation_seeds": len(group),
               "collapse_rate": sum(r["global_collapsed"].lower() == "true" for r in group) / len(group)}
        for metric in ("years_observed", "final_mean_EDI", "final_global_risk", "peak_global_risk"):
            row[f"{metric}_mean"] = statistics.mean(float(r[metric]) for r in group)
            row[f"{metric}_sd"] = statistics.stdev(float(r[metric]) for r in group) if len(group) > 1 else 0.0
        baseline_summary.append(row)
    write_csv_rows(RESULTS / "baseline_summary.csv", baseline_summary, first_row_fields=True)
    print(f"Wrote {len(seed_rows)} training-seed rows and {len(summary_rows)} profile summaries to {RESULTS}")


if __name__ == "__main__":
    main()

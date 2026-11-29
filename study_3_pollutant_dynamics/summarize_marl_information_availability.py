"""Aggregate matched-seed results for the observation-information ablation."""
from __future__ import annotations

import csv
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "marl_information_availability_20261129_021213"
PROFILES = ("local_only", "local_plus_global_pollution", "local_plus_neighbor_information")
ALGORITHMS = ("ippo", "mappo")
METRICS = (
    "global_collapsed", "years_observed", "final_mean_EDI", "final_EDI_gini",
    "final_global_risk", "peak_global_risk", "mitigation_action_fraction",
    "development_action_fraction", "development_spending_total", "mitigation_spending_total",
)


def read_rows(filename):
    with (RESULTS / filename).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def mean_sd(values):
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def write_rows(filename, rows):
    if not rows:
        return
    with (RESULTS / filename).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    evaluations = read_rows("evaluation_summary.csv")
    train = read_rows("training_summary.csv")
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
    write_rows("evaluation_by_training_seed.csv", seed_rows)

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
    write_rows("profile_summary.csv", summary_rows)

    baseline = read_rows("deterministic_baselines.csv")
    baseline_summary = []
    for policy in sorted({row["policy"] for row in baseline}):
        group = [row for row in baseline if row["policy"] == policy]
        row = {"policy": policy, "evaluation_seeds": len(group),
               "collapse_rate": sum(r["global_collapsed"].lower() == "true" for r in group) / len(group)}
        for metric in ("years_observed", "final_mean_EDI", "final_global_risk", "peak_global_risk"):
            row[f"{metric}_mean"] = statistics.mean(float(r[metric]) for r in group)
            row[f"{metric}_sd"] = statistics.stdev(float(r[metric]) for r in group) if len(group) > 1 else 0.0
        baseline_summary.append(row)
    write_rows("baseline_summary.csv", baseline_summary)
    print(f"Wrote {len(seed_rows)} training-seed rows and {len(summary_rows)} profile summaries to {RESULTS}")


if __name__ == "__main__":
    main()

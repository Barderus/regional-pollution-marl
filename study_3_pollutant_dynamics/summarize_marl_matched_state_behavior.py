"""Summarize action-probability mass and consistency of matched-state probes."""
from __future__ import annotations

import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "marl_matched_state_probes_20261129_033246"


def read_rows(filename):
    with (RESULTS / filename).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_rows(filename, rows):
    with (RESULTS / filename).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    rows = read_rows("matched_state_probe_rows.csv")
    contexts = {}
    family_ref = defaultdict(list)
    family_sums = defaultdict(float)
    consistency_groups = defaultdict(float)
    for row in rows:
        context = (row["algorithm"], row["information_profile"], row["training_seed"],
                   row["evaluation_seed"], row["year"], row["region"], row["feature"],
                   row["probe_level_index"], row["probe_value"])
        consistency_groups[context] += float(row["probability_change"])
        context_id = context[:6]
        key = context_id + (row["action_family"],)
        if key not in contexts:
            contexts[key] = float(row["reference_probability"])
            family_ref[(row["algorithm"], row["information_profile"], row["training_seed"],
                        row["action_family"])].append(float(row["reference_probability"]))
    max_probability_mass_error = max(abs(value) for value in consistency_groups.values())

    seed_rows = []
    for key, values in family_ref.items():
        algorithm, profile, seed, family = key
        seed_rows.append({"algorithm": algorithm, "information_profile": profile,
            "training_seed": seed, "action_family": family,
            "mean_reference_probability_mass": statistics.mean(values),
            "matched_contexts": len(values)})
    write_rows("reference_action_probability_by_seed.csv", seed_rows)

    grouped = defaultdict(list)
    for row in seed_rows:
        grouped[(row["algorithm"], row["information_profile"], row["action_family"])].append(
            float(row["mean_reference_probability_mass"]))
    summary = []
    for key, values in grouped.items():
        algorithm, profile, family = key
        summary.append({"algorithm": algorithm, "information_profile": profile,
            "action_family": family, "mean_reference_probability_mass": statistics.mean(values),
            "sd_across_training_seeds": statistics.stdev(values) if len(values) > 1 else 0.0,
            "training_seeds": len(values)})
    write_rows("reference_action_probability_summary.csv", summary)

    audit = {"probe_rows": len(rows), "matched_feature_level_contexts": len(consistency_groups),
        "max_absolute_sum_of_family_probability_changes": max_probability_mass_error,
        "interpretation": "The five action-family probability changes should sum to zero for each matched probe because they partition the masked action distribution.",
        "passed_numerical_probability_mass_check": max_probability_mass_error < 1e-5}
    (RESULTS / "probe_consistency.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()

"""Check exported episode structure and compare saved-policy frames to prior results."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_ROBUSTNESS = ROOT.parent / "results" / "marl_policy_robustness_20261129_051148"
MATCHED_FIELDS = ("EDI", "currency", "regional_risk", "global_risk", "PM2.5_ug_m3", "CO2_ppm", "nitrate_mg_N_L")


def load_reference_rows(path):
    references = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if (row["scenario_family"] == "external_CO2" and row["scenario"] == "adverse"
                    and row["evaluation_seed"] == "100011" and row["training_seed"] == "11"):
                key = (row["algorithm"], row["reward_mode"], int(row["year"]), row["region"])
                references[key] = row
    return references


def compare_with_reference(episode, references):
    metadata = episode["metadata"]
    if metadata["evaluation_seed"] != 100011:
        return 0
    checked = 0
    for frame in episode["frames"][1:]:
        for region in frame["regions"]:
            key = (metadata["algorithm"], metadata["reward_mode"], frame["year"], region["id"])
            reference = references.get(key)
            if reference is None:
                raise AssertionError(f"No saved evaluation row for {key}")
            values = {
                "EDI": region["EDI"], "currency": region["currency"],
                "regional_risk": region["regional_risk"],
                "global_risk": frame["global_risk"],
                "PM2.5_ug_m3": region["pollutants"]["PM2.5"]["value"],
                "CO2_ppm": region["pollutants"]["CO2"]["value"],
                "nitrate_mg_N_L": region["pollutants"]["Nitrate-N"]["value"],
            }
            for field in MATCHED_FIELDS:
                if not math.isclose(float(reference[field]), float(values[field]),
                                    rel_tol=1e-11, abs_tol=1e-10):
                    raise AssertionError(f"Mismatch {key} {field}: {reference[field]} != {values[field]}")
            if not math.isclose(float(reference["lead_total_kg"]),
                                region["pollutants"]["Lead"]["total_mass_kg"],
                                rel_tol=1e-11, abs_tol=1e-10):
                raise AssertionError(f"Lead mass mismatch for {key}")
            if reference["action"] != region["action"]["executed"]:
                raise AssertionError(f"Action mismatch for {key}")
            if (reference["regional_collapsed"].lower() == "true") != region["collapsed"]:
                raise AssertionError(f"Regional collapse mismatch for {key}")
            if (reference["global_collapsed"].lower() == "true") != frame["global_collapsed"]:
                raise AssertionError(f"Global collapse mismatch for {key}")
            checked += 1
    return checked


def validate_episode(episode, filename):
    metadata = episode["metadata"]
    frames = episode["frames"]
    if not frames or frames[0]["year"] != 0:
        raise AssertionError(f"{filename}: missing year-zero initial frame")
    if frames[-1]["year"] != metadata["actual_years"]:
        raise AssertionError(f"{filename}: final frame does not match actual episode length")
    if [frame["year"] for frame in frames] != list(range(metadata["actual_years"] + 1)):
        raise AssertionError(f"{filename}: frames are not contiguous annual states")
    for frame in frames:
        if {region["id"] for region in frame["regions"]} != set(metadata["regions"]):
            raise AssertionError(f"{filename}: frame {frame['year']} does not contain four regions")
        for region in frame["regions"]:
            if region["action"] is None:
                if frame["year"] != 0:
                    raise AssertionError(f"{filename}: missing action after year zero")
            elif region["action"]["reward"] is None and metadata["policy_kind"] != "deterministic baseline":
                raise AssertionError(f"{filename}: learned-policy reward missing at year {frame['year']}")
            for pollutant in region["pollutants"].values():
                if not 0.0 <= pollutant["score"] <= 1.0:
                    raise AssertionError(f"{filename}: severity score outside [0, 1]")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robustness-results", type=Path, default=DEFAULT_ROBUSTNESS,
                        help="Prior saved robustness run used for exact checkpoint frame comparison.")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    references = load_reference_rows(args.robustness_results / "learned_trajectories.csv")
    total_frames = compared_frames = 0
    for item in manifest["episodes"]:
        path = ROOT / "data" / item["file"]
        episode = json.loads(path.read_text(encoding="utf-8"))
        validate_episode(episode, item["file"])
        total_frames += len(episode["frames"])
        if episode["metadata"]["policy_kind"] == "learned checkpoint":
            compared_frames += compare_with_reference(episode, references)
    print(f"Validated {len(manifest['episodes'])} episodes and {total_frames} frames.")
    print(f"Matched {compared_frames} learned-policy region-years to the prior saved trajectories.")


if __name__ == "__main__":
    main()

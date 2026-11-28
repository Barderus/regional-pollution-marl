"""Reproducible deterministic validation of the revised Study 3 v2 mechanisms."""

from __future__ import annotations

import csv
import os

from study_3_pollutant_dynamics.co2_pathways import EXTERNAL_PATHWAY_KEYFRAMES, external_emissions_path
from study_3_pollutant_dynamics.config import EnvironmentConfig
from study_3_pollutant_dynamics.environment import PollutantDynamicsEnvironment
from study_3_pollutant_dynamics.integrated_environment_v2 import ACTION_NAMES_V2, Study3IntegratedEnvironmentV2
from study_3_pollutant_dynamics.pollutant_models import co2_concentration
from study_3_pollutant_dynamics.scenario_parameters import CO2_REFERENCE_EMISSIONS_GTCO2_YEAR, get_parameters


REGIONAL_REFERENCE = sum(CO2_REFERENCE_EMISSIONS_GTCO2_YEAR.values())
HORIZONS = (40, 100, 200)


def co2_series(condition, regional_multiplier, years=200):
    """Use a common initial concentration and the unchanged IRF for all future sources."""
    p = get_parameters(episode_steps=years, co2_external_condition=condition)
    config = EnvironmentConfig(p)
    config.co2["annual_emissions_gtco2_year"] = [x * regional_multiplier for x in p["co2"]["reference_emissions_gtco2_year"]]
    environment = PollutantDynamicsEnvironment(config)
    environment.reset(0)
    rows = []
    for _ in range(years):
        _, _, _, info = environment.step()
        rows.append({"year": info["step"], "ppm": info["stocks"]["CO2"],
                     **info["co2_sources_gtco2_year"]})
    return rows


def run_integrated(condition, policy, years):
    p = get_parameters(episode_steps=years, co2_external_condition=condition)
    env = Study3IntegratedEnvironmentV2(EnvironmentConfig(p))
    obs = env.reset(seed=0)
    series = []
    for year in range(1, years + 1):
        masks = env.get_action_masks()
        if policy == "maintain":
            actions = ["maintain"] * 4
        elif policy == "balanced":
            actions = ["mitigate_balanced" if masks[i][ACTION_NAMES_V2.index("mitigate_balanced")] else "maintain"
                       for i in range(4)]
        elif policy == "threshold":
            # Invest when any active region has critical risk; otherwise develop.
            actions = [("mitigate_balanced" if masks[i][ACTION_NAMES_V2.index("mitigate_balanced")] else "maintain")
                       if o["global_risk"] >= 0.55 else "develop_Services" for i, o in enumerate(obs)]
        else:
            raise ValueError(policy)
        obs, terminated, truncated, info = env.step(actions)
        series.append({"year": year, "ppm": obs[0]["CO2_ppm"], "global_risk": info["global_risk"],
                       "regional_risk": info["regional_risk"], "edi": tuple(o["EDI"] for o in obs),
                       "regional_collapsed": tuple(not o["active"] for o in obs),
                       "global_collapsed": info["global_collapse"].get("collapsed"),
                       "catastrophe": info["catastrophe"]})
        if terminated or truncated:
            break
    return series


def run_forced_catastrophe():
    p = get_parameters(episode_steps=3, co2_external_condition="adverse")
    env = Study3IntegratedEnvironmentV2(EnvironmentConfig(p))
    env.reset(seed=0, forced_catastrophe={"hazard": "Wildfire", "region": "West",
                                          "step": 1, "severity": "moderate"})
    rows = []
    for _ in range(3):
        _, _, _, info = env.step(["maintain"] * 4)
        west = info["regional_economy"][3]
        rows.append({"year": info["step"], "catastrophe": info["catastrophe"] is not None,
                     "income": west["gross_income"], "income_base": env.income_base[3],
                     "EDI": west["EDI"], "event_edi_loss": west["event_edi_loss"],
                     "PM2.5_event_tons": info["catastrophe_emissions"]["PM2.5_tons"][3],
                     "CO2_event_Gt": info["catastrophe_emissions"]["CO2_gtco2_year"][3],
                     "denitrification_multiplier": info["catastrophe_emissions"]["denitrification_multiplier"],
                     "nitrate_mass_balance_residual_kg": info["mass_balance_residuals"]["Nitrate-N_kg"][3],
                     "lead_mass_balance_residual_kg": info["mass_balance_residuals"]["Lead_kg"][3]})
    return rows


def main():
    conditions = tuple(EXTERNAL_PATHWAY_KEYFRAMES)
    output_directory = os.path.join("study_3_pollutant_dynamics", "results", "environment_freeze_audit_20261127")
    os.makedirs(output_directory, exist_ok=False)
    co2_rows_all = []
    print("CO2 sensitivity: condition, regional flow multiplier, year, ppm")
    # Zero, maintain, high, and a feasible project envelope (15% prevention + 1% reference-flow cleanup).
    for condition in conditions:
        for label, multiplier in (("zero", 0.0), ("maintain", 1.0), ("high", 1.1), ("max_feasible", 0.84)):
            rows = co2_series(condition, multiplier)
            co2_rows_all.extend({"condition": condition, "regional_case": label, **row} for row in rows)
            print(condition, label, [(h, round(rows[h - 1]["ppm"], 2)) for h in HORIZONS])
    with open(os.path.join(output_directory, "co2_trajectories.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(co2_rows_all[0]))
        writer.writeheader(); writer.writerows(co2_rows_all)
    print("Integrated deterministic policies: condition, policy, horizon, years completed, final CO2, final risk, collapsed")
    integrated_rows = []
    for condition in conditions:
        for policy in ("maintain", "balanced", "threshold"):
            for horizon in HORIZONS:
                rows = run_integrated(condition, policy, horizon)
                final = rows[-1]
                integrated_rows.append({"condition": condition, "policy": policy, "requested_horizon": horizon,
                                        "years_completed": len(rows), "final_CO2_ppm": final["ppm"],
                                        "final_global_risk": final["global_risk"],
                                        "global_collapsed": final["global_collapsed"],
                                        "regional_collapsed": final["regional_collapsed"]})
                print(condition, policy, horizon, len(rows), round(final["ppm"], 2),
                      round(final["global_risk"], 3), final["global_collapsed"],
                      final["regional_collapsed"])
    with open(os.path.join(output_directory, "integrated_policy_audit.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(integrated_rows[0]))
        writer.writeheader(); writer.writerows(integrated_rows)
    aggregation_rows = [
        {"case": "regional_collapse_without_global", "co2_score": 0.0,
         "regional_scores": (0.8, 0.0, 0.0, 0.0),
         "global_risk": 1 - (1 - 0.4 * 0.8)},
        {"case": "combined_regional_pollution", "co2_score": 0.0,
         "regional_scores": (0.6, 0.6, 0.6, 0.6),
         "global_risk": 1 - (1 - 0.4 * 0.6) ** 4},
        {"case": "co2_only_global_collapse", "co2_score": 0.65,
         "regional_scores": (0.0, 0.0, 0.0, 0.0), "global_risk": 0.65},
        {"case": "low_risk_sustainable", "co2_score": 0.2,
         "regional_scores": (0.1, 0.1, 0.1, 0.1),
         "global_risk": 1 - (1 - 0.2) * (1 - 0.4 * 0.1) ** 4},
    ]
    with open(os.path.join(output_directory, "aggregation_checks.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(aggregation_rows[0]))
        writer.writeheader(); writer.writerows(aggregation_rows)
    catastrophe_rows = run_forced_catastrophe()
    with open(os.path.join(output_directory, "forced_catastrophe_audit.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(catastrophe_rows[0]))
        writer.writeheader(); writer.writerows(catastrophe_rows)
    print("Audit artifacts:", output_directory)


if __name__ == "__main__":
    main()

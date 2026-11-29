from study_3_pollutant_dynamics.configuration.config import EnvironmentConfig
from study_3_pollutant_dynamics.environment.integrated_v2 import Study3IntegratedEnvironmentV2
from study_3_pollutant_dynamics.environment.pollutant_models import co2_concentration
from study_3_pollutant_dynamics.configuration.scenario_parameters import get_parameters
from study_3_pollutant_dynamics.environment.severity import assess_pollutant_severity

HORIZON = 40
SECTORS = ("Agriculture", "Manufacturing", "Energy", "Technology", "Services")


def co2_path(scenario, mode, horizon):
    source = get_parameters({name: scenario for name in ("pm25", "co2", "nitrate", "lead")}, horizon)
    reference = sum(source["co2"]["reference_emissions_gtco2_year"])
    baseline = sum(source["co2"]["annual_emissions_gtco2_year"])
    if mode == "no_action":
        actual = baseline
    elif mode == "maximum_feasible_projects":
        # Steady-state upper bound: one prevention project (15%) and two
        # overlapping cleanup projects (1% of reference emissions total).
        actual = max(0.0, 0.85 * baseline - 0.01 * reference)
    elif mode == "zero_regional_emissions":
        actual = 0.0
    else:
        raise ValueError(mode)
    deviation = actual - reference
    response = []
    for year in range(1, horizon + 1):
        cohorts = [(age, deviation) for age in range(year)]
        response.append(co2_concentration(source["co2"]["initial_concentration_ppm"],
                                          source["co2"]["background_growth_ppm_year"],
                                          year, cohorts, source["co2"]["ppm_per_gtco2"]))
    critical_year = next((year for year, ppm in enumerate(response, start=1)
                          if assess_pollutant_severity("CO2", ppm)["score"] >= 0.65), None)
    asymptotic_slope = (source["co2"]["background_growth_ppm_year"]
                        + deviation * 0.2173 * source["co2"]["ppm_per_gtco2"])
    return {"reference_emissions": reference, "baseline_emissions": baseline,
            "actual_emissions": actual, "annual_emission_deviation": deviation,
            "background_growth_ppm_year": source["co2"]["background_growth_ppm_year"],
            "asymptotic_slope_ppm_year": asymptotic_slope,
            "co2_only_critical_year": critical_year,
            "co2_only_collapse_year": critical_year + 5 if critical_year is not None else None,
            "trajectory": {year: response[year - 1] for year in (40, 100, 200) if year <= horizon}}


def run(scenario, policy, forced_event=None, horizon=HORIZON, zero_regional_emissions=False):
    source = get_parameters({name: scenario for name in ("pm25", "co2", "nitrate", "lead")}, horizon)
    if zero_regional_emissions:
        source["pm25"]["annual_emission_change_tons"] = [0.0] * 4
        source["co2"]["annual_emissions_gtco2_year"] = [0.0] * 4
        source["nitrate"]["annual_input_kg_n"] = [0.0] * 4
        source["lead"]["annual_input_kg_pb"] = [0.0] * 4
    env = Study3IntegratedEnvironmentV2(EnvironmentConfig(source), parameters={"catastrophe_probability_per_episode": 0.0})
    observations = env.reset(seed=17, forced_catastrophe=forced_event)
    max_global_risk = env.global_risk
    max_regional_risk = max(env.regional_risks)
    min_edi = min(env.edi)
    collapsed = 0
    first_regional_collapse_year = None
    first_global_critical_year = None
    trajectory = {}
    event_summary = None
    for _ in range(horizon):
        year = env.step_count + 1
        masks = env.get_action_masks()
        actions = []
        for r in range(4):
            available = {name for i, name in enumerate(env.action_names) if masks[r][i]}
            if policy == "maintain":
                action = "maintain"
            elif policy.startswith("sector_"):
                target = "develop_" + policy[7:]
                action = target if target in available else "maintain"
            elif policy == "balanced_mitigation":
                action = "mitigate_balanced" if year >= env.next_project_purchase_year[r] and "mitigate_balanced" in available else "maintain"
            elif policy in ("prevention_mitigation", "cleanup_mitigation", "containment_mitigation"):
                package = {"prevention_mitigation": "mitigate_prevention",
                           "cleanup_mitigation": "mitigate_cleanup",
                           "containment_mitigation": "mitigate_containment"}[policy]
                action = package if year >= env.next_project_purchase_year[r] and package in available else "maintain"
            elif policy == "preparedness":
                action = "prepare_large" if "prepare_large" in available else "maintain"
            elif policy == "assist_once":
                action = "assist_Midwest_large" if year == 1 and r == 0 and "assist_Midwest_large" in available else "maintain"
            elif policy == "risk_threshold":
                if env.regional_risks[r] >= 0.45:
                    action = "mitigate_balanced" if "mitigate_balanced" in available else ("prepare_large" if "prepare_large" in available else "maintain")
                else:
                    action = "develop_Services" if "develop_Services" in available else "maintain"
            else:
                raise ValueError(policy)
            actions.append(action)
        observations, terminated, truncated, info = env.step(actions)
        max_global_risk = max(max_global_risk, env.global_risk)
        max_regional_risk = max(max_regional_risk, max(env.regional_risks))
        min_edi = min(min_edi, min(env.edi))
        collapsed = sum(not value for value in env.active)
        if env.global_collapse.critical_entries and first_global_critical_year is None:
            first_global_critical_year = env.step_count
        if collapsed and first_regional_collapse_year is None:
            first_regional_collapse_year = env.step_count
        if env.step_count in (40, 100, 200) or env.global_collapse.collapsed:
            obs = observations[0]
            south_economy = info["regional_economy"][env.regions.index("South")]
            trajectory[env.step_count] = {"global_risk": env.global_risk,
                                          "regional_risk_max": max(env.regional_risks),
                                          "regional_risks": tuple(env.regional_risks),
                                          "PM2.5_mean": sum(x["PM2.5_ug_m3"] for x in observations) / 4,
                                          "CO2_ppm": obs["CO2_ppm"],
                                          "CO2_score": env.severity[0]["CO2"]["score"],
                                          "nitrate_mean_mg_L": sum(x["Nitrate-N_mg_L"] for x in observations) / 4,
                                          "lead_mean_mg_kg": sum(x["Lead_total_mg_kg"] for x in observations) / 4,
                                          "South_gross_income": south_economy["gross_income"],
                                          "South_net_income": south_economy["net_income"],
                                          "regional_collapses": collapsed}
        if env.step_count == 5:
            south_economy = info["regional_economy"][env.regions.index("South")]
            south_index = env.regions.index("South")
            trajectory[5] = {"South_gross_income": south_economy["gross_income"],
                             "South_net_income": south_economy["net_income"],
                             "South_EDI": south_economy["EDI"],
                             "South_currency": south_economy["currency"],
                             "event_edi_loss": south_economy["event_edi_loss"],
                             "South_pollutants": {key: observations[south_index][key] for key in
                                                  ("PM2.5_ug_m3", "CO2_ppm", "Nitrate-N_mg_L", "Lead_total_mg_kg")},
                             "South_emission_inputs": {key: value[south_index] for key, value in
                                                       info["emission_inputs"].items()}}
        event = info.get("catastrophe")
        if event and event.get("triggered"):
            region_index = env.regions.index(event["primary_region"])
            economy = info["regional_economy"][region_index]
            event_summary = {"year": env.step_count, "hazard": event["hazard"],
                             "region": event["primary_region"],
                             "severity": event["severity"],
                             "pollutants": {"PM2.5_ug_m3": observations[region_index]["PM2.5_ug_m3"],
                                            "CO2_ppm": observations[region_index]["CO2_ppm"],
                                            "Nitrate-N_mg_L": observations[region_index]["Nitrate-N_mg_L"],
                                            "Lead_total_mg_kg": observations[region_index]["Lead_total_mg_kg"]},
                             "regional_risk": env.regional_risks[region_index],
                             "EDI": economy["EDI"], "currency": economy["currency"],
                             "event_edi_loss": economy["event_edi_loss"],
                             "gross_income": economy["gross_income"], "net_income": economy["net_income"],
                             "emission_inputs": {key: value[region_index] for key, value in
                                                 info["emission_inputs"].items()}}
        if terminated or truncated:
            break
    return {"scenario": scenario, "policy": policy, "years": env.step_count,
            "max_global_risk": max_global_risk, "final_global_risk": env.global_risk,
            "max_regional_risk": max_regional_risk, "collapsed_regions": collapsed,
            "global_collapse": env.global_collapse.collapsed,
            "global_collapse_year": env.step_count if env.global_collapse.collapsed else None,
            "first_regional_collapse_year": first_regional_collapse_year,
            "first_global_critical_year": first_global_critical_year,
            "minimum_EDI": min_edi, "final_EDI": tuple(round(x, 2) for x in env.edi),
            "final_currency": tuple(round(x, 2) for x in env.currency),
            "final_pollutant_means": trajectory.get(env.step_count, {}), "trajectory": trajectory,
            "event_summary": event_summary}


if __name__ == "__main__":
    policies = ("maintain", *("sector_" + name for name in SECTORS), "balanced_mitigation", "preparedness", "risk_threshold", "assist_once")
    for scenario in ("low", "reference", "high"):
        for policy in policies:
            result = run(scenario, policy)
            if policy in ("maintain", "sector_Agriculture", "sector_Technology", "sector_Services", "balanced_mitigation", "preparedness", "risk_threshold", "assist_once"):
                print(scenario, policy, {key: result[key] for key in ("years", "max_global_risk", "final_global_risk", "max_regional_risk", "collapsed_regions", "global_collapse", "minimum_EDI", "final_EDI", "final_currency")})
    for policy in ("maintain", "preparedness", "balanced_mitigation"):
        event = {"step": 5, "hazard": "Flood", "region": "South", "severity": "high"}
        result = run("reference", policy, event)
        print("forced_flood", policy, {key: result[key] for key in ("years", "max_global_risk", "final_global_risk", "collapsed_regions", "global_collapse", "final_EDI", "final_currency")})

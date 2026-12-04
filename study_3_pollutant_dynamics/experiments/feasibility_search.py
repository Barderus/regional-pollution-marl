"""Environment-only deterministic feasibility search for Study 3 v2.

This evaluates parameterized rule controllers; it does not train or update RL
agents. It leaves environment equations and candidate parameters unchanged.
Outputs are written to a new dated directory under Study 3 results.
"""
import csv
import json
import os
from datetime import datetime

from study_3_pollutant_dynamics.environment.integrated_v2 import ACTION_NAMES_V2
from study_3_pollutant_dynamics.run_training import _make_environment_v2


OUTPUT = f"study_3_pollutant_dynamics/results/feasibility_search_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
HORIZON = 200
EVALUATION_SEEDS = (100011, 100023, 100037)
LOCAL_RISK_TRIGGERS = (0.45, 0.65)
CO2_TRIGGERS_PPM = (420.0, 560.0, 840.0)
EDI_TARGET_MULTIPLIERS = (1.0, 1.25)
DECENTRALIZED_PROFILES = ("local_only", "local_plus_global_pollution")
SETTLING_YEARS = (0, 10, 20, 40)
EDI_FLOORS = (0.50, 0.75, 1.00)
TREND_START_YEAR = 181
TREND_END_YEAR = 200
TREND_TOLERANCE = 1e-6
POLLUTANT_LIMITS = {
    "Normal": {
        "PM2.5": 5.0,
        "CO2": 350.0,
        "Nitrate-N": 1.0,
        "Lead": 18.1,
    },
    "Moderate": {
        "PM2.5": 9.0,
        "CO2": 420.0,
        "Nitrate-N": 3.0,
        "Lead": 44.5,
    },
    "High": {
        "PM2.5": 15.0,
        "CO2": 560.0,
        "Nitrate-N": 10.0,
        "Lead": 200.0,
    },
    "Critical": {
        "PM2.5": 35.0,
        "CO2": 840.0,
        "Nitrate-N": 30.0,
        "Lead": 600.0,
    },
}


def scenario_specs():
    rows = []
    for condition in ("favorable", "reference", "adverse", "extreme"):
        rows.append({
            "scenario": f"external_{condition}",
            "external": condition,
            "local_multiplier": 1.0,
            "initial_co2": None,
            "currency_multiplier": 1.0,
        })
    for name, local_multiplier, initial_co2, currency_multiplier in (
        ("lower_pollution", 0.75, 400.0, 1.0),
        ("higher_pollution", 1.25, 500.0, 1.0),
        ("lower_currency", 1.0, None, 0.5),
        ("higher_currency", 1.0, None, 1.5),
    ):
        rows.append({
            "scenario": name,
            "external": "adverse",
            "local_multiplier": local_multiplier,
            "initial_co2": initial_co2,
            "currency_multiplier": currency_multiplier,
        })
    return rows


def make_environment(scenario):
    settings = {
        "episode_years": HORIZON,
        "income_retention_fraction": 0.60,
        "local_pollution_scenario": "reference",
        "co2_external_condition": scenario["external"],
    }
    config, environment = _make_environment_v2("reference", settings)
    local_multiplier = scenario["local_multiplier"]
    if local_multiplier != 1.0:
        scaled_pm25_exposure = []
        for value in config.pm25["baseline_exposure_ug_m3"]:
            scaled_pm25_exposure.append(value * local_multiplier)
        config.pm25["baseline_exposure_ug_m3"] = scaled_pm25_exposure

        scaled_nitrate_stock = []
        for value in config.nitrate["initial_stock_kg_n"]:
            scaled_nitrate_stock.append(value * local_multiplier)
        config.nitrate["initial_stock_kg_n"] = scaled_nitrate_stock

        scaled_lead_stock = []
        for value in config.lead["initial_stock_kg_pb"]:
            scaled_lead_stock.append(value * local_multiplier)
        config.lead["initial_stock_kg_pb"] = scaled_lead_stock
    if scenario["initial_co2"] is not None:
        config.co2["initial_concentration_ppm"] = float(scenario["initial_co2"])
    environment.starting_currency_multiplier = float(scenario["currency_multiplier"])
    return environment


def controller_specs():
    specs = []
    for local_trigger in LOCAL_RISK_TRIGGERS:
        for co2_trigger in CO2_TRIGGERS_PPM:
            for edi_multiplier in EDI_TARGET_MULTIPLIERS:
                specs.append({
                    "kind": "centralized_full_state",
                    "profile": "full_state",
                    "local_risk_trigger": local_trigger,
                    "co2_trigger_ppm": co2_trigger,
                    "edi_target_multiplier": edi_multiplier,
                })
                specs.append({
                    "kind": "independent_decentralized",
                    "profile": "local_plus_global_pollution",
                    "local_risk_trigger": local_trigger,
                    "co2_trigger_ppm": co2_trigger,
                    "edi_target_multiplier": edi_multiplier,
                })
        for edi_multiplier in EDI_TARGET_MULTIPLIERS:
            specs.append({
                "kind": "independent_decentralized",
                "profile": "local_only",
                "local_risk_trigger": local_trigger,
                "co2_trigger_ppm": None,
                "edi_target_multiplier": edi_multiplier,
            })
    return specs


def affordable_action(environment, mask, preferred):
    if preferred == "maintain":
        return "maintain"
    if preferred.startswith("develop_"):
        if mask[ACTION_NAMES_V2.index(preferred)]:
            return preferred
        return "maintain"
    candidates = [preferred, "mitigate_balanced", "mitigate_prevention", "mitigate_cleanup", "maintain"]
    for name in candidates:
        if name in ACTION_NAMES_V2 and mask[ACTION_NAMES_V2.index(name)]:
            return name
    return "maintain"


def choose_actions(environment, observations, masks, spec):
    active = []
    for observation in observations:
        active.append(bool(observation["active"]))
    full = spec["kind"] == "centralized_full_state"
    shared_co2_visible = full or spec["profile"] == "local_plus_global_pollution"
    global_pressure = (shared_co2_visible and spec["co2_trigger_ppm"] is not None
                       and observations[0]["CO2_ppm"] >= spec["co2_trigger_ppm"])
    global_pressure = global_pressure or (shared_co2_visible
                                          and observations[0]["global_risk"] >= spec["local_risk_trigger"])

    # Use the initial EDI snapshot so targets do not depend on hidden future state.
    if getattr(environment, "feasibility_initial_edi", None) is None:
        raise RuntimeError("Initial EDI snapshot was not set")
    targets = []
    for value in environment.feasibility_initial_edi:
        targets.append(min(100.0, value * spec["edi_target_multiplier"]))

    local_triggered = []
    for observation in observations:
        local_triggered.append(observation["regional_risk"] >= spec["local_risk_trigger"])
    if full:
        # Prioritize highest-risk active regions when allocating global mitigation slots.
        priority = []
        for region in range(4):
            if active[region]:
                priority.append(region)
        priority = sorted(priority, key=lambda region: observations[region]["regional_risk"], reverse=True)
        mitigation_slots = int(spec.get("global_mitigation_slots", 2))
        if not 1 <= mitigation_slots <= 4:
            raise ValueError("global_mitigation_slots must be between one and four")
        selected_for_global_response = set()
        if global_pressure:
            selected_for_global_response = set(priority[:mitigation_slots])
    else:
        selected_for_global_response = set()
        if global_pressure:
            selected_for_global_response = set(range(4))

    actions = []
    decisions = []
    for region, observation in enumerate(observations):
        if not active[region]:
            actions.append("maintain")
            decisions.append({
                "mitigation_needed": False,
                "mitigation_available": False,
                "preferred_action_available": False,
                "mitigation_block_reason": "inactive",
                "preferred_action": "maintain",
            })
            continue
        mitigation_needed = local_triggered[region] or region in selected_for_global_response
        development_sector = spec.get("development_sector", "Services")
        mitigation_action = spec.get("mitigation_action", "mitigate_balanced")
        preferred = "maintain"
        if mitigation_needed:
            preferred = mitigation_action
        elif observation["EDI"] < targets[region]:
            preferred = "develop_" + development_sector
        mitigation_indices = []
        for index, name in enumerate(ACTION_NAMES_V2):
            if name.startswith("mitigate_"):
                mitigation_indices.append(index)
        mitigation_available = False
        for index in mitigation_indices:
            if masks[region][index]:
                mitigation_available = True
                break
        preferred_available = masks[region][ACTION_NAMES_V2.index(preferred)]
        project_due = environment.step_count + 1 >= environment.next_project_purchase_year[region]
        block_reason = None
        if mitigation_needed and not preferred_available:
            if not project_due:
                block_reason = "project_cooldown"
            else:
                block_reason = "insufficient_currency"
        actions.append(affordable_action(environment, masks[region], preferred))
        decisions.append({"mitigation_needed": mitigation_needed,
                          "mitigation_available": mitigation_available,
                          "preferred_action_available": preferred_available,
                          "mitigation_block_reason": block_reason,
                          "preferred_action": preferred})
    return actions, decisions


def slope(points):
    if len(points) < 2:
        return None
    xs = []
    ys = []
    for point in points:
        xs.append(float(point[0]))
        ys.append(float(point[1]))
    xbar = sum(xs) / len(xs)
    ybar = sum(ys) / len(ys)
    denominator = 0.0
    numerator = 0.0
    for x, y in zip(xs, ys):
        denominator += (x - xbar) ** 2
        numerator += (x - xbar) * (y - ybar)
    return numerator / denominator


def annual_record(observations, info):
    regions = []
    for observation in observations:
        regions.append({
            "EDI": observation["EDI"],
            "currency": observation["currency"],
            "PM2.5": observation["PM2.5_ug_m3"],
            "CO2": observation["CO2_ppm"],
            "Nitrate-N": observation["Nitrate-N_mg_L"],
            "Lead": observation["Lead_total_mg_kg"],
            "regional_risk": observation["regional_risk"],
            "global_risk": observation["global_risk"],
            "active": bool(observation["active"]),
        })
    regional_collapse = []
    for row in info["regional_collapse"]:
        regional_collapse.append(row["collapsed"])
    actions = []
    investment_costs = []
    investment_types = []
    for row in info["regional_economy"]:
        actions.append(row["action"])
        investment_costs.append(row["investment_cost"])
        investment_types.append(row["investment_type"])
    result = {
        "year": observations[0]["year"],
        "regions": regions,
        "regional_collapse": regional_collapse,
        "global_collapse": bool(info["global_collapse"]["collapsed"]),
        "catastrophe": info["catastrophe"] is not None,
        "actions": actions,
        "investment_costs": investment_costs,
        "investment_types": investment_types,
    }
    result["decisions"] = [None] * 4
    return result


def initial_record(observations):
    regions = []
    for observation in observations:
        regions.append({
            "EDI": observation["EDI"],
            "currency": observation["currency"],
            "PM2.5": observation["PM2.5_ug_m3"],
            "CO2": observation["CO2_ppm"],
            "Nitrate-N": observation["Nitrate-N_mg_L"],
            "Lead": observation["Lead_total_mg_kg"],
            "regional_risk": observation["regional_risk"],
            "global_risk": observation["global_risk"],
            "active": bool(observation["active"]),
        })
    return {
        "year": 0,
        "regions": regions,
        "regional_collapse": [False] * 4,
        "global_collapse": False,
        "catastrophe": False,
        "actions": ["initial"] * 4,
        "investment_costs": [0.0] * 4,
        "investment_types": [None] * 4,
        "decisions": [None] * 4,
    }


def evaluate_criteria(trace, initial_edi):
    final_year = trace[-1]["year"]
    reached_horizon = final_year == HORIZON and not trace[-1]["global_collapse"]
    collapsed = False
    regional_collapse = False
    catastrophe_occurred = False
    trend_rows = []
    for row in trace:
        if row["global_collapse"]:
            collapsed = True
        for region_collapsed in row["regional_collapse"]:
            if region_collapsed:
                collapsed = True
                regional_collapse = True
        if row["catastrophe"]:
            catastrophe_occurred = True
        # The final 20 years measure terminal pollution and EDI trends.
        if TREND_START_YEAR <= row["year"] <= TREND_END_YEAR:
            trend_rows.append(row)
    pollutant_slopes = {}
    for pollutant in ("PM2.5", "CO2", "Nitrate-N", "Lead"):
        values = []
        for region in range(4):
            points = []
            for row in trend_rows:
                points.append((row["year"], row["regions"][region][pollutant]))
            values.append(slope(points))
        pollutant_slopes[pollutant] = values
    edi_slopes = []
    min_currency_by_region = []
    min_edi_by_region = []
    final_edi_by_region = []
    final_currency_by_region = []
    investment_spending = []
    for region in range(4):
        edi_points = []
        currency_values = []
        edi_values = []
        total_investment_spending = 0.0
        for row in trend_rows:
            edi_points.append((row["year"], row["regions"][region]["EDI"]))
        for row in trace:
            currency_values.append(row["regions"][region]["currency"])
            edi_values.append(row["regions"][region]["EDI"])
            total_investment_spending += row["investment_costs"][region]
        edi_slopes.append(slope(edi_points))
        min_currency_by_region.append(min(currency_values))
        min_edi_by_region.append(min(edi_values))
        final_edi_by_region.append(trace[-1]["regions"][region]["EDI"])
        final_currency_by_region.append(trace[-1]["regions"][region]["currency"])
        investment_spending.append(total_investment_spending)
    min_currency = min(min_currency_by_region)
    action_counts = {}
    for name in ACTION_NAMES_V2:
        action_counts[name] = 0
    mitigation_needed = [0] * 4
    mitigation_blocked_cooldown = [0] * 4
    mitigation_blocked_currency = [0] * 4
    for row in trace:
        for region, action in enumerate(row["actions"]):
            if action in action_counts:
                action_counts[action] += 1
            decision = row.get("decisions", [None] * 4)[region]
            if decision and decision["mitigation_needed"]:
                mitigation_needed[region] += 1
                if decision["mitigation_block_reason"] == "project_cooldown":
                    mitigation_blocked_cooldown[region] += 1
                elif decision["mitigation_block_reason"] == "insufficient_currency":
                    mitigation_blocked_currency[region] += 1
    rows = []
    for tier, limits in POLLUTANT_LIMITS.items():
        for settling in SETTLING_YEARS:
            pollutant_pass = True
            level_failures = []
            for row in trace:
                if row["year"] < settling:
                    continue
                for region in range(4):
                    values = row["regions"][region]
                    for pollutant in ("PM2.5", "Nitrate-N", "Lead", "CO2"):
                        if values[pollutant] > limits[pollutant]:
                            pollutant_pass = False
                            label = f"region_{region}"
                            if pollutant == "CO2":
                                label = "shared_CO2"
                            level_failures.append((row["year"], f"pollution_limit:{pollutant}:{label}"))
            trend_pass = len(trend_rows) == 20
            for values in pollutant_slopes.values():
                for value in values:
                    if value is None or value > TREND_TOLERANCE:
                        trend_pass = False
            for edi_floor in EDI_FLOORS:
                edi_pass = True
                failures = list(level_failures)
                for row in trace:
                    if row["global_collapse"]:
                        failures.append((row["year"], "global_collapse"))
                    for region, collapsed_region in enumerate(row["regional_collapse"]):
                        if collapsed_region:
                            failures.append((row["year"], f"regional_collapse:region_{region}"))
                    if row["year"] >= settling:
                        for region in range(4):
                            if row["regions"][region]["EDI"] < initial_edi[region] * edi_floor:
                                edi_pass = False
                                failures.append((row["year"], f"edi_floor:region_{region}"))
                edi_trend_pass = len(trend_rows) == 20
                for value in edi_slopes:
                    if value is None or value < -TREND_TOLERANCE:
                        edi_trend_pass = False
                first_failure_year = None
                for year, _ in failures:
                    if first_failure_year is None or year < first_failure_year:
                        first_failure_year = year
                first_failure_causes = []
                if first_failure_year is not None:
                    for year, cause in failures:
                        if year == first_failure_year and cause not in first_failure_causes:
                            first_failure_causes.append(cause)
                    first_failure_causes.sort()
                if first_failure_year is None:
                    # Attribute trend-only failures to the end of the observed horizon.
                    trend_failures = []
                    if not trend_pass:
                        for pollutant, values in pollutant_slopes.items():
                            for region, value in enumerate(values):
                                if value is None or value > TREND_TOLERANCE:
                                    label = f"region_{region}"
                                    if pollutant == "CO2":
                                        label = "shared_CO2"
                                    trend_failures.append(f"positive_pollutant_trend:{pollutant}:{label}")
                    if not edi_trend_pass:
                        for region, value in enumerate(edi_slopes):
                            if value is None or value < -TREND_TOLERANCE:
                                trend_failures.append(f"negative_EDI_trend:region_{region}")
                    if trend_failures:
                        first_failure_year = final_year
                        first_failure_causes = sorted(trend_failures)
                if first_failure_year is None and not reached_horizon:
                    first_failure_year = final_year
                    first_failure_causes = ["ended_before_year_200"]
                rows.append({
                    "pollution_tier": tier,
                    "settling_years": settling,
                    "edi_floor_fraction": edi_floor,
                    "reached_200_years": reached_horizon,
                    "any_collapse": collapsed,
                    "first_failure_year": first_failure_year,
                    "first_failure_causes": json.dumps(first_failure_causes),
                    "full_trend_window_observed": len(trend_rows) == 20,
                    "pollution_levels_met_on_observed_segment": pollutant_pass,
                    "pollution_levels_met_200_years": reached_horizon and not collapsed and pollutant_pass,
                    "pollution_trend_pass": trend_pass,
                    "edi_floor_met_on_observed_segment": edi_pass,
                    "edi_floor_met_200_years": reached_horizon and not collapsed and edi_pass,
                    "edi_trend_pass": edi_trend_pass,
                    "joint_finite_horizon_pass": (
                        reached_horizon
                        and not collapsed
                        and pollutant_pass
                        and trend_pass
                        and edi_pass
                        and edi_trend_pass
                    ),
                    "minimum_currency": min_currency,
                })
    global_collapse_year = None
    regional_collapse_years = [None] * 4
    for row in trace:
        if row["global_collapse"] and global_collapse_year is None:
            global_collapse_year = row["year"]
        for region, region_collapsed in enumerate(row["regional_collapse"]):
            if region_collapsed and regional_collapse_years[region] is None:
                regional_collapse_years[region] = row["year"]
    final_pollutants = {}
    for pollutant in ("PM2.5", "Nitrate-N", "Lead"):
        final_values = []
        for region in range(4):
            final_values.append(trace[-1]["regions"][region][pollutant])
        final_pollutants[pollutant] = final_values
    summary = {
        "years_observed": final_year,
        "reached_200_years": reached_horizon,
        "global_collapse_year": global_collapse_year,
        "regional_collapse_years": regional_collapse_years,
        "regional_collapse": regional_collapse,
        "catastrophe_occurred": catastrophe_occurred,
        "minimum_currency": min_currency,
        "minimum_currency_by_region": min_currency_by_region,
        "minimum_EDI_by_region": min_edi_by_region,
        "final_EDI_by_region": final_edi_by_region,
        "final_currency_by_region": final_currency_by_region,
        "investment_spending_by_region": investment_spending,
        "mitigation_needed_years_by_region": mitigation_needed,
        "mitigation_blocked_by_cooldown_by_region": mitigation_blocked_cooldown,
        "mitigation_blocked_by_currency_by_region": mitigation_blocked_currency,
        "action_counts": action_counts,
        "final_CO2_ppm": trace[-1]["regions"][0]["CO2"],
        "final_pollutants": final_pollutants,
        "final20_pollutant_slopes": pollutant_slopes,
        "final20_EDI_slopes": edi_slopes,
    }
    return summary, rows


def evaluate_episode(scenario, spec, seed):
    environment = make_environment(scenario)
    observations = environment.reset(seed)
    initial_edi = []
    for observation in observations:
        initial_edi.append(observation["EDI"])
    environment.feasibility_initial_edi = initial_edi
    trace = [initial_record(observations)]
    while True:
        masks = environment.get_action_masks()
        actions, decisions = choose_actions(environment, observations, masks, spec)
        next_observations, terminated, truncated, info = environment.step(actions)
        row = annual_record(next_observations, info)
        row["decisions"] = decisions
        trace.append(row)
        observations = next_observations
        if terminated or truncated:
            break
    summary, criteria = evaluate_criteria(trace, environment.feasibility_initial_edi)
    return summary, criteria, trace


def main():
    os.makedirs(OUTPUT, exist_ok=False)
    scenario_rows = scenario_specs()
    specs = controller_specs()
    metadata = {
        "purpose": "Finite-horizon environment-only deterministic rule feasibility search",
        "rl_training": False,
        "environment_equations_modified": False,
        "horizon_years": HORIZON,
        "evaluation_seeds": list(EVALUATION_SEEDS),
        "scenarios": scenario_rows,
        "controller_grid": specs,
        "criterion_grid": {
            "pollutant_limits": POLLUTANT_LIMITS,
            "settling_years": SETTLING_YEARS,
            "edi_floors": EDI_FLOORS,
            "trend_window": [TREND_START_YEAR, TREND_END_YEAR],
            "trend_tolerance": TREND_TOLERANCE,
        },
        "diagnostics": [
            "year of termination and collapse cause",
            "first violated pollution/EDI criterion",
            "annual pollutant, EDI, currency, and risk trajectories",
            "regional minimum/final EDI and currency",
            "mitigation opportunities blocked by cooldown or currency",
            "paired centralized versus decentralized survival and matched common-year outcomes",
        ],
        "limitations": [
            "Finite policy grid; failure to find a pass is not proof of infeasibility.",
            "Controller rules are candidates, not optimal-control bounds.",
            "Episode-level catastrophe process remains as configured and is recorded per run.",
            "The centralized allocation rule selects two regions under global pressure; "
            "it is a heuristic, not an optimized joint controller.",
        ],
    }
    with open(f"{OUTPUT}/settings.json", "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    summary_path = f"{OUTPUT}/episode_summaries.csv"
    criteria_path = f"{OUTPUT}/criterion_results.csv"
    trajectory_path = f"{OUTPUT}/pollutant_economic_trajectories.csv"
    summary_records = []
    criterion_index = {}
    trajectory_summary_index = {}
    with (
        open(summary_path, "w", newline="", encoding="utf-8") as summary_handle,
        open(criteria_path, "w", newline="", encoding="utf-8") as criteria_handle,
        open(trajectory_path, "w", newline="", encoding="utf-8") as trajectory_handle,
    ):
        summary_writer = None
        criteria_writer = None
        trajectory_writer = None
        for scenario in scenario_rows:
            for spec in specs:
                for seed in EVALUATION_SEEDS:
                    summary, criteria, trace = evaluate_episode(scenario, spec, seed)
                    base = {
                        "scenario": scenario["scenario"],
                        "seed": seed,
                        **spec,
                        **summary,
                    }
                    summary_records.append(base)
                    episode_key = (scenario["scenario"], seed, spec["kind"], spec["profile"],
                                   spec["local_risk_trigger"], spec["co2_trigger_ppm"],
                                   spec["edi_target_multiplier"])
                    trajectory_summary = {}
                    for record in trace:
                        edi_values = []
                        currency_values = []
                        pm25_values = []
                        nitrate_values = []
                        lead_values = []
                        regional_risk_values = []
                        for region in record["regions"]:
                            edi_values.append(region["EDI"])
                            currency_values.append(region["currency"])
                            pm25_values.append(region["PM2.5"])
                            nitrate_values.append(region["Nitrate-N"])
                            lead_values.append(region["Lead"])
                            regional_risk_values.append(region["regional_risk"])
                        trajectory_summary[record["year"]] = {
                            "CO2": record["regions"][0]["CO2"],
                            "mean_EDI": sum(edi_values) / 4,
                            "minimum_EDI": min(edi_values),
                            "mean_currency": sum(currency_values) / 4,
                            "mean_PM2.5": sum(pm25_values) / 4,
                            "mean_Nitrate-N": sum(nitrate_values) / 4,
                            "mean_Lead": sum(lead_values) / 4,
                            "maximum_regional_risk": max(regional_risk_values),
                            "global_risk": record["regions"][0]["global_risk"],
                        }
                    trajectory_summary_index[episode_key] = trajectory_summary
                    if summary_writer is None:
                        summary_writer = csv.DictWriter(summary_handle, fieldnames=list(base))
                        summary_writer.writeheader()
                    serialized_base = {}
                    for key, value in base.items():
                        if isinstance(value, (dict, list)):
                            serialized_base[key] = json.dumps(value)
                        else:
                            serialized_base[key] = value
                    summary_writer.writerow(serialized_base)
                    for criterion in criteria:
                        row = {
                            "scenario": scenario["scenario"],
                            "seed": seed,
                            **spec,
                            **criterion,
                        }
                        if criteria_writer is None:
                            criteria_writer = csv.DictWriter(criteria_handle, fieldnames=list(row))
                            criteria_writer.writeheader()
                        criteria_writer.writerow(row)
                        key = (row["scenario"], row["seed"], row["kind"], row["profile"],
                               row["local_risk_trigger"], row["co2_trigger_ppm"],
                               row["edi_target_multiplier"], row["pollution_tier"],
                               row["settling_years"], row["edi_floor_fraction"])
                        criterion_index[key] = row
                    for record in trace:
                        for region, values in enumerate(record["regions"]):
                            decision = record.get("decisions", [None] * 4)[region]
                            mitigation_needed = False
                            mitigation_available = False
                            preferred_action_available = False
                            mitigation_block_reason = None
                            if decision is not None:
                                mitigation_needed = decision["mitigation_needed"]
                                mitigation_available = decision["mitigation_available"]
                                preferred_action_available = decision["preferred_action_available"]
                                mitigation_block_reason = decision["mitigation_block_reason"]
                            trajectory_row = {
                                "scenario": scenario["scenario"],
                                "seed": seed,
                                **spec,
                                "year": record["year"],
                                "region": region,
                                "PM2.5_ug_m3": values["PM2.5"],
                                "CO2_ppm": values["CO2"],
                                "Nitrate_N_mg_L": values["Nitrate-N"],
                                "Lead_mg_kg": values["Lead"],
                                "regional_risk": values["regional_risk"],
                                "global_risk": values["global_risk"],
                                "EDI": values["EDI"],
                                "currency": values["currency"],
                                "regional_collapse": record["regional_collapse"][region],
                                "global_collapse": record["global_collapse"],
                                "catastrophe": record["catastrophe"],
                                "action": record["actions"][region],
                                "investment_cost": record["investment_costs"][region],
                                "investment_type": record["investment_types"][region],
                                "mitigation_needed": mitigation_needed,
                                "mitigation_available": mitigation_available,
                                "preferred_action_available": preferred_action_available,
                                "mitigation_block_reason": mitigation_block_reason,
                            }
                            if trajectory_writer is None:
                                trajectory_writer = csv.DictWriter(trajectory_handle,
                                                                   fieldnames=list(trajectory_row))
                                trajectory_writer.writeheader()
                            trajectory_writer.writerow(trajectory_row)

    comparison_path = f"{OUTPUT}/centralized_vs_independent.csv"
    comparison_rows = []
    for central in summary_records:
        if central["kind"] != "centralized_full_state":
            continue
        for decentralized_profile in DECENTRALIZED_PROFILES:
            if decentralized_profile == "local_only":
                candidate_co2_triggers = (None,)
            else:
                candidate_co2_triggers = (central["co2_trigger_ppm"],)
            for decentralized_co2 in candidate_co2_triggers:
                decentralized = None
                for candidate in summary_records:
                    matches_comparison = (
                        candidate["scenario"] == central["scenario"]
                        and candidate["seed"] == central["seed"]
                        and candidate["kind"] == "independent_decentralized"
                        and candidate["profile"] == decentralized_profile
                        and candidate["local_risk_trigger"] == central["local_risk_trigger"]
                        and candidate["co2_trigger_ppm"] == decentralized_co2
                        and candidate["edi_target_multiplier"] == central["edi_target_multiplier"]
                    )
                    if matches_comparison:
                        decentralized = candidate
                        break
                if decentralized is None:
                    continue
                central_mean_edi = sum(central["final_EDI_by_region"]) / 4
                decentralized_mean_edi = sum(decentralized["final_EDI_by_region"]) / 4
                central_key = (central["scenario"], central["seed"], central["kind"], central["profile"],
                               central["local_risk_trigger"], central["co2_trigger_ppm"],
                               central["edi_target_multiplier"])
                decentralized_key = (decentralized["scenario"], decentralized["seed"],
                                     decentralized["kind"], decentralized["profile"],
                                     decentralized["local_risk_trigger"], decentralized["co2_trigger_ppm"],
                                     decentralized["edi_target_multiplier"])
                common_year = min(int(central["years_observed"]), int(decentralized["years_observed"]))
                central_common = trajectory_summary_index[central_key][common_year]
                decentralized_common = trajectory_summary_index[decentralized_key][common_year]
                for tier in POLLUTANT_LIMITS:
                    for settling in SETTLING_YEARS:
                        for edi_floor in EDI_FLOORS:
                            ckey = (*central_key, tier, settling, edi_floor)
                            dkey = (*decentralized_key, tier, settling, edi_floor)
                            cresult, dresult = criterion_index.get(ckey), criterion_index.get(dkey)
                            if cresult is None or dresult is None:
                                continue
                            comparison_rows.append({
                                "scenario": central["scenario"],
                                "seed": central["seed"],
                                "local_risk_trigger": central["local_risk_trigger"],
                                "central_co2_trigger_ppm": central["co2_trigger_ppm"],
                                "edi_target_multiplier": central["edi_target_multiplier"],
                                "decentralized_profile": decentralized_profile,
                                "pollution_tier": tier,
                                "settling_years": settling,
                                "edi_floor_fraction": edi_floor,
                                "centralized_survival_years": central["years_observed"],
                                "independent_survival_years": decentralized["years_observed"],
                                "survival_year_difference": (
                                    central["years_observed"] - decentralized["years_observed"]
                                ),
                                "common_comparison_year": common_year,
                                "centralized_mean_final_EDI": central_mean_edi,
                                "independent_mean_final_EDI": decentralized_mean_edi,
                                "terminal_mean_EDI_difference_unmatched_horizon": (
                                    central_mean_edi - decentralized_mean_edi
                                ),
                                "minimum_final_EDI_centralized": min(central["final_EDI_by_region"]),
                                "minimum_final_EDI_independent": min(decentralized["final_EDI_by_region"]),
                                "final_CO2_centralized_ppm": central["final_CO2_ppm"],
                                "final_CO2_independent_ppm": decentralized["final_CO2_ppm"],
                                "terminal_CO2_difference_unmatched_horizon_ppm": (
                                    central["final_CO2_ppm"] - decentralized["final_CO2_ppm"]
                                ),
                                "common_year_mean_EDI_difference": (
                                    central_common["mean_EDI"] - decentralized_common["mean_EDI"]
                                ),
                                "common_year_minimum_EDI_difference": (
                                    central_common["minimum_EDI"] - decentralized_common["minimum_EDI"]
                                ),
                                "common_year_mean_currency_difference": (
                                    central_common["mean_currency"] - decentralized_common["mean_currency"]
                                ),
                                "common_year_CO2_difference_ppm": (
                                    central_common["CO2"] - decentralized_common["CO2"]
                                ),
                                "common_year_mean_PM25_difference": (
                                    central_common["mean_PM2.5"] - decentralized_common["mean_PM2.5"]
                                ),
                                "common_year_mean_nitrate_difference": (
                                    central_common["mean_Nitrate-N"] - decentralized_common["mean_Nitrate-N"]
                                ),
                                "common_year_mean_lead_difference": (
                                    central_common["mean_Lead"] - decentralized_common["mean_Lead"]
                                ),
                                "common_year_max_regional_risk_difference": (
                                    central_common["maximum_regional_risk"]
                                    - decentralized_common["maximum_regional_risk"]
                                ),
                                "common_year_global_risk_difference": (
                                    central_common["global_risk"] - decentralized_common["global_risk"]
                                ),
                                "centralized_minimum_currency": central["minimum_currency"],
                                "independent_minimum_currency": decentralized["minimum_currency"],
                                "joint_pass_centralized": cresult["joint_finite_horizon_pass"],
                                "joint_pass_independent": dresult["joint_finite_horizon_pass"],
                                "joint_pass_difference": (
                                    int(cresult["joint_finite_horizon_pass"])
                                    - int(dresult["joint_finite_horizon_pass"])
                                ),
                                "first_failure_year_centralized": cresult["first_failure_year"],
                                "first_failure_year_independent": dresult["first_failure_year"],
                                "first_failure_cause_centralized": cresult["first_failure_causes"],
                                "first_failure_cause_independent": dresult["first_failure_causes"],
                            })
    if comparison_rows:
        with open(comparison_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(comparison_rows[0]))
            writer.writeheader()
            writer.writerows(comparison_rows)
    print(f"Wrote environment-only feasibility results to {OUTPUT}")


if __name__ == "__main__":
    main()

"""Versioned integrated Study 3 environment with modular environmental changes."""

import copy
import math
import random


from study_3_pollutant_dynamics.environment.catastrophes import draw_episode_catastrophe
from study_3_pollutant_dynamics.environment.catastrophe_impacts import (apply_event_to_recovery, current_activity_multipliers,
                                                            event_flow_multipliers, new_recovery_state)
from study_3_pollutant_dynamics.environment.collapse import CollapseTracker
from study_3_pollutant_dynamics.environment.co2_pathways import external_emissions_path
from study_3_pollutant_dynamics.configuration.economic_parameters import (PM25_REFERENCE_EMISSIONS_TONS,
                                                            REGIONAL_ECONOMIC_PARAMETERS, STAGE_2_SCENARIOS)
from study_3_pollutant_dynamics.legacy.environment import PollutantDynamicsEnvironment
from study_3_pollutant_dynamics.configuration.environment_v2_parameters import (REGIONS as V2_REGIONS,
                                                                  V2_CANDIDATE_PARAMETERS)
from study_3_pollutant_dynamics.economics.financial_assistance import (DEFAULT_TRANSFER_FRACTIONS, resolve_transfers)
from study_3_pollutant_dynamics.economics.growth_damage import calculate_growth_transition, update_exposure_memory
from study_3_pollutant_dynamics.environment.mitigation import (cleanup_capacity, lead_mobile_fraction, prevention_fraction,
                                                   purchase_costs, validate_mitigation_parameters)
from study_3_pollutant_dynamics.configuration.mitigation_parameters import MITIGATION_POLICIES
from study_3_pollutant_dynamics.environment.pollution_indices import global_pollution_risk, regional_pollution_risk
from study_3_pollutant_dynamics.environment.preparedness import update_dpi

from study_3_pollutant_dynamics.economics.regional_economics import calculate_annual_income, calculate_emission_activity_index
from study_3_pollutant_dynamics.training.formulation_v2 import STATE_BIN_EDGES_V2, encode_dqn_observation_v2

from study_3_pollutant_dynamics.economics.sector_economics import (
    SECTOR_EMISSION_INTENSITIES, SECTORS, initial_sector_shares, sector_investment_cost,
    validate_sector_shares,
)
from study_3_pollutant_dynamics.environment.severity import assess_pollutant_severity


MITIGATION_ACTIONS = {
    "mitigate_prevention": "prevention_focused",
    "mitigate_cleanup": "cleanup_focused",
    "mitigate_containment": ("containment",),
    "mitigate_balanced": "balanced",
}

ACTION_NAMES_V2 = (
    "maintain",
    *("develop_" + sector for sector in SECTORS),
    *MITIGATION_ACTIONS,
    "prepare_small", "prepare_large",
    *("assist_" + region.replace(" ", "_") + "_" + tier
      for region in V2_REGIONS for tier in ("small", "large")),
)


class Study3IntegratedEnvironmentV2:
    """Annual four-region environment; legacy Study 3 environment is unchanged."""

    environment_version = "v2"
    action_names = ACTION_NAMES_V2
    state_bin_edges = STATE_BIN_EDGES_V2

    def __init__(self, config, parameters=None, income_retention_fraction=0.6,
                 starting_currency_multiplier=1.0, sector_flow_compression=None):
        if tuple(config.regions) != tuple(V2_REGIONS):
            raise ValueError("Study 3 v2 requires the four configured Census regions in canonical order")
        if not 0 <= income_retention_fraction <= 1 or starting_currency_multiplier < 0:
            raise ValueError("Income retention or starting currency multiplier is invalid")
        self.config = config
        if "external_emissions_gtco2_year" not in config.co2:
            scenario = config.scenario_names.get("co2", "reference")
            condition = {"low": "favorable", "reference": "reference", "high": "adverse"}.get(scenario, "reference")
            config.co2["external_condition"] = condition
            config.co2["external_emissions_gtco2_year"] = external_emissions_path(
                condition, max(200, config.episode_steps))
        config.co2["background_growth_ppm_year"] = 0.0
        config.co2.setdefault("annual_catastrophe_emissions_gtco2_year", [0.0] * len(config.regions))
        self._initial_dynamic_parameters = {
            "pm25_emissions": tuple(config.pm25["annual_emission_change_tons"]),
            "co2_emissions": tuple(config.co2["annual_emissions_gtco2_year"]),
            "co2_catastrophe_emissions": tuple(config.co2.get("annual_catastrophe_emissions_gtco2_year", (0.0,) * len(config.regions))),
            "nitrate_inputs": tuple(config.nitrate["annual_input_kg_n"]),
            "lead_inputs": tuple(config.lead["annual_input_kg_pb"]),
            "lead_mobile_fraction": copy.deepcopy(config.lead["mobile_fraction"]),
            "nitrate_denitrification": config.nitrate["denitrification_rate_per_year"],
        }
        self.parameters = copy.deepcopy(V2_CANDIDATE_PARAMETERS)
        if parameters:
            self.parameters.update(copy.deepcopy(parameters))
        growth_contributions = self.parameters["sector_growth_contribution_edi_points"]
        if (set(growth_contributions) != set(SECTORS)
                or any(not math.isfinite(float(value)) or float(value) < 0
                       for value in growth_contributions.values())):
            raise ValueError("Each sector needs a finite, nonnegative EDI growth contribution")
        validate_mitigation_parameters(self.parameters["mitigation_projects"],
                                       self.parameters["prevention_fraction_cap"])
        purchase_interval = self.parameters["project_purchase_frequency_years"]
        if type(purchase_interval) is not int or purchase_interval < 1:
            raise ValueError("Project purchase interval must be a positive integer number of years")
        self.regions = tuple(config.regions)
        self.income_retention_fraction = float(income_retention_fraction)
        self.starting_currency_multiplier = float(starting_currency_multiplier)
        if sector_flow_compression is not None:
            self.parameters["sector_flow_compression"] = float(sector_flow_compression)
        self.sector_flow_compression = float(self.parameters["sector_flow_compression"])
        if not math.isfinite(self.sector_flow_compression) or not 0 <= self.sector_flow_compression <= 1:
            raise ValueError("sector_flow_compression must be in [0, 1]")
        self.pollutant_environment = PollutantDynamicsEnvironment(config)
        self.rng = random.Random()
        self.started = False
        self.done = False
        self.step_count = 0

    def encode_agent_observation(self, observation):
        return encode_dqn_observation_v2(observation, self.state_bin_edges)

    def _build_action(self, name):
        if name.startswith("assist_"):
            pieces = name.split("_")
            recipient_name = " ".join(pieces[1:-1]).replace("Northeast", "Northeast").replace("Midwest", "Midwest")
            if recipient_name not in self.regions:
                recipient_name = " ".join(pieces[1:-1])
            return {"type": "assist", "recipient": self.regions.index(recipient_name),
                    "tier": 0 if pieces[-1] == "small" else 1}
        if name == "maintain":
            return {"type": "maintain"}
        if name.startswith("develop_"):
            return {"type": "develop", "sector": name[len("develop_"):].replace("_", " ")}
        if name in MITIGATION_ACTIONS:
            return {"type": "mitigate", "package": name}
        if name.startswith("prepare_"):
            return {"type": "prepare", "tier": 0 if name.endswith("small") else 1}
        raise ValueError("Unknown Study 3 v2 action: " + str(name))

    def _actions_for_region(self, region):
        return {name: self._build_action(name) for name in self.action_names
                if name == "maintain" or not name.startswith("assist_")
                or self._build_action(name)["recipient"] != region}

    def _sector_intensity_factors(self, region, pollutant):
        initial = initial_sector_shares(self.regions[region])
        raw = {}
        known = []
        for sector in SECTORS:
            value = SECTOR_EMISSION_INTENSITIES[sector][pollutant]
            if value is not None:
                raw[sector] = float(value)
                known.append(float(value))
        if not known:
            return {sector: 1.0 for sector in SECTORS}, tuple(SECTORS)
        known.sort()
        median = known[len(known) // 2] if len(known) % 2 else (known[len(known) // 2 - 1] + known[len(known) // 2]) / 2
        imputed = []
        for sector in SECTORS:
            if sector not in raw:
                multiplier = float(self.parameters.get("sector_missing_intensity_multipliers", {})
                                   .get(pollutant, {}).get(sector, 1.0))
                if not math.isfinite(multiplier) or multiplier < 0:
                    raise ValueError("Missing-intensity scenario multipliers must be finite and nonnegative")
                raw[sector] = median * multiplier
                imputed.append(sector)
        mean = sum(initial[sector] * raw[sector] for sector in SECTORS)
        compressed = {sector: min(2.0, max(0.5, (raw[sector] / max(mean, 1e-12)) ** self.sector_flow_compression))
                      for sector in SECTORS}
        base_mean = sum(initial[sector] * compressed[sector] for sector in SECTORS)
        return {sector: value / base_mean for sector, value in compressed.items()}, tuple(imputed)

    def _sector_mix_factor(self, region, pollutant):
        factors, imputed = self._sector_intensity_factors(region, pollutant)
        value = sum(self.sector_shares[region][sector] * factors[sector] for sector in SECTORS)
        initial = initial_sector_shares(self.regions[region])
        baseline = sum(initial[sector] * factors[sector] for sector in SECTORS)
        return value / baseline, imputed

    def reset(self, seed=0, forced_catastrophe=None):
        self.config.pm25["annual_emission_change_tons"] = list(self._initial_dynamic_parameters["pm25_emissions"])
        self.config.co2["annual_emissions_gtco2_year"] = list(self._initial_dynamic_parameters["co2_emissions"])
        self.config.co2["annual_catastrophe_emissions_gtco2_year"] = [0.0] * len(self.regions)
        self.config.nitrate["annual_input_kg_n"] = list(self._initial_dynamic_parameters["nitrate_inputs"])
        self.config.lead["annual_input_kg_pb"] = list(self._initial_dynamic_parameters["lead_inputs"])
        self.config.lead["mobile_fraction"] = copy.deepcopy(self._initial_dynamic_parameters["lead_mobile_fraction"])
        self.config.nitrate["denitrification_rate_per_year"] = self._initial_dynamic_parameters.get(
            "nitrate_denitrification", self.config.nitrate["denitrification_rate_per_year"])
        self.rng.seed(seed)
        self.seed = seed
        self.step_count = 0
        self.done = False
        self.started = True
        self.pollutant_environment.reset(seed)
        self.currency = [row["initial_currency"] * self.starting_currency_multiplier
                         for row in REGIONAL_ECONOMIC_PARAMETERS]
        self.edi = [row["initial_edi"] for row in REGIONAL_ECONOMIC_PARAMETERS]
        self.income_base = [row["annual_income"] for row in REGIONAL_ECONOMIC_PARAMETERS]
        self.previous_edi_income_factor = [1.0] * len(self.regions)
        self.sector_shares = [initial_sector_shares(region) for region in self.regions]
        self.active = [True] * len(self.regions)
        self.regional_collapse = [CollapseTracker() for _ in self.regions]
        self.global_collapse = CollapseTracker()
        self.exposure_memory = [{"PM2.5": 0.0, "CO2": 0.0, "Nitrate-N": 0.0, "Lead": 0.0}
                                for _ in self.regions]
        self.dpi = [float(self.parameters["initial_dpi"])] * len(self.regions)
        self.projects = [[] for _ in self.regions]
        self.next_project_purchase_year = [0] * len(self.regions)
        self.recovery_state = new_recovery_state(len(self.regions))
        self.event_plan = draw_episode_catastrophe(
            self.rng, self.config.episode_steps,
            self.parameters["catastrophe_probability_per_episode"],
            self.parameters["catastrophe_weather_mix_fraction"],
            self.parameters["catastrophe_region_pseudocount"], forced_catastrophe,
            self.parameters["catastrophe_severity_weights"],
            self.parameters["catastrophe_geophysical_type_weights"],
            self.parameters["catastrophe_footprint_expansion_probabilities"],
        )
        self.regional_risks, self.global_risk, self.severity = self._risk_state(self.pollutant_environment._observations())
        self.exposure_memory = [{name: assessment[name]["score"]
                                 for name in ("PM2.5", "CO2", "Nitrate-N", "Lead")}
                                for assessment in self.severity]
        return self._observations()

    def get_action_masks(self):
        if not self.started or self.done:
            raise RuntimeError("Reset the environment before requesting action masks")
        masks = []
        for region in range(len(self.regions)):
            valid = []
            for name in self.action_names:
                action = self._build_action(name)
                allowed = self.active[region]
                if not self.active[region]:
                    allowed = name == "maintain"
                elif action["type"] == "assist":
                    allowed = (action["recipient"] != region and self.active[action["recipient"]]
                               and self.currency[region] > 0)
                elif action["type"] == "develop":
                    cost = sector_investment_cost(action["sector"], self.parameters["sector_cost_reference"],
                                                  curvature=self.parameters["sector_cost_curvature"])
                    allowed = allowed and self.currency[region] >= cost
                elif action["type"] == "prepare":
                    _, cost = self.parameters["dpi_investment_tiers"][action["tier"]]
                    allowed = allowed and self.currency[region] >= cost
                elif action["type"] == "mitigate":
                    package = self._mitigation_package(action["package"])
                    due = self.step_count + 1 >= self.next_project_purchase_year[region]
                    cost = purchase_costs(package, self.parameters["mitigation_projects"]) if due else 0.0
                    allowed = allowed and due and self.currency[region] >= cost
                valid.append(bool(allowed))
            if not any(valid):
                valid[self.action_names.index("maintain")] = True
            masks.append(tuple(valid))
        return tuple(masks)

    def _mitigation_package(self, action_name):
        if action_name == "mitigate_containment":
            return (("containment", "Lead"),)
        return MITIGATION_POLICIES[MITIGATION_ACTIONS[action_name]]

    def _observations(self, pollutant_observations=None):
        if pollutant_observations is None:
            pollutant_observations = self.pollutant_environment._observations()
        observations = []
        for index, pollutant in enumerate(pollutant_observations):
            soil_mg_kg = pollutant["Lead_total_kg"] / self.config.lead["soil_mass_kg"] * 1_000_000
            dominant_sector = max(range(len(SECTORS)), key=lambda si: self.sector_shares[index][SECTORS[si]])
            diversity = 1 - sum(value * value for value in self.sector_shares[index].values())
            countdown = self.regional_collapse[index].countdown_remaining or 0
            peer_mask = 0
            peer_index = 0
            for other in range(len(self.regions)):
                if other == index:
                    continue
                if self.active[other]:
                    peer_mask |= (1 << peer_index)
                peer_index += 1
            observation = dict(pollutant)
            observation.update({
                "EDI": self.edi[index], "currency": self.currency[index], "region_index": index,
                "year": self.step_count, "Lead_total_mg_kg": soil_mg_kg,
                "regional_risk": self.regional_risks[index], "global_risk": self.global_risk,
                "collapse_countdown": countdown,
                "permanent_damage": self.regional_collapse[index].permanent_damage,
                "DPI": self.dpi[index], "dominant_sector_index": dominant_sector,
                "sector_diversity": diversity, "recovery_years_remaining": self.recovery_state[index]["years_remaining"],
                "active": int(self.active[index]), "peer_active_mask": peer_mask,
            })
            observations.append(observation)
        return tuple(observations)

    def _risk_state(self, pollutant_observations):
        severity = []
        regional = []
        for index, observation in enumerate(pollutant_observations):
            soil_mg_kg = observation["Lead_total_kg"] / self.config.lead["soil_mass_kg"] * 1_000_000
            values = {
                "PM2.5": observation["PM2.5_ug_m3"], "CO2": observation["CO2_ppm"],
                "Nitrate-N": observation["Nitrate-N_mg_L"], "Lead": soil_mg_kg,
            }
            assessment = {
                name: assess_pollutant_severity(name, value, self.parameters["severity_score_knots"][name])
                for name, value in values.items()
            }
            severity.append(assessment)
            regional.append(regional_pollution_risk({name: assessment[name]["score"]
                                                     for name in ("PM2.5", "Nitrate-N", "Lead")},
                                                    self.parameters["regional_aggregation"],
                                                    self.parameters["regional_aggregation_weights"],
                                                    self.parameters["regional_aggregation_power"]))
        global_value = global_pollution_risk(severity[0]["CO2"]["score"], regional,
                                             self.parameters["global_aggregation"],
                                             self.parameters["global_aggregation_region_weights"],
                                             self.parameters["global_aggregation_power"])
        return tuple(regional), global_value, tuple(severity)

    def _check_actions(self, actions):
        if not isinstance(actions, (list, tuple)) or len(actions) != len(self.regions):
            raise ValueError("Provide one v2 action per region")
        masks = self.get_action_masks()
        for region, action in enumerate(actions):
            if action not in self.action_names:
                raise ValueError("Unknown Study 3 v2 action: " + str(action))
            action_index = self.action_names.index(action)
            if not masks[region][action_index]:
                raise ValueError("Action is invalid or unaffordable for region " + self.regions[region])

    def step(self, actions):
        if not self.started or self.done:
            raise RuntimeError("Reset the environment before stepping")
        self._check_actions(actions)
        year = self.step_count + 1
        # Catastrophe pulses and recovery disruption are annual, non-persistent inputs.
        self.config.co2["annual_catastrophe_emissions_gtco2_year"] = [0.0] * len(self.regions)
        self.config.nitrate["denitrification_rate_per_year"] = self._initial_dynamic_parameters["nitrate_denitrification"]
        active_at_start = tuple(self.active)
        decoded = [self._build_action(action) for action in actions]

        transfer_requests = []
        for action in decoded:
            transfer_requests.append((action["recipient"], action["tier"])
                                     if action["type"] == "assist" else None)
        transfer_result = resolve_transfers(self.currency, self.active, transfer_requests,
                                            DEFAULT_TRANSFER_FRACTIONS)
        self.currency = list(transfer_result["balances"])

        development_costs = [0.0] * len(self.regions)
        development_requests = [None] * len(self.regions)
        investment_costs = [0.0] * len(self.regions)
        investment_requests = [None] * len(self.regions)
        dpi_investment_points = [0.0] * len(self.regions)
        for index, action in enumerate(decoded):
            if not active_at_start[index]:
                continue
            if action["type"] == "develop":
                sector = action["sector"]
                cost = sector_investment_cost(sector, self.parameters["sector_cost_reference"],
                                              curvature=self.parameters["sector_cost_curvature"])
                self.currency[index] -= cost
                development_costs[index] = cost
                development_requests[index] = sector
                self.sector_shares[index] = self._move_sector_share(self.sector_shares[index], sector)
            elif action["type"] == "prepare":
                tier = action["tier"]
                points, cost = self.parameters["dpi_investment_tiers"][tier]
                self.currency[index] -= cost
                dpi_investment_points[index] = points
                investment_costs[index] = cost
                investment_requests[index] = "preparedness"
            elif action["type"] == "mitigate":
                package = self._mitigation_package(action["package"])
                if year >= self.next_project_purchase_year[index]:
                    cost = purchase_costs(package, self.parameters["mitigation_projects"])
                    self.currency[index] -= cost
                    investment_costs[index] = cost
                    investment_requests[index] = action["package"]
                    for category, pollutant_name in package:
                        self.projects[index].append({"category": category, "pollutant": pollutant_name,
                                                     "investment_year": year})
                    self.next_project_purchase_year[index] = (
                        year + self.parameters["project_purchase_frequency_years"])

        self.dpi = [update_dpi(value, dpi_investment_points[index],
                               self.parameters["dpi_annual_decay_fraction"])
                    for index, value in enumerate(self.dpi)]

        event = None
        if self.event_plan["triggered"] and self.event_plan["step"] == year:
            event = self.event_plan
            self.recovery_state = apply_event_to_recovery(
                self.recovery_state, event, self.regions,
                self.parameters["catastrophe_production_disruption"],
                self.parameters["catastrophe_recovery_years"], self.dpi,
                self.parameters["hazard_preparedness_effectiveness"],
                self.parameters["dpi_saturation_constant"],
            )
        activity_recovery, next_recovery_state = current_activity_multipliers(self.recovery_state)

        annual_activity = []
        sector_imputations = []
        for index, economic in enumerate(REGIONAL_ECONOMIC_PARAMETERS):
            edi_factor = calculate_emission_activity_index(
                1.0, self.edi[index], economic["initial_edi"],
                self.parameters["sector_emission_activity_elasticity"],
            )
            flow_factors = {}
            imputed_by_pollutant = {}
            for pollutant_name in ("PM2.5", "CO2", "Nitrate-N", "Lead"):
                flow_factors[pollutant_name], imputed_by_pollutant[pollutant_name] = self._sector_mix_factor(
                    index, pollutant_name)
            sector_imputations.append(imputed_by_pollutant)
            annual_activity.append({
                pollutant_name: edi_factor * activity_recovery[index] * flow_factors[pollutant_name]
                * (1.0 if active_at_start[index]
                   else self.parameters["residual_emissions_fraction"][pollutant_name])
                for pollutant_name in flow_factors
            })

        if event is not None:
            catastrophe_pm25 = [0.0] * len(self.regions)
            catastrophe_co2 = [0.0] * len(self.regions)
            catastrophe_nitrate = [0.0] * len(self.regions)
            catastrophe_lead = [0.0] * len(self.regions)
            for region_name in event["regions"]:
                index = self.regions.index(region_name)
                multipliers = event_flow_multipliers(
                    event["hazard"],
                    self.parameters["catastrophe_flow_multiplier_overrides"].get(event["hazard"]),
                    event["severity"],
                )
                catastrophe_pm25[index] = PM25_REFERENCE_EMISSIONS_TONS * (multipliers["PM2.5"] - 1.0)
                catastrophe_co2[index] = self._initial_dynamic_parameters["co2_emissions"][index] * (multipliers["CO2"] - 1.0)
                catastrophe_nitrate[index] = self._initial_dynamic_parameters["nitrate_inputs"][index] * (multipliers["Nitrate-N"] - 1.0)
                catastrophe_lead[index] = self._initial_dynamic_parameters["lead_inputs"][index] * (multipliers["Lead"] - 1.0)
            # Catastrophe pollution is an independent release, not a production multiplier.
            self.config.co2["annual_catastrophe_emissions_gtco2_year"] = catastrophe_co2
            self.config.nitrate["denitrification_rate_per_year"] *= float(
                self.parameters["catastrophe_denitrification_multiplier"])
        else:
            catastrophe_pm25 = catastrophe_co2 = catastrophe_nitrate = catastrophe_lead = [0.0] * len(self.regions)

        prevention_fractions = {name: [] for name in ("PM2.5", "CO2", "Nitrate-N", "Lead")}
        cleanup_capacities = {name: [] for name in ("CO2", "Nitrate-N", "Lead")}
        for index in range(len(self.regions)):
            for pollutant_name in prevention_fractions:
                prevention_fractions[pollutant_name].append(
                    prevention_fraction(
                        self.projects[index], year, pollutant_name,
                        self.parameters["mitigation_projects"], self.parameters["prevention_fraction_cap"]))
            for pollutant_name, reference, initial_stock in (
                ("CO2", self.config.co2["reference_emissions_gtco2_year"][index], 0.0),
                ("Nitrate-N", 0.0, self.config.nitrate["initial_stock_kg_n"][index]),
                ("Lead", 0.0, self.config.lead["initial_stock_kg_pb"][index]),
            ):
                cleanup_capacities[pollutant_name].append(
                    cleanup_capacity(self.projects[index], year, pollutant_name, reference, initial_stock,
                                     self.parameters["mitigation_projects"]))

        pm25_changes = []
        co2_emissions = []
        nitrate_inputs = []
        lead_inputs = []
        for index in range(len(self.regions)):
            pm25_reference = PM25_REFERENCE_EMISSIONS_TONS
            pm25_current = pm25_reference * annual_activity[index]["PM2.5"]
            pm25_current *= 1 - prevention_fractions["PM2.5"][index]
            pm25_changes.append(pm25_current - pm25_reference + catastrophe_pm25[index])

            co2_reference = self.config.co2["reference_emissions_gtco2_year"][index]
            co2_baseline = self._initial_dynamic_parameters["co2_emissions"][index]
            co2_current = co2_baseline * annual_activity[index]["CO2"]
            co2_current *= 1 - prevention_fractions["CO2"][index]
            co2_current = max(0.0, co2_current - cleanup_capacities["CO2"][index])
            co2_emissions.append(co2_current)

            nitrate_baseline = self._initial_dynamic_parameters["nitrate_inputs"][index]
            nitrate_current = nitrate_baseline * annual_activity[index]["Nitrate-N"]
            nitrate_current *= 1 - prevention_fractions["Nitrate-N"][index]
            nitrate_inputs.append(max(0.0, nitrate_current + catastrophe_nitrate[index]))
            lead_baseline = self._initial_dynamic_parameters["lead_inputs"][index]
            lead_current = lead_baseline * annual_activity[index]["Lead"]
            lead_current *= 1 - prevention_fractions["Lead"][index]
            lead_inputs.append(max(0.0, lead_current + catastrophe_lead[index]))

        self.config.pm25["annual_emission_change_tons"] = pm25_changes
        self.config.co2["annual_emissions_gtco2_year"] = co2_emissions
        self.config.nitrate["annual_input_kg_n"] = nitrate_inputs
        self.config.lead["annual_input_kg_pb"] = lead_inputs
        base_mobile_fraction = self._initial_dynamic_parameters["lead_mobile_fraction"]
        if isinstance(base_mobile_fraction, (list, tuple)):
            self.config.lead["mobile_fraction"] = [
                lead_mobile_fraction(self.projects[index], year, base_mobile_fraction[index],
                                     self.parameters["mitigation_projects"])
                for index in range(len(self.regions))
            ]
        else:
            self.config.lead["mobile_fraction"] = [
                lead_mobile_fraction(self.projects[index], year, base_mobile_fraction,
                                     self.parameters["mitigation_projects"])
                for index in range(len(self.regions))
            ]

        nitrate_before = tuple(self.pollutant_environment.stocks["Nitrate-N"])
        lead_before = tuple(self.pollutant_environment.stocks["Lead"])
        pollutant_observations, _, _, info = self.pollutant_environment.step()

        nitrate_removed = []
        lead_removed = []
        next_nitrate = list(self.pollutant_environment.stocks["Nitrate-N"])
        next_lead = list(self.pollutant_environment.stocks["Lead"])
        next_mobile_nitrate = list(self.pollutant_environment.mobile_stocks["Nitrate-N"])
        next_mobile_lead = list(self.pollutant_environment.mobile_stocks["Lead"])
        for index in range(len(self.regions)):
            nitrate_remove = min(next_nitrate[index], cleanup_capacities["Nitrate-N"][index])
            lead_remove = min(next_lead[index], cleanup_capacities["Lead"][index])
            nitrate_removed.append(nitrate_remove)
            lead_removed.append(lead_remove)
            next_nitrate[index] -= nitrate_remove
            next_lead[index] -= lead_remove
            next_mobile_nitrate[index] = next_nitrate[index]
            next_mobile_lead[index] = next_lead[index] * self.config.lead["mobile_fraction"][index]
        self.pollutant_environment.stocks["Nitrate-N"] = tuple(next_nitrate)
        self.pollutant_environment.stocks["Lead"] = tuple(next_lead)
        self.pollutant_environment.mobile_stocks["Nitrate-N"] = tuple(next_mobile_nitrate)
        self.pollutant_environment.mobile_stocks["Lead"] = tuple(next_mobile_lead)
        info["stocks"] = self.pollutant_environment.stocks
        info["mobile_stocks"] = self.pollutant_environment.mobile_stocks
        info["cleanup_removed"] = {"Nitrate-N_kg": tuple(nitrate_removed), "Lead_kg": tuple(lead_removed),
                                   "CO2_Gt_year": tuple(cleanup_capacities["CO2"])}
        info["emission_inputs"] = {"PM2.5_change_tons": tuple(pm25_changes),
                                   "CO2_gtco2_year": tuple(co2_emissions),
                                   "Nitrate-N_kg_year": tuple(nitrate_inputs),
                                   "Lead_kg_year": tuple(lead_inputs)}

        pollutant_observations = self.pollutant_environment._observations()
        self.regional_risks, self.global_risk, self.severity = self._risk_state(pollutant_observations)
        damage_settings = self.parameters["growth_damage_weights"]
        growth_results = []
        income_results = []
        for index, economic in enumerate(REGIONAL_ECONOMIC_PARAMETERS):
            scores = {name: self.severity[index][name]["score"] for name in ("PM2.5", "CO2", "Nitrate-N", "Lead")}
            self.exposure_memory[index] = update_exposure_memory(
                scores, self.exposure_memory[index], self.parameters["exposure_response_years"])
            action = decoded[index]
            potential = (self.parameters["sector_growth_contribution_edi_points"][action["sector"]]
                         if action["type"] == "develop" and active_at_start[index] else 0.0)
            if not active_at_start[index]:
                growth_result = {"EDI": self.edi[index], "potential_growth": 0.0,
                                 "pollution_productivity": 0.0, "pollution_regression": 0.0,
                                 "event_edi_loss": 0.0, "net_edi_change": 0.0}
            else:
                effective_potential = potential * activity_recovery[index]
                growth_result = calculate_growth_transition(
                    self.edi[index], effective_potential, self.regional_risks[index],
                    self.exposure_memory[index], damage_settings,
                    self.parameters["minimum_development_productivity"],
                    self.parameters["edi_regression_coefficient"],
                    self.parameters["edi_regression_threshold"],
                    (self.parameters["catastrophe_edi_loss"][event["severity"]]
                     if event is not None and self.regions[index] in event["regions"] else 0.0),
                )
                self.edi[index] = growth_result["EDI"]
            growth_results.append(growth_result)

            if active_at_start[index]:
                income_factor = calculate_annual_income(
                    1.0, 0.0, 0, self.edi[index], economic["initial_edi"],
                    STAGE_2_SCENARIOS["income_edi_elasticity"]["reference"],
                )
                normal_income = self.income_base[index] * (1 + economic["annual_income_growth_rate"])
                normal_income *= income_factor / max(self.previous_edi_income_factor[index], 1e-12)
                gross_income = normal_income * activity_recovery[index]
                retained_income = gross_income * self.income_retention_fraction
                self.currency[index] += retained_income
                self.income_base[index] = normal_income
                self.previous_edi_income_factor[index] = income_factor
            else:
                gross_income = 0.0
                retained_income = 0.0
            income_results.append({"gross_income": gross_income, "net_income": gross_income,
                                   "retained_income": retained_income,
                                   "recurring_expense": gross_income - retained_income})

        collapse_results = []
        for index in range(len(self.regions)):
            result = self.regional_collapse[index].advance(
                self.regional_risks[index], self.parameters["regional_critical_threshold"],
                self.parameters["collapse_base_years"], self.parameters["collapse_minimum_years"],
                self.parameters["countdown_shortening_years_per_damage"],
                self.parameters["countdown_hysteresis"],
                self.parameters["extreme_accelerates_countdown"],
                any(self.severity[index][name]["category"] == "Extreme"
                    for name in ("PM2.5", "Nitrate-N", "Lead")),
            )
            self.active[index] = not result["collapsed"]
            collapse_results.append(result)
        global_extreme = self.severity[0]["CO2"]["category"] == "Extreme"
        global_collapse_result = self.global_collapse.advance(
            self.global_risk, self.parameters["global_critical_threshold"],
            self.parameters["collapse_base_years"], self.parameters["collapse_minimum_years"],
            self.parameters["countdown_shortening_years_per_damage"],
            self.parameters["countdown_hysteresis"],
            self.parameters["extreme_accelerates_countdown"], global_extreme,
        )

        self.recovery_state = next_recovery_state
        self.step_count = year
        terminated = bool(global_collapse_result["collapsed"])
        truncated = self.step_count >= self.config.episode_steps and not terminated
        self.done = terminated or truncated
        info["step"] = year
        info["regional_economy"] = tuple({
            "region": self.regions[index], "action": actions[index], "EDI": self.edi[index],
            "currency": self.currency[index], **income_results[index], **growth_results[index],
            "development_cost": development_costs[index], "development_sector": development_requests[index],
            "investment_cost": investment_costs[index], "investment_type": investment_requests[index],
            "DPI": self.dpi[index], "sector_shares": dict(self.sector_shares[index]),
            "emission_activity_factors": dict(annual_activity[index]),
            "sector_intensity_imputations": sector_imputations[index],
            "damage_by_pollutant": dict(self.exposure_memory[index]),
        } for index in range(len(self.regions)))
        info["regional_risk"] = self.regional_risks
        info["global_risk"] = self.global_risk
        info["severity"] = self.severity
        info["regional_collapse"] = tuple(collapse_results)
        info["global_collapse"] = global_collapse_result
        info["catastrophe"] = event
        info["catastrophe_emissions"] = {"PM2.5_tons": tuple(catastrophe_pm25),
                                          "CO2_gtco2_year": tuple(catastrophe_co2),
                                          "Nitrate-N_kg_year": tuple(catastrophe_nitrate),
                                          "Lead_kg_year": tuple(catastrophe_lead),
                                          "denitrification_multiplier": (self.parameters["catastrophe_denitrification_multiplier"] if event else 1.0)}
        info["episode_catastrophe_plan"] = self.event_plan
        info["transfer"] = transfer_result
        info["mass_balance_residuals"] = self._mass_balance_residuals(
            nitrate_before, lead_before, nitrate_inputs, lead_inputs, info, nitrate_removed, lead_removed)
        info["active_regions"] = tuple(self.active)
        info["reward_components"] = None
        return self._observations(pollutant_observations), terminated, truncated, info

    def _move_sector_share(self, shares, sector):
        fraction = float(self.parameters["sector_investment_share_shift"])
        result = {name: (1 - fraction) * value for name, value in shares.items()}
        result[sector] += fraction
        return validate_sector_shares(result)

    def _mass_balance_residuals(self, nitrate_before, lead_before, nitrate_inputs, lead_inputs,
                                info, nitrate_removed, lead_removed):
        nitrate_residuals = []
        lead_residuals = []
        for index in range(len(self.regions)):
            nitrate_flow = info["nitrate_flows"][index]
            nitrate_residuals.append(nitrate_before[index] + nitrate_inputs[index]
                                      - nitrate_flow["outflow_kg_n"]
                                      - nitrate_flow["denitrified_kg_n"]
                                      - nitrate_removed[index]
                                      - self.pollutant_environment.stocks["Nitrate-N"][index])
            lead_flow = info["lead_flows"][index]
            lead_residuals.append(lead_before[index] + lead_inputs[index]
                                  - lead_flow["exported_kg_pb"]
                                  - lead_removed[index]
                                  - self.pollutant_environment.stocks["Lead"][index])
        return {"Nitrate-N_kg": tuple(nitrate_residuals), "Lead_kg": tuple(lead_residuals)}


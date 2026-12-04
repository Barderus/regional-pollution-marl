"""Project timing and pollutant-specific investment effects for Study 3."""

import math

from study_3_pollutant_dynamics.configuration.mitigation_parameters import (MITIGATION_PROJECTS, PREVENTION_FRACTION_CAP)


def validate_mitigation_parameters(project_parameters, prevention_fraction_cap=PREVENTION_FRACTION_CAP):
    if set(project_parameters) != set(MITIGATION_PROJECTS):
        raise ValueError("Mitigation parameters must define prevention, cleanup, and containment")
    prevention_fraction_cap = float(prevention_fraction_cap)
    if not 0 <= prevention_fraction_cap <= 1:
        raise ValueError("Prevention fraction cap must be in [0,1]")
    for category, projects in project_parameters.items():
        if set(projects) != set(MITIGATION_PROJECTS[category]):
            raise ValueError("Mitigation project categories must include the configured pollutants")
        for pollutant, values in projects.items():
            if not math.isfinite(float(values["cost"])) or float(values["cost"]) < 0:
                raise ValueError("Mitigation project costs must be finite and nonnegative")
            if type(values["delay_years"]) is not int or values["delay_years"] < 0:
                raise ValueError("Project delay must be a nonnegative integer number of years")
            if type(values["persistence_years"]) is not int or values["persistence_years"] <= 0:
                raise ValueError("Project persistence must be a positive integer number of years")
            if category == "prevention":
                fraction = float(values["emissions_reduction_fraction"])
                if not math.isfinite(fraction) or not 0 <= fraction <= 1:
                    raise ValueError("Prevention effectiveness must be finite and in [0,1]")
            elif category == "cleanup":
                key = ("capacity_fraction_reference_emissions" if pollutant == "CO2"
                       else "capacity_fraction_initial_stock")
                fraction = float(values[key])
                if not math.isfinite(fraction) or not 0 <= fraction <= 1:
                    raise ValueError("Cleanup capacity fractions must be finite and in [0,1]")
            else:
                multiplier = float(values["mobile_fraction_multiplier"])
                if not math.isfinite(multiplier) or not 0 <= multiplier <= 1:
                    raise ValueError("Containment multipliers must be finite and in [0,1]")
    return True


def project_is_active(project, year, project_parameters=None):
    project_parameters = MITIGATION_PROJECTS if project_parameters is None else project_parameters
    parameters = project_parameters[project["category"]][project["pollutant"]]
    # Benefits begin after the project delay and expire after its persistence window.
    active_year = project["investment_year"] + parameters["delay_years"]
    final_active_year = active_year + parameters["persistence_years"]
    is_active = active_year <= year < final_active_year

    return is_active


def active_project_count(projects, year, category, pollutant, project_parameters=None):
    active_count = 0

    for project in projects:
        if project["category"] != category or project["pollutant"] != pollutant:
            continue

        if project_is_active(project, year, project_parameters):
            active_count += 1

    return active_count


def prevention_fraction(projects, year, pollutant, project_parameters=None, fraction_cap=PREVENTION_FRACTION_CAP):
    if not 0 <= fraction_cap <= 1:
        raise ValueError("Prevention fraction cap must be in [0,1]")
    project_parameters = MITIGATION_PROJECTS if project_parameters is None else project_parameters
    active_count = active_project_count(projects, year, "prevention", pollutant, project_parameters)
    effectiveness = project_parameters["prevention"][pollutant]["emissions_reduction_fraction"]
    fraction = min(fraction_cap, active_count * effectiveness)

    return fraction


def cleanup_capacity(projects, year, pollutant, reference_emissions, initial_stock, project_parameters=None):
    project_parameters = MITIGATION_PROJECTS if project_parameters is None else project_parameters
    active_count = active_project_count(projects, year, "cleanup", pollutant, project_parameters)
    capacity = 0.0

    if active_count == 0:
        return capacity

    project_parameters = project_parameters["cleanup"][pollutant]

    if pollutant == "CO2":
        # CO2 capacity scales with reference emissions; other cleanup scales with initial stock.
        capacity = (reference_emissions * project_parameters["capacity_fraction_reference_emissions"] * active_count)
    else:
        capacity = (initial_stock * project_parameters["capacity_fraction_initial_stock"] * active_count)

    return capacity


def lead_mobile_fraction(projects, year, base_mobile_fraction, project_parameters=None):
    project_parameters = MITIGATION_PROJECTS if project_parameters is None else project_parameters
    active_count = active_project_count(projects, year, "containment", "Lead", project_parameters)
    reduction_multiplier = project_parameters["containment"]["Lead"]["mobile_fraction_multiplier"]
    mobile_fraction = base_mobile_fraction * (reduction_multiplier ** active_count)

    return mobile_fraction


def purchase_costs(policy_projects, project_parameters=None):
    project_parameters = MITIGATION_PROJECTS if project_parameters is None else project_parameters
    total_cost = 0.0

    for category, pollutant in policy_projects:
        total_cost += project_parameters[category][pollutant]["cost"]

    return total_cost

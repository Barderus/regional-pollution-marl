"""Instance-local sensitivity overlays for deterministic feasibility studies.

The frozen Study 3 configuration remains the source baseline. This module
applies explicitly named scenario factors to one constructed environment
instance; it does not change shared parameter constants or model equations.
"""

EXTERNAL_EMISSION_SCALES = (1.0, 0.5, 0.25, 0.0)
CO2_CLEANUP_CAPACITY_FRACTIONS = (0.005, 0.15, 0.30, 0.50)


def apply_feasibility_overlay(environment, external_emission_scale, co2_cleanup_capacity_fraction):
    """Apply the sensitivity factors to a single environment instance.

    Catastrophes are disabled for this deterministic feasibility screen, as
    catastrophe resilience is a separate research question. All other
    parameters, project costs, timing, equations, and action rules are kept.
    """
    external_emission_scale = float(external_emission_scale)
    co2_cleanup_capacity_fraction = float(co2_cleanup_capacity_fraction)
    if not 0.0 <= external_emission_scale <= 1.0:
        raise ValueError("external_emission_scale must be in [0, 1]")
    if not 0.0 <= co2_cleanup_capacity_fraction <= 1.0:
        raise ValueError("CO2 cleanup capacity fraction must be in [0, 1]")

    # Apply factors to this environment copy without changing shared baselines.
    scaled_external_emissions = []
    for value in environment.config.co2["external_emissions_gtco2_year"]:
        scaled_external_emissions.append(float(value) * external_emission_scale)
    environment.config.co2["external_emissions_gtco2_year"] = scaled_external_emissions
    environment.parameters["mitigation_projects"]["cleanup"]["CO2"][
        "capacity_fraction_reference_emissions"
    ] = co2_cleanup_capacity_fraction
    environment.parameters["catastrophe_probability_per_episode"] = 0.0
    return environment

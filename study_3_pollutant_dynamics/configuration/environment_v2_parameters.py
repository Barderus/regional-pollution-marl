"""Candidate parameters for the versioned Study 3 environmental redesign.

Physical benchmarks and operational bands are kept separate from synthetic
continuous-score anchors. This module does not alter legacy configurations.
"""

from study_3_pollutant_dynamics.environment.catastrophes import (FOOTPRINT_EXPANSION_PROBABILITY,
                                                    GEOPHYSICAL_CONDITIONAL_WEIGHTS)
from study_3_pollutant_dynamics.configuration.mitigation_parameters import (MITIGATION_PROJECTS,
                                                             PREVENTION_FRACTION_CAP,
                                                             PROJECT_PURCHASE_FREQUENCY_YEARS)

REGIONS = ("Northeast", "Midwest", "South", "West")
POLLUTANTS = ("PM2.5", "CO2", "Nitrate-N", "Lead")

# (upper Normal, upper Moderate, upper High, upper Critical), in the modeled
# concentration units. These are operational categories, not collapse laws.
SEVERITY_BANDS = {
    "PM2.5": {
        "unit": "ug/m3 annual mean",
        "thresholds": (5.0, 9.0, 15.0, 35.0),
        "classification": "candidate operational bands; WHO/EPA annual benchmarks",
        "source_note": "Annual model value; not a daily standard or three-year design value.",
    },
    "CO2": {
        "unit": "ppm shared atmosphere",
        "thresholds": (350.0, 420.0, 560.0, 840.0),
        "classification": "candidate operational bands; upper bands synthetic",
        "source_note": "One shared global atmospheric concentration.",
    },
    "Nitrate-N": {
        "unit": "mg N/L",
        "thresholds": (1.0, 3.0, 10.0, 30.0),
        "classification": "candidate operational bands; 10 mg N/L is a drinking-water MCL",
        "source_note": "The drinking-water MCL is not a universal aquatic-effects threshold.",
    },
    "Lead": {
        "unit": "mg Pb/kg soil (total concentration proxy)",
        "thresholds": (18.1, 44.5, 200.0, 600.0),
        "classification": "candidate operational bands; site/program benchmarks",
        "source_note": "Apply to total soil concentration, never to mobile lead mass.",
    },
}

# Dimensionless score knots at the four band upper bounds and an explicitly
# synthetic upper-Extreme reference. Scores and final anchors are design
# choices; the initial thresholds themselves remain documented above.
SEVERITY_SCORE_KNOTS = {
    "PM2.5": ((5.0, 0.0), (9.0, 0.20), (15.0, 0.45), (35.0, 0.75), (70.0, 1.0)),
    "CO2": ((350.0, 0.0), (420.0, 0.20), (560.0, 0.45), (840.0, 0.75), (1680.0, 1.0)),
    "Nitrate-N": ((1.0, 0.0), (3.0, 0.20), (10.0, 0.45), (30.0, 0.75), (60.0, 1.0)),
    "Lead": ((18.1, 0.0), (44.5, 0.20), (200.0, 0.45), (600.0, 0.75), (1200.0, 1.0)),
}

SCORE_KNOT_CLASSIFICATION = "synthetic ordinal score anchors; require sensitivity analysis"

# The values below are v2 design candidates, not calibrated or selected
# environmental collapse/economic parameters. Phase 3 must sweep these ranges.
V2_CANDIDATE_PARAMETERS = {
    "regional_aggregation": "noisy_or",
    "regional_aggregation_weights": (1.0, 1.0, 1.0),
    "regional_aggregation_power": 2.0,
    "global_aggregation": "noisy_or",
    # For four regional risks of 0.60 and a 0.65 global threshold, the exact
    # minimum weight is about 0.3846. The rounded 0.40 setting gives a modest
    # margin (combined global risk 0.6664) while a single 0.80 region gives 0.32.
    "global_aggregation_region_weights": (0.40, 0.40, 0.40, 0.40),
    "global_aggregation_power": 2.0,
    "severity_score_knots": SEVERITY_SCORE_KNOTS,
    "regional_critical_threshold": 0.75,
    "global_critical_threshold": 0.65,
    "collapse_base_years": 6,
    "collapse_minimum_years": 1,
    "countdown_shortening_years_per_damage": 1,
    "countdown_hysteresis": 0.02,
    "extreme_accelerates_countdown": False,
    "growth_damage_weights": {"PM2.5": 0.25, "CO2": 0.25, "Nitrate-N": 0.25, "Lead": 0.25},
    "exposure_response_years": {"PM2.5": 0.0, "CO2": 10.0, "Nitrate-N": 0.0, "Lead": 5.0},
    "minimum_development_productivity": 0.25,
    "edi_regression_coefficient": 8.0,
    "edi_regression_threshold": 0.75,
    "sector_investment_share_shift": 0.10,
    "sector_cost_reference": 25.0,
    "sector_cost_curvature": 1.0,
    "sector_growth_contribution_edi_points": {
        "Agriculture": 1.0, "Manufacturing": 1.0, "Energy": 1.0,
        "Technology": 1.0, "Services": 1.0,
    },
    "sector_flow_compression": 0.25,
    "sector_missing_intensity_multipliers": {
        "Nitrate-N": {"Agriculture": 1.0, "Manufacturing": 1.0, "Energy": 1.0, "Technology": 1.0},
        "Lead": {"Agriculture": 1.0, "Technology": 1.0},
    },
    "sector_emission_activity_elasticity": 0.8,
    "mitigation_projects": MITIGATION_PROJECTS,
    "prevention_fraction_cap": PREVENTION_FRACTION_CAP,
    "project_purchase_frequency_years": PROJECT_PURCHASE_FREQUENCY_YEARS,
    "initial_dpi": 0.0,
    "dpi_annual_decay_fraction": 0.05,
    "dpi_investment_tiers": ((5.0, 10.0), (15.0, 30.0)),
    "dpi_saturation_constant": 40.0,
    "hazard_preparedness_effectiveness": {
        "Drought": 0.25, "Flood": 0.45, "Hurricane": 0.45, "Tornado": 0.35,
        "Wildfire": 0.40, "Winter storm": 0.30, "Earthquake": 0.40,
        "Tsunami": 0.35, "Volcanic eruption": 0.20,
    },
    "residual_emissions_fraction": {"PM2.5": 0.25, "CO2": 0.25, "Nitrate-N": 0.25, "Lead": 0.25},
    "catastrophe_probability_per_episode": 0.01,
    "catastrophe_weather_mix_fraction": 0.90,
    "catastrophe_geophysical_type_weights": GEOPHYSICAL_CONDITIONAL_WEIGHTS,
    "catastrophe_region_pseudocount": 0.5,
    "catastrophe_severity_weights": {"low": 0.50, "moderate": 0.35, "high": 0.15},
    "catastrophe_footprint_expansion_probabilities": FOOTPRINT_EXPANSION_PROBABILITY,
    "catastrophe_flow_multiplier_overrides": {},
    "catastrophe_production_disruption": {"low": 0.05, "moderate": 0.15, "high": 0.30},
    "catastrophe_recovery_years": {"low": 1, "moderate": 2, "high": 3},
    "catastrophe_edi_loss": {"low": 1.0, "moderate": 3.0, "high": 6.0},
    "catastrophe_denitrification_multiplier": 0.75,
}

V2_PARAMETER_CLASSIFICATIONS = {
    "severity_thresholds": "empirical/regulatory/contextual anchors used as operational categories",
    "co2_external_emissions_pathways": "synthetic favorable/reference/adverse/extreme pathways; not climate forecasts",
    "severity_score_knots": "synthetic ordinal mapping",
    "risk_aggregation_and_weights": "synthetic design candidates",
    "collapse_thresholds_and_countdowns": "synthetic design candidates",
    "growth_damage_weights_and_regression": "synthetic design candidates; no direct EDI calibration",
    "sector_initial_shares": "derived from 2025 nominal BEA value added through a model crosswalk",
    "sector_emission_intensities": "derived 2017 national proxies with incomplete, mismatched scopes",
    "sector_investment_intensities": "derived 2022 capital expenditure/value-added proxies",
    "sector_growth_contribution_edi_points": "synthetic neutral per-action scenario values; no comparable real sector EDI productivity estimates",
    "sector_missing_intensity_multipliers": "synthetic multipliers on pollutant-specific known-sector medians; missing values remain explicitly flagged",
    "sector_flow_compression": "synthetic intensity-compression sensitivity parameter",
    "sector_investment_share_shift": "synthetic annual sector-mix transition fraction",
    "sector_cost_reference_and_curvature": "synthetic currency scaling and transformation of relative investment proxies",
    "mitigation_projects": "synthetic project cost, delay, persistence, capacity, and effectiveness parameters",
    "prevention_fraction_cap": "synthetic maximum fractional emissions prevention",
    "project_purchase_frequency_years": "synthetic investment cooldown in years",
    "financial_transfer_fraction": "synthetic design parameter",
    "catastrophe_probability_per_episode": "synthetic design requirement, not empirical annual probability",
    "catastrophe_conditional_weights": "mixed: weather record mix plus synthetic geophysical allocation",
    "catastrophe_footprint_expansion_probabilities": "synthetic coarse adjacent-Census-region footprint probabilities",
    "catastrophe_flow_multiplier_overrides": "synthetic hazard-specific regional annual-flow scenario multipliers",
    "catastrophe_effects_and_recovery": "synthetic temporary production disruption, pollutant releases, natural-recovery disruption, and permanent EDI loss",
    "preparedness_decay_and_effectiveness": "synthetic design candidates",
}


"""Reproducible episode-level catastrophe draws for Study 3 v2."""

import math


REGIONS = ("Northeast", "Midwest", "South", "West")
WEATHER_HAZARDS = ("Drought", "Flood", "Hurricane", "Tornado", "Wildfire", "Winter storm")
GEOPHYSICAL_HAZARDS = ("Earthquake", "Tsunami", "Volcanic eruption")
HAZARDS = WEATHER_HAZARDS + GEOPHYSICAL_HAZARDS

# NOAA qualifying unique episode-ID shares for six weather categories only.
# The 90/10 split and equal geophysical allocation are explicit synthetic
# choices; the heterogeneous event catalogs are not one empirical distribution.
WEATHER_CONDITIONAL_WEIGHTS = {
    "Drought": 0.019440, "Flood": 0.352487, "Hurricane": 0.041738,
    "Tornado": 0.133791, "Wildfire": 0.046598, "Winter storm": 0.405946,
}
WEATHER_MIX_FRACTION = 0.90
GEOPHYSICAL_MIX_FRACTION = 0.10
GEOPHYSICAL_CONDITIONAL_WEIGHTS = {hazard: 1 / 3 for hazard in GEOPHYSICAL_HAZARDS}

WEATHER_REGION_COUNTS = {
    "Drought": (0, 21, 46, 1), "Flood": (109, 318, 559, 247),
    "Hurricane": (9, 0, 137, 0), "Tornado": (10, 141, 312, 5),
    "Wildfire": (1, 13, 44, 105), "Winter storm": (159, 590, 359, 312),
}
GEOPHYSICAL_REGION_COUNTS = {
    "Earthquake": (6, 1, 13, 185), "Tsunami": (4, 4, 3, 45),
    "Volcanic eruption": (0, 0, 0, 24),
}

# Census-region adjacency is a coarse spatial convenience, not a physical
# footprint. Expansion probabilities are synthetic and can be set to zero.
REGIONAL_NEIGHBORS = {
    "Northeast": ("Midwest",), "Midwest": ("Northeast", "South", "West"),
    "South": ("Midwest", "West"), "West": ("Midwest", "South"),
}
FOOTPRINT_EXPANSION_PROBABILITY = {
    "Drought": 0.35, "Flood": 0.20, "Hurricane": 0.35, "Tornado": 0.05,
    "Wildfire": 0.15, "Winter storm": 0.20, "Earthquake": 0.10,
    "Tsunami": 0.05, "Volcanic eruption": 0.05,
}
SEVERITY_CLASS_WEIGHTS = {"low": 0.50, "moderate": 0.35, "high": 0.15}

# Qualitative pathways only. Magnitudes and durations require explicit config.
HAZARD_PATHWAYS = {
    "Volcanic eruption": ("PM2.5", "CO2", "economic_disruption", "watershed_disturbance"),
    "Tsunami": ("economic_disruption", "infrastructure", "coastal_contamination"),
    "Tornado": ("economic_disruption", "infrastructure"),
    "Earthquake": ("economic_disruption", "infrastructure", "mitigation_infrastructure", "pollutant_release"),
    "Wildfire": ("PM2.5", "CO2", "carbon_absorption", "nitrate_transport", "economic_disruption"),
    "Flood": ("nitrate_transport", "lead_mobilization", "infrastructure", "economic_disruption"),
    "Drought": ("agriculture", "water_availability", "pollutant_concentration", "economic_disruption"),
    "Hurricane": ("economic_disruption", "infrastructure", "flooding", "pollutant_release"),
    "Winter storm": ("economic_disruption", "energy", "transportation"),
}


def _normalize(values):
    values = [float(value) for value in values]
    if any(not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("Probability weights must be finite and nonnegative")
    total = sum(values)
    if total <= 0:
        raise ValueError("Cannot normalize an empty catastrophe distribution")
    return [value / total for value in values]


def hazard_type_probabilities(weather_mix_fraction=WEATHER_MIX_FRACTION,
                              geophysical_weights=None):
    """Return a nine-type conditional prior, distinct from the 1% episode trigger."""
    weather_mix_fraction = float(weather_mix_fraction)
    if not math.isfinite(weather_mix_fraction) or not 0 <= weather_mix_fraction <= 1:
        raise ValueError("weather_mix_fraction must be in [0, 1]")
    geo_weights = GEOPHYSICAL_CONDITIONAL_WEIGHTS if geophysical_weights is None else geophysical_weights
    if set(geo_weights) != set(GEOPHYSICAL_HAZARDS):
        raise ValueError("Geophysical weights must include earthquake, tsunami, and volcanic eruption")
    weather_total = sum(WEATHER_CONDITIONAL_WEIGHTS.values())
    geo_values = [float(geo_weights[hazard]) for hazard in GEOPHYSICAL_HAZARDS]
    geo_probs = _normalize(geo_values)
    result = {hazard: weather_mix_fraction * WEATHER_CONDITIONAL_WEIGHTS[hazard] / weather_total
              for hazard in WEATHER_HAZARDS}
    result.update({hazard: (1 - weather_mix_fraction) * geo_probs[index]
                   for index, hazard in enumerate(GEOPHYSICAL_HAZARDS)})
    return result


def regional_hazard_probabilities(hazard, pseudocount=0.5):
    """Return smoothed conditional region weights from catalog counts."""
    if hazard not in HAZARDS:
        raise ValueError("Unknown catastrophe type: " + str(hazard))
    pseudocount = float(pseudocount)
    if not math.isfinite(pseudocount) or pseudocount <= 0:
        raise ValueError("pseudocount must be finite and positive")
    counts = WEATHER_REGION_COUNTS.get(hazard, GEOPHYSICAL_REGION_COUNTS.get(hazard))
    return dict(zip(REGIONS, _normalize([float(count) + pseudocount for count in counts])))


def _weighted_choice(rng, values, weights):
    probabilities = _normalize([float(weight) for weight in weights])
    draw = rng.random()
    cumulative = 0.0
    for value, probability in zip(values, probabilities):
        cumulative += probability
        if draw < cumulative:
            return value
    return values[-1]


def draw_episode_catastrophe(rng, episode_steps, probability=0.01, weather_mix_fraction=WEATHER_MIX_FRACTION,
                             pseudocount=0.5, forced_event=None, severity_weights=None,
                             geophysical_weights=None, footprint_expansion_probabilities=None):
    """Draw a single episode event plan, or no event, using a supplied RNG.

    ``forced_event`` may specify ``step``, ``hazard``, ``region``, and
    ``severity`` for deterministic mechanism audits; it bypasses only the
    stochastic trigger and selections, not the configured episode length.
    """
    if type(episode_steps) is not int or episode_steps < 1:
        raise ValueError("episode_steps must be a positive integer")
    probability = float(probability)
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("per-episode probability must be in [0, 1]")
    type_weights = hazard_type_probabilities(weather_mix_fraction, geophysical_weights)
    if not math.isfinite(float(pseudocount)) or float(pseudocount) <= 0:
        raise ValueError("pseudocount must be finite and positive")
    severity_weights = SEVERITY_CLASS_WEIGHTS if severity_weights is None else severity_weights
    if set(severity_weights) != set(SEVERITY_CLASS_WEIGHTS):
        raise ValueError("Severity weights must include low, moderate, and high")
    severity_values = [float(severity_weights[name]) for name in SEVERITY_CLASS_WEIGHTS]
    if any(not math.isfinite(value) or value < 0 for value in severity_values) or sum(severity_values) <= 0:
        raise ValueError("Severity weights must be finite, nonnegative, and not all zero")
    footprint_weights = (FOOTPRINT_EXPANSION_PROBABILITY if footprint_expansion_probabilities is None
                         else footprint_expansion_probabilities)
    if set(footprint_weights) != set(HAZARDS):
        raise ValueError("Footprint probabilities must include all nine hazard types")
    footprint_weights = {hazard: float(value) for hazard, value in footprint_weights.items()}
    if any(not math.isfinite(value) or not 0 <= value <= 1 for value in footprint_weights.values()):
        raise ValueError("Footprint expansion probabilities must be finite and in [0,1]")
    if forced_event is not None:
        hazard = forced_event["hazard"]
        region = forced_event["region"]
        step = forced_event.get("step", 1)
        severity = forced_event.get("severity", "moderate")
        if hazard not in HAZARDS or region not in REGIONS or type(step) is not int or not 1 <= step <= episode_steps:
            raise ValueError("Forced event has an invalid hazard, region, or step")
        if severity not in SEVERITY_CLASS_WEIGHTS:
            raise ValueError("Forced event severity must be low, moderate, or high")
        return {"triggered": True, "step": step, "hazard": hazard, "primary_region": region,
                "regions": (region,), "severity": severity, "pathways": HAZARD_PATHWAYS[hazard],
                "classification": "forced audit event"}

    if rng.random() >= probability:
        return {"triggered": False, "step": None, "hazard": None, "primary_region": None,
                "regions": (), "severity": None, "pathways": (), "classification": "stochastic episode draw"}

    hazard = _weighted_choice(rng, HAZARDS, [type_weights[item] for item in HAZARDS])
    region_weights = regional_hazard_probabilities(hazard, pseudocount)
    region = _weighted_choice(rng, REGIONS, [region_weights[item] for item in REGIONS])
    severity = _weighted_choice(rng, tuple(SEVERITY_CLASS_WEIGHTS), severity_values)
    regions = [region]
    neighbors = REGIONAL_NEIGHBORS[region]
    if neighbors and rng.random() < footprint_weights[hazard]:
        regions.append(rng.choice(neighbors))
    return {"triggered": True, "step": rng.randint(1, episode_steps), "hazard": hazard,
            "primary_region": region, "regions": tuple(regions), "severity": severity,
            "pathways": HAZARD_PATHWAYS[hazard], "classification": "stochastic episode draw"}


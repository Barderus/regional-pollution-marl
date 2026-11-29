"""Separate event disruption and pollutant-flow multipliers for Study 3 v2."""

import math


DEFAULT_FLOW_MULTIPLIERS = {
    "Volcanic eruption": {"PM2.5": 1.5, "CO2": 1.02, "Nitrate-N": 1.0, "Lead": 1.0},
    "Tsunami": {"PM2.5": 1.0, "CO2": 1.0, "Nitrate-N": 1.1, "Lead": 1.1},
    "Tornado": {"PM2.5": 1.0, "CO2": 1.0, "Nitrate-N": 1.0, "Lead": 1.0},
    "Earthquake": {"PM2.5": 1.0, "CO2": 1.0, "Nitrate-N": 1.0, "Lead": 1.05},
    "Wildfire": {"PM2.5": 1.5, "CO2": 1.02, "Nitrate-N": 1.0, "Lead": 1.0},
    "Flood": {"PM2.5": 1.0, "CO2": 1.0, "Nitrate-N": 1.2, "Lead": 1.1},
    "Drought": {"PM2.5": 1.0, "CO2": 1.0, "Nitrate-N": 1.0, "Lead": 1.0},
    "Hurricane": {"PM2.5": 1.0, "CO2": 1.0, "Nitrate-N": 1.2, "Lead": 1.1},
    "Winter storm": {"PM2.5": 1.0, "CO2": 1.0, "Nitrate-N": 1.0, "Lead": 1.0},
}

FLOW_MULTIPLIER_CLASSIFICATION = {
    "Volcanic eruption": "synthetic relative annual-flow pulse; no transferable emissions multiplier",
    "Tsunami": "synthetic regional contamination-flow scenario",
    "Tornado": "no pollutant flow pulse by default; economic/infrastructure shock only",
    "Earthquake": "synthetic regional release scenario",
    "Wildfire": "PM and CO2 pulses are synthetic; nitrate response is separately configurable using watershed evidence",
    "Flood": "synthetic nitrate/lead mobilization proxy; transport pathways remain unresolved",
    "Drought": "no direct mass pulse by default; water-volume effects need a hydrology model",
    "Hurricane": "synthetic flow-pulse scenario; not a national damage coefficient",
    "Winter storm": "no pollutant flow pulse by default; economic/infrastructure shock only",
}
SEVERITY_FLOW_SCALARS = {"low": 0.5, "moderate": 1.0, "high": 1.5}


def new_recovery_state(region_count):
    return [{"years_remaining": 0, "years_total": 0, "initial_loss_fraction": 0.0}
            for _ in range(region_count)]


def apply_event_to_recovery(recovery_state, event, region_names, production_loss_by_severity,
                            recovery_years_by_severity, dpi_values, preparedness_effectiveness,
                            saturation_constant):
    """Set regional disruption memories; impacts are local to the event footprint."""
    next_state = [dict(row) for row in recovery_state]
    if not event or not event.get("triggered"):
        return next_state
    severity = event["severity"]
    if severity not in production_loss_by_severity or severity not in recovery_years_by_severity:
        raise ValueError("Event severity is missing disruption or recovery parameters")
    base_loss = float(production_loss_by_severity[severity])
    duration = recovery_years_by_severity[severity]
    if not 0 <= base_loss < 1 or type(duration) is not int or duration < 1:
        raise ValueError("Event disruption must be in [0,1), and recovery duration a positive integer")

    from study_3_pollutant_dynamics.environment.preparedness import preparedness_reduction
    for region_name in event["regions"]:
        if region_name not in region_names:
            raise ValueError("Event footprint contains an unknown region")
        index = region_names.index(region_name)
        hazard = event["hazard"]
        eta = float(preparedness_effectiveness.get(hazard, 0.0))
        modifier = preparedness_reduction(dpi_values[index], hazard, eta, saturation_constant)
        loss_fraction = base_loss * modifier["remaining_damage_fraction"]
        next_state[index] = {"years_remaining": duration, "years_total": duration,
                             "initial_loss_fraction": loss_fraction}
    return next_state


def current_activity_multipliers(recovery_state):
    """Return activity factors and advance linear recovery by one annual step."""
    factors = []
    next_state = []
    for row in recovery_state:
        remaining = int(row["years_remaining"])
        total = int(row["years_total"])
        loss = float(row["initial_loss_fraction"])
        if remaining <= 0:
            factors.append(1.0)
            next_state.append({"years_remaining": 0, "years_total": 0, "initial_loss_fraction": 0.0})
            continue
        severity_fraction = remaining / max(1, total)
        factors.append(max(0.0, 1 - loss * severity_fraction))
        next_state.append({"years_remaining": remaining - 1, "years_total": total,
                           "initial_loss_fraction": loss})
    return tuple(factors), next_state


def event_flow_multipliers(hazard, pollutant_multiplier_overrides=None, severity="moderate"):
    """Return explicitly synthetic regional annual-flow multipliers by pollutant."""
    if hazard not in DEFAULT_FLOW_MULTIPLIERS:
        raise ValueError("Unknown catastrophe type: " + str(hazard))
    if severity not in SEVERITY_FLOW_SCALARS:
        raise ValueError("Event severity must be low, moderate, or high")
    values = dict(DEFAULT_FLOW_MULTIPLIERS[hazard])
    if pollutant_multiplier_overrides is not None:
        for pollutant, multiplier in pollutant_multiplier_overrides.items():
            if pollutant not in values:
                raise ValueError("Unknown pollutant flow: " + str(pollutant))
            multiplier = float(multiplier)
            if not math.isfinite(multiplier) or multiplier < 0:
                raise ValueError("Pollutant flow multiplier must be finite and nonnegative")
            values[pollutant] = multiplier
    severity_scalar = SEVERITY_FLOW_SCALARS[severity]
    values = {pollutant: max(0.0, 1.0 + (value - 1.0) * severity_scalar)
              for pollutant, value in values.items()}
    return values


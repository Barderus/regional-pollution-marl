"""Disaster Preparedness Index transitions for Study 3 v2."""

import math


def update_dpi(current_dpi, investment_points=0.0, annual_decay_fraction=0.05):
    """Apply proportional annual deterioration and an explicit investment."""
    current_dpi = float(current_dpi)
    investment_points = float(investment_points)
    annual_decay_fraction = float(annual_decay_fraction)
    if not all(math.isfinite(value) for value in (current_dpi, investment_points, annual_decay_fraction)):
        raise ValueError("DPI inputs must be finite")
    if not 0 <= current_dpi <= 100 or investment_points < 0 or not 0 <= annual_decay_fraction <= 1:
        raise ValueError("DPI must be in [0,100], investment nonnegative, and decay in [0,1]")
    return min(100.0, max(0.0, current_dpi * (1 - annual_decay_fraction) + investment_points))


def preparedness_reduction(dpi, hazard, effectiveness, saturation_constant=40.0):
    """Return a fractional event-loss reduction that never removes all damage.

    ``effectiveness`` is a caller-supplied, hazard-specific synthetic or
    evidence-linked parameter and is capped below one.
    """
    dpi = float(dpi)
    effectiveness = float(effectiveness)
    saturation_constant = float(saturation_constant)
    if not all(math.isfinite(value) for value in (dpi, effectiveness, saturation_constant)):
        raise ValueError("Preparedness inputs must be finite")
    if not 0 <= dpi <= 100 or not 0 <= effectiveness < 1 or saturation_constant <= 0:
        raise ValueError("DPI, effectiveness, or saturation constant is outside its valid range")
    fraction = dpi / (dpi + saturation_constant)
    reduction = effectiveness * fraction
    return {"hazard": hazard, "reduction_fraction": reduction,
            "remaining_damage_fraction": 1 - reduction}


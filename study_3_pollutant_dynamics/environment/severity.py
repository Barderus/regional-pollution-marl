"""Unit-specific operational severity labels and continuous scores for Study 3 v2."""

import math

from study_3_pollutant_dynamics.configuration.environment_v2_parameters import SEVERITY_BANDS, SEVERITY_SCORE_KNOTS


_LEVELS = ("Normal", "Moderate", "High", "Critical", "Extreme")


def _validate_value(pollutant, value):
    if pollutant not in SEVERITY_BANDS:
        raise ValueError("Unknown Study 3 pollutant: " + str(pollutant))
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("Severity input must be a numeric concentration")
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError("Severity concentration must be finite and nonnegative")
    return value


def severity_category(pollutant, concentration):
    """Return the five-level operational category for a concentration.

    ``Lead`` expects total soil concentration in mg Pb/kg. PM2.5 expects an
    annual mean in ug/m3. The returned labels are not collapse thresholds.
    """
    value = _validate_value(pollutant, concentration)
    thresholds = SEVERITY_BANDS[pollutant]["thresholds"]
    for index, upper_bound in enumerate(thresholds):
        if value <= upper_bound:
            return _LEVELS[index]
    return _LEVELS[-1]


def _validated_score_knots(pollutant, score_knots=None):
    knots = SEVERITY_SCORE_KNOTS[pollutant] if score_knots is None else tuple(score_knots)
    if len(knots) < 2:
        raise ValueError("At least two score knots are required")
    checked = []
    for knot in knots:
        if not isinstance(knot, (tuple, list)) or len(knot) != 2:
            raise ValueError("Each score knot must be a concentration/score pair")
        concentration, score = float(knot[0]), float(knot[1])
        if not math.isfinite(concentration) or not math.isfinite(score) or concentration < 0 or not 0 <= score <= 1:
            raise ValueError("Score knots must be finite, nonnegative concentrations and scores in [0,1]")
        if checked and (concentration <= checked[-1][0] or score < checked[-1][1]):
            raise ValueError("Score knots must increase in concentration and not decrease in severity")
        checked.append((concentration, score))
    if checked[0][1] != 0 or checked[-1][1] != 1:
        raise ValueError("Normalized severity knots must start at zero and saturate at one")
    return tuple(checked)


def continuous_severity(pollutant, concentration, score_knots=None):
    """Return a dimensionless piecewise-linear score in [0, 1].

    The synthetic upper-Extreme knot saturates the score. Concentrations above
    it remain in the Extreme category and score 1.0.
    """
    value = _validate_value(pollutant, concentration)
    knots = _validated_score_knots(pollutant, score_knots)
    if value <= knots[0][0]:
        return knots[0][1]
    for index in range(1, len(knots)):
        upper_value, upper_score = knots[index]
        if value <= upper_value:
            lower_value, lower_score = knots[index - 1]
            fraction = (value - lower_value) / (upper_value - lower_value)
            return lower_score + fraction * (upper_score - lower_score)
    return knots[-1][1]


def assess_pollutant_severity(pollutant, concentration, score_knots=None):
    """Return concentration metadata, an operational label, and a score."""
    value = _validate_value(pollutant, concentration)
    return {
        "pollutant": pollutant,
        "concentration": value,
        "unit": SEVERITY_BANDS[pollutant]["unit"],
        "category": severity_category(pollutant, value),
        "score": continuous_severity(pollutant, value, score_knots),
        "category_thresholds": SEVERITY_BANDS[pollutant]["thresholds"],
    }


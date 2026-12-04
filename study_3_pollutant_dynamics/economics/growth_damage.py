"""Pollution-related development productivity and EDI regression for Study 3 v2."""

import math

from study_3_pollutant_dynamics.environment.pollution_indices import LOCAL_POLLUTANTS


def update_exposure_memory(current_scores, previous_memory, response_times):
    """Apply annual exponential exposure memory; zero response time is current-only."""
    if set(current_scores) != set(LOCAL_POLLUTANTS + ("CO2",)):
        raise ValueError("Exposure scores must include PM2.5, CO2, Nitrate-N, and Lead")
    memory = {}
    for pollutant in current_scores:
        score = float(current_scores[pollutant])
        prior = float(previous_memory.get(pollutant, score))
        years = float(response_times.get(pollutant, 0.0))
        if not 0 <= score <= 1 or not 0 <= prior <= 1:
            raise ValueError("Severity and memory scores must be in [0, 1]")
        if not math.isfinite(years) or years < 0:
            raise ValueError("Exposure response time must be finite and nonnegative")
        fraction = 1.0 if years == 0 else 1 - math.exp(-1 / years)
        memory[pollutant] = prior + fraction * (score - prior)
    return memory


def calculate_growth_transition(edi, potential_growth, regional_risk, exposure_memory,
                                damage_weights, minimum_productivity=0.25,
                                regression_coefficient=0.0, regression_threshold=0.75,
                                event_edi_loss=0.0):
    """Calculate bounded EDI transition without a separate pollution income haircut.

    ``potential_growth`` and ``event_edi_loss`` are EDI points for this year.
    Damage weights and regression coefficient are synthetic until calibrated.
    """
    values = (edi, potential_growth, regional_risk, minimum_productivity,
              regression_coefficient, regression_threshold, event_edi_loss)
    if any(not math.isfinite(float(value)) for value in values):
        raise ValueError("Growth transition inputs must be finite")
    if not 0 <= edi <= 100:
        raise ValueError("EDI must be in [0, 100]")
    if potential_growth < 0:
        raise ValueError("Potential development growth must be nonnegative")
    if not 0 <= regional_risk <= 1:
        raise ValueError("Regional pollution risk must be in [0, 1]")
    if not 0 < minimum_productivity <= 1:
        raise ValueError("minimum_productivity must be in (0, 1]")
    if regression_coefficient < 0 or not 0 <= regression_threshold <= 1 or event_edi_loss < 0:
        raise ValueError("Regression threshold, coefficient, or event loss is invalid")
    if set(exposure_memory) != set(LOCAL_POLLUTANTS + ("CO2",)):
        raise ValueError("Exposure memory must include all four pollutants")
    if set(damage_weights) != set(LOCAL_POLLUTANTS + ("CO2",)):
        raise ValueError("Damage weights must include all four pollutants")

    exponent = 0.0
    for pollutant, score in exposure_memory.items():
        weight = float(damage_weights[pollutant])
        score = float(score)
        if not math.isfinite(weight) or weight < 0 or not 0 <= score <= 1:
            raise ValueError("Damage weights must be nonnegative and exposure scores in [0, 1]")
        exponent += weight * score

    # Multiple pollutant exposures compound through the summed damage exponent.
    productivity = max(minimum_productivity, math.exp(-exponent))
    regression = regression_coefficient * max(0.0, regional_risk - regression_threshold) ** 2
    growth_after_damage = float(potential_growth) * productivity - regression - event_edi_loss
    next_edi = min(100.0, max(0.0, edi + growth_after_damage))
    return {
        "EDI": next_edi,
        "potential_growth": float(potential_growth),
        "pollution_productivity": productivity,
        "pollution_regression": regression,
        "event_edi_loss": float(event_edi_loss),
        "net_edi_change": next_edi - edi,
    }


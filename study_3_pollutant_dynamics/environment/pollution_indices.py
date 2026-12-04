"""Dimensionless regional/global pollution aggregation candidates for Study 3 v2."""

import math


LOCAL_POLLUTANTS = ("PM2.5", "Nitrate-N", "Lead")
DEFAULT_REGIONAL_WEIGHTS = {pollutant: 1.0 for pollutant in LOCAL_POLLUTANTS}


def _check_score(score):
    score = float(score)
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Pollution severity scores must be finite and in [0, 1]")
    return score


def _normalized_weights(scores, weights):
    if weights is None:
        weights = [1.0] * len(scores)
    if len(weights) != len(scores):
        raise ValueError("One aggregation weight is required per score")
    checked = [float(weight) for weight in weights]
    if any(not math.isfinite(weight) or weight < 0 for weight in checked) or sum(checked) <= 0:
        raise ValueError("Aggregation weights must be finite, nonnegative, and not all zero")
    total = sum(checked)
    return [weight / total for weight in checked]


def aggregate_scores(scores, method="noisy_or", weights=None, power=2.0):
    """Combine dimensionless scores; available candidates support design audits."""
    values = [_check_score(score) for score in scores]
    if not values:
        raise ValueError("At least one score is required")
    raw_weights = [1.0] * len(values) if weights is None else [float(weight) for weight in weights]
    if len(raw_weights) != len(values) or any(not math.isfinite(weight) or weight < 0 for weight in raw_weights):
        raise ValueError("Aggregation weights must be finite, nonnegative, and match the scores")
    normalized_weights = _normalized_weights(values, raw_weights)

    if method == "weighted_additive":
        return sum(weight * value for weight, value in zip(normalized_weights, values))
    if method == "noisy_or":
        # Combine independent score contributions while keeping the result in [0, 1].
        remaining = 1.0
        if any(weight > 1 for weight in raw_weights):
            raise ValueError("Noisy-OR weights must be in [0, 1]")
        for weight, value in zip(raw_weights, values):
            remaining *= 1 - weight * value
        return 1 - remaining
    if method == "maximum":
        return max(values)
    if method == "power_mean":
        power = float(power)
        if not math.isfinite(power) or power < 1:
            raise ValueError("power must be finite and at least 1")
        return sum(weight * (value ** power) for weight, value in zip(normalized_weights, values)) ** (1 / power)
    if method == "geometric_mean":
        if any(value == 0 and weight > 0 for weight, value in zip(normalized_weights, values)):
            return 0.0
        return math.exp(sum(weight * math.log(value) for weight, value in zip(normalized_weights, values) if weight > 0))
    raise ValueError("Unknown pollution aggregation method: " + str(method))


def regional_pollution_risk(scores, method="noisy_or", weights=None, power=2.0):
    """Aggregate local PM2.5, nitrate-N, and total-soil-lead severity scores."""
    if set(scores) != set(LOCAL_POLLUTANTS):
        raise ValueError("Regional scores must contain PM2.5, Nitrate-N, and Lead exactly")
    values = [scores[pollutant] for pollutant in LOCAL_POLLUTANTS]
    if weights is None:
        weights = [DEFAULT_REGIONAL_WEIGHTS[pollutant] for pollutant in LOCAL_POLLUTANTS]
    return aggregate_scores(values, method, weights, power)


def global_pollution_risk(co2_score, regional_scores, method="noisy_or", regional_weights=None, power=2.0):
    """Aggregate shared CO2 once and all four regional risks, including collapsed regions."""
    co2_score = _check_score(co2_score)
    regions = [_check_score(score) for score in regional_scores]
    if len(regions) != 4:
        raise ValueError("Global risk requires one regional score for each of the four regions")
    if regional_weights is None:
        regional_weights = [0.25] * len(regions)
    return aggregate_scores([co2_score] + regions, method, [1.0] + list(regional_weights), power)


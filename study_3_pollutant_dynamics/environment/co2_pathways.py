"""Synthetic external CO2 emissions pathways for Study 3 v2.

These are controlled sensitivity scenarios, not climate forecasts. The observed
initial concentration contains pre-simulation history; only future emissions
are convolved with the retained impulse-response function.
"""

REGIONAL_REFERENCE_TOTAL_GTCO2_YEAR = 4.7851
# Synthetic global/external baseline: eight times the four-region reference
# inventory. It is an explicit outside-region assumption, not an inventory claim.
EXTERNAL_BASELINE_GTCO2_YEAR = 8.0 * REGIONAL_REFERENCE_TOTAL_GTCO2_YEAR
EXTERNAL_PATHWAY_KEYFRAMES = {
    "favorable": ((0, EXTERNAL_BASELINE_GTCO2_YEAR), (40, 0.0), (200, 0.0)),
    "reference": ((0, EXTERNAL_BASELINE_GTCO2_YEAR), (40, 25.0), (100, 10.0), (200, 0.0)),
    "adverse": ((0, EXTERNAL_BASELINE_GTCO2_YEAR), (40, EXTERNAL_BASELINE_GTCO2_YEAR), (100, 25.0), (200, 0.0)),
    "extreme": ((0, EXTERNAL_BASELINE_GTCO2_YEAR), (200, EXTERNAL_BASELINE_GTCO2_YEAR)),
}


def external_emissions_path(condition, years=200):
    """Return annual external emissions for years 1..years, linearly interpolated."""
    if condition not in EXTERNAL_PATHWAY_KEYFRAMES:
        raise ValueError("Unknown synthetic CO2 external condition: " + str(condition))
    if type(years) is not int or years < 1:
        raise ValueError("years must be a positive integer")
    points = EXTERNAL_PATHWAY_KEYFRAMES[condition]
    values = []
    for year in range(1, years + 1):
        left, right = points[0], points[-1]
        for start, end in zip(points, points[1:]):
            if start[0] <= year <= end[0]:
                left, right = start, end
                break
        fraction = min(1.0, max(0.0, (year - left[0]) / (right[0] - left[0])))
        values.append(left[1] + fraction * (right[1] - left[1]))
    return values

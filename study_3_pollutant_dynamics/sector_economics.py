"""Sector mix and clearly scoped evidence proxies for Study 3 v2."""

import math


SECTORS = ("Agriculture", "Manufacturing", "Energy", "Technology", "Services")
REGIONAL_PRIVATE_VALUE_ADDED_2025_MILLION_USD = {
    "Northeast": {"Agriculture": 13218.9, "Manufacturing": 405838.8, "Energy": 106341.4,
                  "Technology": 379666.3, "Services": 4517180.9},
    "Midwest": {"Agriculture": 93481.1, "Manufacturing": 813786.2, "Energy": 130216.4,
                "Technology": 183101.9, "Services": 4051122.4},
    "South": {"Agriculture": 64818.3, "Manufacturing": 1078055.2, "Energy": 467781.3,
              "Technology": 420814.7, "Services": 7671514.6},
    "West": {"Agriculture": 84406.4, "Manufacturing": 632415.9, "Energy": 202065.1,
             "Technology": 782828.3, "Services": 5334075.0},
}

# 2022 capex/value-added ratios. Relative investment proxies only, not costs.
INVESTMENT_INTENSITY = {
    "Agriculture": 0.19402,
    "Manufacturing": 0.11779,
    "Energy": 0.33174,
    "Technology": 0.18364,
    "Services": 0.05731,
}

# 2017 national kg per million 2017 USD value added, each pollutant retaining
# its source's reported scope. None is explicitly unknown, never zero.
SECTOR_EMISSION_INTENSITIES = {
    "Agriculture": {"PM2.5": 4340.9786548, "CO2": 243191.49475365,
                    "Nitrate-N": None, "Lead": None},
    "Manufacturing": {"PM2.5": 124.05136998, "CO2": 425645.99073123,
                      "Nitrate-N": None, "Lead": 0.01284959},
    "Energy": {"PM2.5": 318.88706792, "CO2": 2593227.2704633,
               "Nitrate-N": None, "Lead": 0.01580385},
    "Technology": {"PM2.5": 0.10178134, "CO2": 1447.21652529,
                   "Nitrate-N": None, "Lead": None},
    "Services": {"PM2.5": 28.50597255, "CO2": 64516.75118811,
                 "Nitrate-N": 0.00020328, "Lead": 0.00503644},
}

INTENSITY_METADATA = {
    "source_year": 2017,
    "denominator": "million 2017 current-dollar value added",
    "classification": "derived national proxy with pollutant-specific inventory scopes",
    "nitrate_note": "TRI/DMR compound releases are not nitrate-N and omit diffuse agricultural losses.",
    "lead_note": "Elemental lead only; lead compounds and diffuse legacy sources are separate.",
}


def initial_sector_shares(region):
    """Return 2025 BEA private-value-added mix as relative shares, not growth rates."""
    if region not in REGIONAL_PRIVATE_VALUE_ADDED_2025_MILLION_USD:
        raise ValueError("Unknown Study 3 region: " + str(region))
    values = REGIONAL_PRIVATE_VALUE_ADDED_2025_MILLION_USD[region]
    total = sum(values.values())
    if total <= 0:
        raise ValueError("Regional sector value-added proxy must be positive")
    return {sector: values[sector] / total for sector in SECTORS}


def validate_sector_shares(shares):
    if set(shares) != set(SECTORS):
        raise ValueError("Sector shares must include the five Study 3 sectors")
    checked = {sector: float(shares[sector]) for sector in SECTORS}
    if any(not math.isfinite(value) or value < 0 for value in checked.values()):
        raise ValueError("Sector shares must be finite and nonnegative")
    if not math.isclose(sum(checked.values()), 1.0, rel_tol=0.0, abs_tol=1e-8):
        raise ValueError("Sector shares must sum to one")
    return checked


def invest_in_sector(shares, sector, investment_fraction):
    """Shift sector mix toward one sector; return a new normalized share map."""
    current = validate_sector_shares(shares)
    fraction = float(investment_fraction)
    if sector not in SECTORS:
        raise ValueError("Unknown Study 3 sector: " + str(sector))
    if not math.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError("investment_fraction must be finite and in [0, 1]")
    result = {name: (1 - fraction) * value for name, value in current.items()}
    result[sector] += fraction
    return result


def sector_investment_cost(sector, reference_cost=25.0, reference_intensity=None, curvature=1.0):
    """Calculate an abstract relative cost using capex intensity as a proxy."""
    if sector not in INVESTMENT_INTENSITY:
        raise ValueError("Unknown Study 3 sector: " + str(sector))
    values = (reference_cost, curvature)
    if any(not math.isfinite(float(value)) or float(value) < 0 for value in values):
        raise ValueError("Cost scale and curvature must be finite and nonnegative")
    if reference_intensity is None:
        reference_intensity = INVESTMENT_INTENSITY["Manufacturing"]
    if not math.isfinite(float(reference_intensity)) or reference_intensity <= 0:
        raise ValueError("Reference investment intensity must be positive")
    return float(reference_cost) * (INVESTMENT_INTENSITY[sector] / float(reference_intensity)) ** float(curvature)


def sector_intensity(sector, pollutant, missing_intensity=None):
    """Get a scoped inventory intensity, requiring an explicit proxy for gaps."""
    if sector not in SECTOR_EMISSION_INTENSITIES:
        raise ValueError("Unknown Study 3 sector: " + str(sector))
    if pollutant not in SECTOR_EMISSION_INTENSITIES[sector]:
        raise ValueError("Unknown Study 3 pollutant: " + str(pollutant))
    value = SECTOR_EMISSION_INTENSITIES[sector][pollutant]
    if value is None:
        if missing_intensity is None:
            raise ValueError("No measured proxy for " + sector + "/" + pollutant + "; provide an explicit scenario value")
        value = float(missing_intensity)
    if not math.isfinite(float(value)) or float(value) < 0:
        raise ValueError("Sector emission intensity must be finite and nonnegative")
    return float(value)


def agricultural_nitrate_leaching_kg_n_per_tonne(value):
    """Validate an explicit crop-output leaching scenario (0.6–9 kg N/t)."""
    value = float(value)
    if not math.isfinite(value) or not 0.6 <= value <= 9.0:
        raise ValueError("Agricultural leaching proxy must be in the documented 0.6–9 kg N/t range")
    return value


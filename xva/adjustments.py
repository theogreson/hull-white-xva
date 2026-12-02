"""CVA, DVA and a simplified FVA from discounted exposure profiles.

Assumptions (stated in the README):
- independence between exposure and default (no wrong-way risk),
- flat hazard rates implied by CDS spreads with the credit triangle: lambda = s / (1 - R),
- unilateral CVA and DVA (first-to-default effects ignored),
- FVA as a symmetric funding cost/benefit on discounted exposures, no survival weighting.
"""

import numpy as np

from .exposure import ExposureProfile


def hazard_rate(spread, recovery):
    return spread / (1.0 - recovery)


def default_probabilities(times, spread, recovery):
    """Marginal default probabilities on each grid interval (t_{k-1}, t_k]."""
    survival = np.exp(-hazard_rate(spread, recovery) * np.asarray(times, dtype=float))
    return survival[:-1] - survival[1:]


def _interval_average(profile_values):
    return 0.5 * (profile_values[1:] + profile_values[:-1])


def cva(profile: ExposureProfile, spread, recovery):
    pd = default_probabilities(profile.times, spread, recovery)
    return float((1.0 - recovery) * np.sum(_interval_average(profile.discounted_epe) * pd))


def dva(profile: ExposureProfile, own_spread, own_recovery):
    pd = default_probabilities(profile.times, own_spread, own_recovery)
    return float((1.0 - own_recovery) * np.sum(_interval_average(profile.discounted_ene) * pd))


def fva(profile: ExposureProfile, funding_spread):
    """Funding cost (FCA) minus funding benefit (FBA)."""
    dt = np.diff(profile.times)
    fca = funding_spread * np.sum(_interval_average(profile.discounted_epe) * dt)
    fba = funding_spread * np.sum(_interval_average(profile.discounted_ene) * dt)
    return float(fca - fba), float(fca), float(fba)

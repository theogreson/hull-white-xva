"""End-to-end XVA engine: simulate -> value -> exposures -> adjustments."""

from dataclasses import dataclass, field, replace

import numpy as np

from .adjustments import cva, dva, fva
from .curve import NelsonSiegelCurve
from .exposure import ExposureProfile, exposure_profile
from .hull_white import HullWhite, discount_factors
from .swap import InterestRateSwap, par_rate, swap_values


@dataclass(frozen=True)
class XVAInputs:
    curve: NelsonSiegelCurve = field(default_factory=NelsonSiegelCurve)
    a: float = 0.05
    sigma: float = 0.01
    notional: float = 10_000_000.0
    maturity: float = 10.0
    frequency: int = 2
    payer: bool = True
    fixed_rate: float | None = None  # None -> par rate on the base curve
    counterparty_spread: float = 0.015
    counterparty_recovery: float = 0.40
    own_spread: float = 0.010
    own_recovery: float = 0.40
    funding_spread: float = 0.005
    n_paths: int = 20_000
    steps_per_year: int = 12
    seed: int = 42

    def bumped(self, **changes):
        return replace(self, **changes)


@dataclass
class XVAResult:
    inputs: XVAInputs
    fixed_rate: float
    profile: ExposureProfile
    cva: float
    dva: float
    fva: float
    fca: float
    fba: float

    @property
    def total_adjustment(self):
        """Value adjustment to the risk-free price: -CVA + DVA - FVA."""
        return -self.cva + self.dva - self.fva


def run_xva(inputs: XVAInputs, fixed_rate: float | None = None) -> XVAResult:
    """Run the full engine. Same seed => common random numbers across bumped scenarios."""
    model = HullWhite(a=inputs.a, sigma=inputs.sigma, curve=inputs.curve)
    if fixed_rate is None:
        fixed_rate = inputs.fixed_rate if inputs.fixed_rate is not None else par_rate(inputs.curve, inputs.maturity, inputs.frequency)
    swap = InterestRateSwap(inputs.notional, fixed_rate, inputs.maturity, inputs.frequency, inputs.payer)

    n_steps = int(round(inputs.maturity * inputs.steps_per_year))
    times = np.linspace(0.0, inputs.maturity, n_steps + 1)
    rates = model.simulate(times, inputs.n_paths, seed=inputs.seed)
    values = swap_values(model, swap, times, rates)
    profile = exposure_profile(times, values, discount_factors(times, rates))

    fva_value, fca, fba = fva(profile, inputs.funding_spread)
    return XVAResult(
        inputs=inputs,
        fixed_rate=fixed_rate,
        profile=profile,
        cva=cva(profile, inputs.counterparty_spread, inputs.counterparty_recovery),
        dva=dva(profile, inputs.own_spread, inputs.own_recovery),
        fva=fva_value,
        fca=fca,
        fba=fba,
    )

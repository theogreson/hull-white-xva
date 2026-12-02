"""Vanilla interest rate swap valued path-wise under Hull-White."""

from dataclasses import dataclass

import numpy as np

from .curve import NelsonSiegelCurve
from .hull_white import HullWhite

_TOL = 1e-9


@dataclass(frozen=True)
class InterestRateSwap:
    notional: float
    fixed_rate: float
    maturity: float
    frequency: int = 2  # payments per year (fixed and floating legs)
    payer: bool = True  # True = pay fixed / receive floating

    @property
    def accrual(self):
        return 1.0 / self.frequency

    @property
    def payment_times(self):
        n = int(round(self.maturity * self.frequency))
        return np.arange(1, n + 1) * self.accrual


def par_rate(curve: NelsonSiegelCurve, maturity: float, frequency: int = 2) -> float:
    """Fixed rate that makes the swap worth zero at inception."""
    n = int(round(maturity * frequency))
    pay = np.arange(1, n + 1) / frequency
    annuity = (1.0 / frequency) * curve.discount(pay).sum()
    return float((1.0 - curve.discount(pay[-1])) / annuity)


def _grid_index(times, t):
    k = int(np.argmin(np.abs(times - t)))
    if abs(times[k] - t) > 1e-8:
        raise ValueError(f"Reset date {t} is not on the simulation grid; use a grid containing all payment dates.")
    return k


def swap_values(model: HullWhite, swap: InterestRateSwap, times, rates):
    """Mark-to-market of the swap on every path and grid date (shape: n_paths x n_times).

    Convention: on a payment date the value is taken just after the cash flow is paid.
    Floating coupon fixed at the previous reset T_{i-1}: 1 + tau * L = 1 / P(T_{i-1}, T_i).
    """
    times = np.asarray(times, dtype=float)
    pay = swap.payment_times
    tau = swap.accrual
    values = np.zeros_like(rates)

    for k, t in enumerate(times):
        remaining = pay[pay > t + _TOL]
        if remaining.size == 0:
            continue  # swap has matured
        next_pay = remaining[0]
        reset_time = next_pay - tau
        r_t = rates[:, k]

        p_reset = model.bond_price(reset_time, next_pay, rates[:, _grid_index(times, reset_time)])
        p_next = model.bond_price(t, next_pay, r_t)
        p_end = model.bond_price(t, remaining[-1], r_t)

        floating_leg = swap.notional * (p_next / p_reset - p_end)
        annuity = sum(model.bond_price(t, T, r_t) for T in remaining) * tau
        fixed_leg = swap.notional * swap.fixed_rate * annuity

        value = floating_leg - fixed_leg
        values[:, k] = value if swap.payer else -value
    return values

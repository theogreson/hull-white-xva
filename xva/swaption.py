"""Closed-form European swaption price under Hull-White (Jamshidian's decomposition).

Used as an independent benchmark: just after a payment date t, the discounted expected
exposure E[D(0,t) max(V(t), 0)] of a payer swap is the price of a payer swaption that
expires at t on the remaining swap.
"""

from math import erf, exp, log, sqrt

import numpy as np

from .hull_white import HullWhite
from .swap import InterestRateSwap


def _norm_cdf(x):
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def _critical_rate(model, expiry, pay, coupons, low=-1.0, high=1.0):
    """Short rate at which the remaining fixed leg (with notional) is worth par."""
    for _ in range(100):
        mid = 0.5 * (low + high)
        if np.sum(coupons * model.bond_price(expiry, pay, mid)) > 1.0:
            low = mid  # bond too expensive -> the critical rate is higher
        else:
            high = mid
    return 0.5 * (low + high)


def payer_swaption_price(model: HullWhite, swap: InterestRateSwap, expiry: float) -> float:
    """Price today of the right to enter the remaining payer swap at `expiry`.

    `expiry` must be a payment date of the swap, before maturity. The fixed rate must be positive.
    A payer swaption is a put (strike 1) on the fixed-coupon bond; since bond prices are
    monotonic in r, it splits into a sum of puts on zero-coupon bonds.
    """
    payment_times = swap.payment_times
    if not np.any(np.isclose(payment_times[:-1], expiry)):
        raise ValueError(f"Expiry {expiry} is not a payment date before maturity.")

    pay = payment_times[payment_times > expiry + 1e-9]
    coupons = np.full(len(pay), swap.fixed_rate * swap.accrual)
    coupons[-1] += 1.0
    strikes = model.bond_price(expiry, pay, _critical_rate(model, expiry, pay, coupons))

    p_expiry = float(model.curve.discount(expiry))
    x_std = model.sigma * sqrt((1.0 - exp(-2.0 * model.a * expiry)) / (2.0 * model.a))
    price = 0.0
    for T, coupon, strike in zip(pay, coupons, strikes):
        p_T = float(model.curve.discount(T))
        std = x_std * model.B(expiry, T)
        h = log(p_T / (p_expiry * strike)) / std + 0.5 * std
        price += coupon * (strike * p_expiry * _norm_cdf(std - h) - p_T * _norm_cdf(-h))
    return float(swap.notional * price)

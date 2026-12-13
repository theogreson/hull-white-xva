"""Validation tests: the model must reprice the curve and behave as theory predicts."""

import numpy as np
import pytest

from xva import (
    HullWhite,
    InterestRateSwap,
    NelsonSiegelCurve,
    XVAInputs,
    discount_factors,
    par_rate,
    payer_swaption_price,
    run_xva,
    swap_values,
)
from xva.adjustments import cva

CURVE = NelsonSiegelCurve()
MODEL = HullWhite(a=0.05, sigma=0.01, curve=CURVE)
TIMES = np.linspace(0.0, 10.0, 121)


@pytest.fixture(scope="module")
def rates():
    return MODEL.simulate(TIMES, 20_000, seed=7)


def test_forward_is_derivative_of_log_discount():
    t = np.linspace(0.5, 20, 40)
    h = 1e-5
    numeric = -(np.log(CURVE.discount(t + h)) - np.log(CURVE.discount(t - h))) / (2 * h)
    assert np.allclose(numeric, CURVE.forward(t), atol=1e-7)


def test_bond_formula_reprices_initial_curve():
    r0 = MODEL.alpha(0.0)
    T = np.array([1.0, 5.0, 10.0, 30.0])
    assert np.allclose(MODEL.bond_price(0.0, T, r0), CURVE.discount(T), rtol=1e-12)


def test_monte_carlo_reprices_discount_curve(rates):
    """Martingale test: E[D(0,T)] must match the market discount factor P(0,T)."""
    D = discount_factors(TIMES, rates)
    for k in (12, 60, 120):
        assert D[:, k].mean() == pytest.approx(float(CURVE.discount(TIMES[k])), rel=2e-3)


def test_discounted_bond_is_martingale(rates):
    """E[D(0,t) P(t,T)] = P(0,T): checks the analytic bond price against the simulation."""
    D = discount_factors(TIMES, rates)
    k, T = 60, 10.0
    mc = (D[:, k] * MODEL.bond_price(TIMES[k], T, rates[:, k])).mean()
    assert mc == pytest.approx(float(CURVE.discount(T)), rel=2e-3)


def test_par_swap_is_worth_zero_at_inception(rates):
    swap = InterestRateSwap(10_000_000, par_rate(CURVE, 10.0), 10.0)
    values = swap_values(MODEL, swap, TIMES, rates)
    assert np.allclose(values[:, 0], 0.0, atol=1e-6)
    assert np.allclose(values[:, -1], 0.0)  # matured


def test_discounted_swap_value_is_martingale(rates):
    """E[D(0,t) V(t)] + PV of cash flows already paid must equal V(0) = 0 for a par swap."""
    swap = InterestRateSwap(10_000_000, par_rate(CURVE, 10.0), 10.0)
    values = swap_values(MODEL, swap, TIMES, rates)
    D = discount_factors(TIMES, rates)
    k = 30  # t = 2.5y, before any coupon at 3.0y
    paid = 0.0
    for T in swap.payment_times[swap.payment_times <= TIMES[k] + 1e-9]:
        idx = int(np.argmin(np.abs(TIMES - T)))
        r_reset = rates[:, int(np.argmin(np.abs(TIMES - (T - swap.accrual))))]
        float_cf = swap.notional * (1 / MODEL.bond_price(T - swap.accrual, T, r_reset) - 1)
        fixed_cf = swap.notional * swap.fixed_rate * swap.accrual
        paid += (D[:, idx] * (float_cf - fixed_cf)).mean()
    total = (D[:, k] * values[:, k]).mean() + paid
    assert abs(total) < 2.5e-4 * swap.notional  # about 5 Monte-Carlo standard deviations


def test_discounted_exposure_matches_swaption_prices():
    """Just after each payment date, the discounted EPE is a payer swaption price (closed form)."""
    inputs = XVAInputs()
    res = run_xva(inputs)
    model = HullWhite(a=inputs.a, sigma=inputs.sigma, curve=inputs.curve)
    swap = InterestRateSwap(inputs.notional, res.fixed_rate, inputs.maturity, inputs.frequency)
    for t in swap.payment_times[:-1]:
        k = int(np.argmin(np.abs(res.profile.times - t)))
        assert res.profile.discounted_epe[k] == pytest.approx(payer_swaption_price(model, swap, t), rel=0.03)


def test_cva_is_zero_without_default_risk():
    res = run_xva(XVAInputs(n_paths=2_000, counterparty_spread=0.0))
    assert res.cva == pytest.approx(0.0, abs=1e-9)


def test_cva_increases_with_credit_spread():
    res = run_xva(XVAInputs(n_paths=4_000))
    values = [cva(res.profile, s, 0.4) for s in (0.005, 0.01, 0.02, 0.04)]
    assert all(np.diff(values) > 0)


def test_cva_increases_with_volatility():
    low = run_xva(XVAInputs(n_paths=4_000, sigma=0.005)).cva
    high = run_xva(XVAInputs(n_paths=4_000, sigma=0.015)).cva
    assert high > low > 0


def test_payer_swap_cva_increases_when_rates_rise():
    base = XVAInputs(n_paths=4_000)
    fixed = par_rate(base.curve, base.maturity)
    up = run_xva(base.bumped(curve=base.curve.shifted(0.005)), fixed_rate=fixed).cva
    down = run_xva(base.bumped(curve=base.curve.shifted(-0.005)), fixed_rate=fixed).cva
    assert up > down

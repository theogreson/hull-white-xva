<h1 align="center">Hull-White Monte-Carlo XVA Engine</h1>

<p align="center">
  <b>What does it cost a bank if its counterparty defaults?</b><br>
  20,000 simulated interest rate scenarios, turned into exposures, CVA, DVA and FVA.
</p>

<p align="center">
  <img src="results/exposure_animation.gif" width="540" alt="Animation: 20,000 simulated values of a 10-year interest rate swap, with the expected exposure and the 95% PFE. CVA is about 33,000 euros, and exposures are within 2% of exact swaption prices.">
</p>

<p align="center">
  <a href="#what-it-does">What it does</a> ·
  <a href="#results">Results</a> ·
  <a href="#validation">Validation</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#assumptions-and-limits">Limits</a>
</p>

This Python engine computes **counterparty credit risk exposures** and **valuation adjustments (CVA, DVA, FVA)** for an interest rate swap. Rates follow a **one-factor Hull-White model** fitted to the initial yield curve. It also measures how CVA reacts to rate volatility, credit spreads, rate levels and mean reversion.

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q       # 11 tests
python run_analysis.py    # results/ : charts + sensitivities.csv
```

## What it does

1. **Yield curve**: Nelson-Siegel zero curve with an analytic instantaneous forward `f(0,t)`.
2. **Rate simulation**: Hull-White 1F, `dr = (θ(t) − a·r) dt + σ dW`.
   - Exact simulation of the Ornstein-Uhlenbeck factor `x(t) = r(t) − α(t)` (no Euler discretisation error).
   - `α(t)` fits the model exactly to the initial curve.
   - Antithetic variates for variance reduction.
3. **Swap valuation on each path**: analytic Hull-White zero-coupon bond prices `P(t,T) = A(t,T)·e^{−B(t,T)·r(t)}`; the floating coupon is fixed at each reset date along the path.
4. **Exposures**: EE, ENE, PFE 95%, and discounted EPE/ENE using the path-wise stochastic discount factor `D(0,t) = exp(−∫r ds)`.
5. **Adjustments**:
   - `CVA = (1 − R) · Σ E[D(0,t) · V⁺(t)] · PD(t_{k−1}, t_k)`
   - `DVA`: same formula with negative exposure and the bank's own default probability.
   - `FVA = FCA − FBA`: funding spread applied to the discounted positive and negative exposures.
   - Default probabilities from CDS spreads with the credit triangle `λ = s / (1 − R)`.
6. **Sensitivities**: finite differences with common random numbers (same seed), so bumps are not drowned in Monte-Carlo noise.

## Results

10Y payer swap, notional €10M, a = 5%, σ = 100 bp, counterparty spread 150 bp, R = 40%. Amounts in euros.

![Exposure profile](results/exposure_profile.png)

| Metric | Value |
|---|---|
| Par fixed rate | 3.00% |
| Peak EE | 419,792 |
| Peak PFE 95% | 1,547,797 |
| **CVA** | **32,849** |
| DVA (own spread 100 bp) | 19,435 |
| FVA (funding spread 50 bp) | 1,714 |

These figures use one fixed seed. Over 30 seeds, the CVA averages 33,080 with a standard deviation of about 100, so read it as **about 33,000**.

**CVA sensitivities (per 1 bp):** Vega 305 · CS01 197 · IR01 291

| Scenario | CVA | Δ CVA |
|---|---|---|
| σ = 50 bp | 17,649 | −15,200 |
| σ = 150 bp | 48,106 | +15,257 |
| σ = 200 bp | 63,378 | +30,529 |
| Rates −50 bp | 20,868 | −11,981 |
| Rates +50 bp | 49,824 | +16,975 |
| Mean reversion 2% | 37,339 | +4,490 |
| Mean reversion 10% | 26,953 | −5,896 |
| Spread 100 bp | 22,666 | −10,183 |
| Spread 300 bp | 59,384 | +26,535 |

### How to read these results

- **Volatility and rate level** have similar effects on CVA here (305 and 291 per 1 bp), ahead of the credit spread (197).
- **Volatility**: CVA is almost linear in σ, because exposure (an option-like payoff `max(V, 0)`) grows with the dispersion of future rates.
- **Rates**: for a *payer* swap, higher rates push the trade into the money, so exposure and CVA rise (IR01 > 0).
- **Credit spread**: CVA rises with the spread but slightly less than linearly (survival effect).
- **Mean reversion**: stronger mean reversion dampens long-term rate dispersion, so it lowers exposure and CVA.

<p float="left">
  <img src="results/cva_vs_volatility.png" width="45%" />
  <img src="results/cva_vs_credit_spread.png" width="45%" />
</p>

## Validation

The engine is checked against no-arbitrage identities, not just "it runs":

- The analytic bond formula reprices the initial curve: `P(0,T)`.
- **Martingale test**: `E[D(0,T)] = P(0,T)` from the simulation (within 0.2%).
- `E[D(0,t)·P(t,T)] = P(0,T)` checks the bond formula against the simulated paths.
- The par swap is worth zero at inception, and the discounted swap value plus discounted past cash flows is a martingale.
- **Closed-form benchmark**: just after each payment date, the discounted expected exposure is the price of a payer swaption on the remaining swap. The simulation matches the analytic Hull-White price (Jamshidian decomposition) within 2% at all 19 dates.
- CVA = 0 without default risk, and it increases with spread, volatility and (for a payer swap) rate level.

All checks are in `tests/`.

## Assumptions and limits

- No wrong-way risk: exposure and default are independent.
- Unilateral CVA/DVA: first-to-default effects are ignored.
- No collateral (CSA), netting set of one trade.
- Hull-White parameters are set by hand, not calibrated to swaptions.
- FVA is a simplified symmetric funding adjustment.

## Next steps

- Calibrate a and σ to an ATM swaption volatility matrix.
- Add collateral (margin period of risk) and netting sets.
- Add wrong-way risk (correlated rates and hazard rate).
- Regulatory capital: **SA-CVA / BA-CVA under FRTB-CVA (Basel III)**, using these CVA sensitivities as delta and vega inputs.
- Extend the model to two factors (G2++) or HJM.

## Project structure

```
xva/
  curve.py        Nelson-Siegel curve: P(0,t), f(0,t), parallel shifts
  hull_white.py   Hull-White 1F: exact simulation, bond prices, discount factors
  swap.py         IRS definition, par rate, path-wise valuation
  swaption.py     Closed-form payer swaption price (benchmark for exposures)
  exposure.py     EE, ENE, PFE, discounted exposures
  adjustments.py  CVA, DVA, FVA
  engine.py       End-to-end pipeline with bumpable inputs
run_analysis.py   Base case, scenarios, sensitivities, charts
tests/            Validation tests
```

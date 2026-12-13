"""Run the XVA engine on a 10Y payer swap and produce exposures, XVA and sensitivity analysis.

Usage:  python run_analysis.py
Outputs are written to ./results
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from xva import XVAInputs, run_xva  # noqa: E402
from xva.adjustments import cva  # noqa: E402

RESULTS = Path(__file__).parent / "results"
BP = 1e-4
N_SEEDS = 30  # independent runs used to estimate the Monte-Carlo error on CVA


def fmt(x):
    return f"{x:,.0f}"


def main():
    RESULTS.mkdir(exist_ok=True)
    base_inputs = XVAInputs()
    base = run_xva(base_inputs)
    fixed = base.fixed_rate  # the trade is struck at par on the base curve and then kept fixed
    prof = base.profile

    # ------------------------------------------------------------------ base case
    print("=== Base case: 10Y payer IRS, notional 10M, Hull-White a=5%, sigma=1% ===")
    print(f"Fixed (par) rate        : {fixed:.4%}")
    print(f"Peak EE                 : {fmt(prof.ee.max())}")
    print(f"Peak PFE (95%)          : {fmt(prof.peak_pfe)}")
    print(f"CVA                     : {fmt(base.cva)}")
    print(f"DVA                     : {fmt(base.dva)}")
    print(f"FVA (FCA - FBA)         : {fmt(base.fva)}  (FCA {fmt(base.fca)}, FBA {fmt(base.fba)})")
    print(f"Total adjustment        : {fmt(base.total_adjustment)}  (-CVA + DVA - FVA)")

    seed_cva = [run_xva(base_inputs.bumped(seed=s), fixed_rate=fixed).cva for s in range(N_SEEDS)]
    print(f"CVA over {N_SEEDS} seeds       : mean {fmt(np.mean(seed_cva))}, std {fmt(np.std(seed_cva, ddof=1))}")

    # ------------------------------------------------------------------ exposure profile plot
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(prof.times, prof.ee / 1e3, label="EE (expected exposure)")
    ax.plot(prof.times, prof.pfe / 1e3, label="PFE 95%")
    ax.plot(prof.times, -prof.ene / 1e3, label="ENE (expected negative exposure)", linestyle="--")
    ax.set_xlabel("Time (years)")
    ax.set_ylabel("Exposure (thousands)")
    ax.set_title("10Y payer swap - exposure profile (Hull-White Monte-Carlo)")
    ax.axhline(0, color="grey", linewidth=0.8)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "exposure_profile.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------ sensitivities
    rows = []

    def add(name, bumped_result):
        rows.append(
            {
                "scenario": name,
                "cva": round(bumped_result.cva, 2),
                "delta_cva": round(bumped_result.cva - base.cva, 2),
                "dva": round(bumped_result.dva, 2),
                "fva": round(bumped_result.fva, 2),
                "peak_pfe": round(bumped_result.profile.peak_pfe, 2),
            }
        )

    add("base", base)

    # Volatility ladder (re-simulation, common random numbers)
    vols = [0.005, 0.0075, 0.01, 0.0125, 0.015, 0.02]
    vol_cva = []
    for s in vols:
        res = base if s == base_inputs.sigma else run_xva(base_inputs.bumped(sigma=s), fixed_rate=fixed)
        vol_cva.append(res.cva)
        if s != base_inputs.sigma:
            add(f"sigma = {s * 1e4:.0f} bp", res)

    # Parallel rate shifts with the fixed rate frozen (the trade moves in/out of the money)
    for shift_bp in (-50, +50):
        res = run_xva(base_inputs.bumped(curve=base_inputs.curve.shifted(shift_bp * BP)), fixed_rate=fixed)
        add(f"rates {shift_bp:+d} bp", res)

    # Mean reversion
    for a in (0.02, 0.10):
        add(f"mean reversion a = {a:.0%}", run_xva(base_inputs.bumped(a=a), fixed_rate=fixed))

    # Credit spread ladder: exposures do not depend on the spread -> reuse the base profile
    spreads = np.arange(50, 401, 25) * BP
    spread_cva = [cva(prof, s, base_inputs.counterparty_recovery) for s in spreads]
    for s in (0.010, 0.030):
        rows.append(
            {
                "scenario": f"counterparty spread = {s * 1e4:.0f} bp",
                "cva": round(cva(prof, s, base_inputs.counterparty_recovery), 2),
                "delta_cva": round(cva(prof, s, base_inputs.counterparty_recovery) - base.cva, 2),
                "dva": round(base.dva, 2),
                "fva": round(base.fva, 2),
                "peak_pfe": round(prof.peak_pfe, 2),
            }
        )

    # Finite-difference sensitivities (central differences)
    h_vol = 10 * BP
    up = run_xva(base_inputs.bumped(sigma=base_inputs.sigma + h_vol), fixed_rate=fixed).cva
    dn = run_xva(base_inputs.bumped(sigma=base_inputs.sigma - h_vol), fixed_rate=fixed).cva
    vega_per_bp = (up - dn) / (2 * h_vol / BP)

    h_cs = 10 * BP
    cs01 = (cva(prof, base_inputs.counterparty_spread + h_cs, base_inputs.counterparty_recovery)
            - cva(prof, base_inputs.counterparty_spread - h_cs, base_inputs.counterparty_recovery)) / 20

    h_ir = 10 * BP
    up = run_xva(base_inputs.bumped(curve=base_inputs.curve.shifted(h_ir)), fixed_rate=fixed).cva
    dn = run_xva(base_inputs.bumped(curve=base_inputs.curve.shifted(-h_ir)), fixed_rate=fixed).cva
    ir01 = (up - dn) / 20

    print("\n=== CVA sensitivities (per 1 bp) ===")
    print(f"Vega (sigma +1bp)        : {fmt(vega_per_bp)}")
    print(f"CS01 (spread +1bp)       : {fmt(cs01)}")
    print(f"IR01 (parallel rates +1bp): {fmt(ir01)}")

    with open(RESULTS / "sensitivities.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\n=== Scenario table ===")
    for r in rows:
        print(f"{r['scenario']:<32} CVA {fmt(r['cva']):>10}   dCVA {fmt(r['delta_cva']):>10}")

    # ------------------------------------------------------------------ sensitivity plots
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(np.array(vols) * 1e4, np.array(vol_cva) / 1e3, marker="o")
    ax.set_xlabel("Hull-White volatility sigma (bp)")
    ax.set_ylabel("CVA (thousands)")
    ax.set_title("CVA sensitivity to rate volatility")
    fig.tight_layout()
    fig.savefig(RESULTS / "cva_vs_volatility.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(spreads / BP, np.array(spread_cva) / 1e3, marker="o")
    ax.set_xlabel("Counterparty CDS spread (bp)")
    ax.set_ylabel("CVA (thousands)")
    ax.set_title("CVA sensitivity to credit spread")
    fig.tight_layout()
    fig.savefig(RESULTS / "cva_vs_credit_spread.png", dpi=150)
    plt.close(fig)

    print(f"\nResults written to {RESULTS}")


if __name__ == "__main__":
    main()

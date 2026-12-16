"""Valuation and hedging scenario for a stylised bond portfolio.

Values five instrument types on a common curve, reprices a three-bond
portfolio under parallel shocks (exact vs duration/convexity
approximations), and evaluates a DV01 hedge using a 10-year benchmark bond.

Outputs are written to ``results/``:
    summary.json                 all numerical outputs
    price_yield_curves.png       price vs yield for each instrument type
    hedged_vs_unhedged_pnl.png   scenario P&L with and without the hedge

Run from the repository root:
    python scripts/hedging_scenario.py
"""

from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fixed_income import (  # noqa: E402
    FixedCouponBond,
    FloatingRateBond,
    InterpolatedCurve,
    InverseFloater,
    Portfolio,
    Position,
    ZeroCouponBond,
    hedge_effectiveness,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")

# Stylised upward-sloping curve used throughout the scenario. These are
# illustrative levels, not a snapshot of any particular trading day.
CURVE = InterpolatedCurve(
    tenors=[0.25, 1, 2, 5, 10, 30],
    rates=[0.043, 0.041, 0.039, 0.040, 0.043, 0.046],
)


def instrument_table() -> list[dict]:
    """Valuation and risk figures for one unit of each instrument type."""
    instruments = [
        FixedCouponBond(face=100.0, coupon_rate=0.04, maturity=10.0, freq=2),
        ZeroCouponBond(face=100.0, maturity=10.0),
        FloatingRateBond(face=100.0, maturity=10.0, freq=2, spread=0.0),
        FloatingRateBond(face=100.0, maturity=10.0, freq=2, spread=0.005),
        InverseFloater(face=100.0, maturity=10.0, fixed_leg=0.12, leverage=2.0, freq=2),
    ]
    labels = [
        "Fixed coupon 4% 10y",
        "Zero coupon 10y",
        "Floater 10y (flat)",
        "Floater 10y (+50bp)",
        "Inverse floater 10y (2x)",
    ]
    rows = []
    for label, bond in zip(labels, instruments):
        row = bond.summary(CURVE)
        row["label"] = label
        rows.append(row)
    return rows


def plot_price_yield(path: str) -> None:
    """Price sensitivity to parallel curve shifts for each instrument."""
    instruments = {
        "Fixed coupon 4% 10y": FixedCouponBond(100.0, 0.04, 10.0, freq=2),
        "Zero coupon 10y": ZeroCouponBond(100.0, 10.0),
        "Floater 10y": FloatingRateBond(100.0, 10.0, freq=2),
        "Inverse floater 10y (2x)": InverseFloater(100.0, 10.0, 0.12, leverage=2.0, freq=2),
    }
    shifts_bp = np.arange(-200, 201, 10)
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, bond in instruments.items():
        prices = [bond.price(CURVE.shifted(s * 1e-4)) for s in shifts_bp]
        ax.plot(shifts_bp, prices, label=label, linewidth=1.8)
    ax.set_xlabel("Parallel curve shift (bp)")
    ax.set_ylabel("Price (per 100 face)")
    ax.set_title("Instrument price sensitivity to parallel rate shifts")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    fig.savefig(path.replace(".png", ".svg"), dpi=150)
    plt.close(fig)


def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)

    instruments = instrument_table()

    portfolio = Portfolio(
        [
            Position(FixedCouponBond(1_000_000, 0.035, 3.0), 1.0),
            Position(FixedCouponBond(1_000_000, 0.040, 7.0), 1.0),
            Position(FixedCouponBond(1_000_000, 0.045, 15.0), 1.0),
        ]
    )
    hedge_bond = FixedCouponBond(1_000_000, 0.043, 10.0)

    shocks = portfolio.shock_table(CURVE, shifts_bp=[-200, -100, -50, 50, 100, 200])
    hedge = hedge_effectiveness(portfolio, hedge_bond, CURVE)

    summary = {
        "curve_tenors_years": CURVE.tenors.tolist(),
        "curve_zero_rates": CURVE.rates.tolist(),
        "instruments_per_100_face": instruments,
        "portfolio": {
            "value": portfolio.value(CURVE),
            "modified_duration": portfolio.modified_duration(CURVE),
            "dv01": portfolio.dv01(CURVE),
            "shock_table": shocks,
        },
        "hedge": hedge,
    }
    with open(os.path.join(RESULTS_DIR, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)

    plot_price_yield(os.path.join(RESULTS_DIR, "price_yield_curves.png"))

    shifts = [r["shift_bp"] for r in hedge["scenario_pnl"]]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(shifts, [r["unhedged_pnl"] for r in hedge["scenario_pnl"]],
            marker="o", label="Unhedged", linewidth=1.8)
    ax.plot(shifts, [r["hedged_pnl"] for r in hedge["scenario_pnl"]],
            marker="s", label="DV01-hedged (10y benchmark)", linewidth=1.8)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xlabel("Parallel curve shift (bp)")
    ax.set_ylabel("Portfolio P&L (currency units)")
    ax.set_title("Hedge effectiveness under parallel rate shocks")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "hedged_vs_unhedged_pnl.png"), dpi=150)
    fig.savefig(os.path.join(RESULTS_DIR, "hedged_vs_unhedged_pnl.svg"), dpi=150)
    plt.close(fig)

    print("Instrument table (per 100 face):")
    for row in instruments:
        print(
            f"  {row['label']:<28s} price={row['price']:8.3f}  "
            f"MacDur={row['macaulay_duration']:6.3f}  "
            f"ModDur={row['modified_duration']:7.3f}  "
            f"DV01={row['dv01']:.4f}  convexity={row['convexity']:8.2f}"
        )
    print(
        f"\nPortfolio value={portfolio.value(CURVE):,.0f}  "
        f"modified duration={portfolio.modified_duration(CURVE):.3f}  "
        f"DV01={portfolio.dv01(CURVE):,.0f}"
    )
    print(f"Hedge: short {-hedge['hedge_quantity']:.4f} units of 10y benchmark "
          f"(face 1,000,000 each); residual DV01={hedge['hedged_dv01']:.2f}")
    print("\nScenario P&L:")
    for row in hedge["scenario_pnl"]:
        print(
            f"  {row['shift_bp']:+6.0f}bp  unhedged={row['unhedged_pnl']:>12,.0f}  "
            f"hedged={row['hedged_pnl']:>12,.0f}"
        )
    print(f"\nWrote results to {os.path.normpath(RESULTS_DIR)}/")


if __name__ == "__main__":
    main()

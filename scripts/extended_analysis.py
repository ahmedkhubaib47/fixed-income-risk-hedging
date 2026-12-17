"""Extended fixed-income analysis on a real Treasury curve.

Pipeline
--------
1. Load Treasury constant-maturity par yields (cached FRED snapshot in
   ``data/``; see ``scripts/fetch_fred_curve.py`` to refresh) and
   bootstrap a zero curve.
2. Reprice the standard instrument set on the real curve and compare
   with the stylised curve used by ``scripts/hedging_scenario.py``.
3. Effective convexity and key-rate duration/DV01 profiles.
4. Redington immunization of a single-payment liability with a barbell,
   tested under parallel shifts and curve twists.
5. Callable bond pricing on a BDT-style binomial tree calibrated to the
   real curve (stated volatility assumption), including vol sensitivity
   and price compression as yields fall.
6. Floater / inverse-floater / fixed-bond P&L across stated twist
   scenarios (table + heatmap).
7. DV01 hedge vs key-rate hedge residuals under the same twists.

Outputs in ``results/``: ``extended_summary.json``, ``summary.md`` and
PNG+SVG figures.  Every number written is computed in this run; the
data provenance block records exactly which market snapshot (or, if
FRED was unreachable and no cache existed, which labelled fallback)
the curve came from.

Run from the repository root:
    python scripts/extended_analysis.py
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
    CallableBond,
    FixedCouponBond,
    FloatingRateBond,
    InterpolatedCurve,
    InverseFloater,
    Liability,
    Portfolio,
    Position,
    ShortRateTree,
    ZeroCouponBond,
    bootstrap_zero_curve,
    effective_convexity,
    effective_duration,
    hedge_residuals_under_twists,
    immunizing_portfolio,
    instrument_scenario_pnl,
    key_rate_durations,
    load_treasury_yields,
    surplus_under_shifts,
)
from fixed_income.scenarios import SCENARIO_NODE_TENORS, TWIST_SCENARIOS_BP  # noqa: E402

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")

# Stylised curve from scripts/hedging_scenario.py, for comparison only.
STYLISED_CURVE = InterpolatedCurve(
    tenors=[0.25, 1, 2, 5, 10, 30],
    rates=[0.043, 0.041, 0.039, 0.040, 0.043, 0.046],
)

INSTRUMENTS = {
    "Fixed coupon 4% 10y": FixedCouponBond(100.0, 0.04, 10.0, freq=2),
    "Zero coupon 10y": ZeroCouponBond(100.0, 10.0),
    "Floater 10y (flat)": FloatingRateBond(100.0, 10.0, freq=2, spread=0.0),
    "Floater 10y (+50bp)": FloatingRateBond(100.0, 10.0, freq=2, spread=0.005),
    "Inverse floater 10y (2x)": InverseFloater(
        100.0, 10.0, fixed_leg=0.12, leverage=2.0, freq=2
    ),
}

PORTFOLIO = Portfolio(
    [
        Position(FixedCouponBond(1_000_000, 0.035, 3.0), 1.0),
        Position(FixedCouponBond(1_000_000, 0.040, 7.0), 1.0),
        Position(FixedCouponBond(1_000_000, 0.045, 15.0), 1.0),
    ]
)


def save_figure(fig, stem: str) -> None:
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(RESULTS_DIR, f"{stem}.{ext}"), dpi=150)
    plt.close(fig)


def instrument_rows(curve) -> list[dict]:
    rows = []
    for label, bond in INSTRUMENTS.items():
        row = bond.summary(curve)
        row["label"] = label
        row["effective_duration_25bp"] = effective_duration(bond.price, curve)
        row["effective_convexity_25bp"] = effective_convexity(bond.price, curve)
        rows.append(row)
    return rows


def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Real curve: FRED par yields -> bootstrapped zero curve
    # ------------------------------------------------------------------
    snapshot = load_treasury_yields()
    curve, bootstrap_diag = bootstrap_zero_curve(
        snapshot.tenors, snapshot.par_yields
    )
    curve_label = (
        "FALLBACK illustrative yields (not market data)"
        if snapshot.is_fallback
        else f"FRED Treasury par yields, {snapshot.observation_date}"
    )
    print(f"Curve: {curve_label}")
    for row in bootstrap_diag:
        print(
            f"  {row['tenor_years']:5.2f}y  par {row['par_yield'] * 100:6.3f}%  "
            f"zero {row['zero_rate'] * 100:6.3f}%  "
            f"repricing error {row['par_bond_repricing_error']:.2e}"
        )

    fig, ax = plt.subplots(figsize=(8, 5))
    tenors = np.array(snapshot.tenors)
    ax.plot(tenors, np.array(snapshot.par_yields) * 100, "o-",
            label="Par yields (FRED CMT)", linewidth=1.8)
    ax.plot(tenors, curve.rates * 100, "s-",
            label="Bootstrapped zero rates", linewidth=1.8)
    ax.plot(STYLISED_CURVE.tenors, STYLISED_CURVE.rates * 100, "--",
            label="Stylised curve (comparison)", linewidth=1.4)
    ax.set_xscale("log")
    ax.set_xticks(tenors)
    ax.set_xticklabels([f"{t:g}y" for t in tenors])
    ax.set_xlabel("Tenor")
    ax.set_ylabel("Yield / zero rate (%)")
    ax.set_title(f"Treasury par curve and bootstrapped zero curve\n{curve_label}")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, "treasury_par_and_zero_curve")

    # ------------------------------------------------------------------
    # 2. Instruments on real vs stylised curve
    # ------------------------------------------------------------------
    real_rows = instrument_rows(curve)
    stylised_rows = instrument_rows(STYLISED_CURVE)
    comparison = []
    for real, stylised in zip(real_rows, stylised_rows):
        comparison.append(
            {
                "label": real["label"],
                "real_curve": real,
                "stylised_curve": stylised,
                "price_difference": real["price"] - stylised["price"],
                "modified_duration_difference": (
                    real["modified_duration"] - stylised["modified_duration"]
                ),
            }
        )
        print(
            f"{real['label']:<26s} real price {real['price']:8.3f} "
            f"modDur {real['modified_duration']:7.3f} conv {real['convexity']:8.2f} | "
            f"stylised price {stylised['price']:8.3f} "
            f"modDur {stylised['modified_duration']:7.3f}"
        )

    # ------------------------------------------------------------------
    # 3. Key-rate profiles: portfolio and inverse floater
    # ------------------------------------------------------------------
    inverse = INSTRUMENTS["Inverse floater 10y (2x)"]
    fixed10 = INSTRUMENTS["Fixed coupon 4% 10y"]
    key_rates = {
        "portfolio": key_rate_durations(PORTFOLIO.value, curve),
        "inverse_floater_10y": key_rate_durations(inverse.price, curve),
        "fixed_coupon_10y": key_rate_durations(fixed10.price, curve),
    }
    key_rate_checks = {
        "portfolio_sum_key_rate_duration": sum(
            r["key_rate_duration"] for r in key_rates["portfolio"]
        ),
        "portfolio_modified_duration": PORTFOLIO.modified_duration(curve),
        "inverse_sum_key_rate_duration": sum(
            r["key_rate_duration"] for r in key_rates["inverse_floater_10y"]
        ),
        "inverse_modified_duration": inverse.modified_duration(curve),
    }

    nodes = [r["node_years"] for r in key_rates["portfolio"]]
    x = np.arange(len(nodes))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharex=True)
    axes[0].bar(x - 0.2, [r["key_rate_dv01"] for r in key_rates["portfolio"]],
                width=0.4, label="3-bond portfolio")
    axes[0].set_title("Portfolio key-rate DV01")
    axes[0].set_ylabel("DV01 (currency per +1bp at node)")
    axes[1].bar(x - 0.2, [r["key_rate_duration"] for r in key_rates["inverse_floater_10y"]],
                width=0.4, label="Inverse floater 10y (2x)")
    axes[1].bar(x + 0.2, [r["key_rate_duration"] for r in key_rates["fixed_coupon_10y"]],
                width=0.4, label="Fixed coupon 10y")
    axes[1].set_title("Key-rate duration: inverse floater vs fixed")
    axes[1].set_ylabel("Key-rate duration (years)")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([f"{n:g}y" for n in nodes])
        ax.set_xlabel("Key-rate node")
        ax.grid(alpha=0.3, axis="y")
        ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    save_figure(fig, "key_rate_profiles")

    # ------------------------------------------------------------------
    # 4. Immunization: 10m liability at 8y, barbell 3y + 15y assets
    #    Asset coupons are set near the real curve's par yields at
    #    those tenors (3y and interpolated 15y), face 1m per unit.
    # ------------------------------------------------------------------
    liability = Liability([(8.0, 10_000_000.0)])
    asset_bonds = [
        FixedCouponBond(1_000_000, snapshot.yields_pct[3.0] / 100.0, 3.0),
        FixedCouponBond(1_000_000, 0.050, 15.0),
    ]
    assets, immun_diag = immunizing_portfolio(liability, asset_bonds, curve)
    surplus = surplus_under_shifts(assets, liability, curve)
    print(
        f"Immunization: quantities {[round(q, 4) for q in immun_diag['quantities']]}, "
        f"PV {immun_diag['asset_value']:,.0f}, duration "
        f"{immun_diag['asset_modified_duration']:.3f}, convexity cushion "
        f"{immun_diag['convexity_cushion']:.2f}"
    )
    for row in surplus["parallel_shifts"]:
        print(f"  parallel {row['shift_bp']:+6.0f}bp surplus {row['surplus']:>12,.0f}")
    for row in surplus["twist_scenarios"]:
        print(f"  {row['scenario']:<24s} surplus {row['surplus']:>12,.0f}")

    shifts = np.arange(-200, 201, 10)
    surplus_curve = [
        assets.value(curve.shifted(s * 1e-4))
        - liability.value(curve.shifted(s * 1e-4))
        for s in shifts
    ]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(shifts, surplus_curve, linewidth=1.8,
            label="Surplus under parallel shift")
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xlabel("Parallel curve shift (bp)")
    ax.set_ylabel("Surplus: assets - liability (currency)")
    ax.set_title("Immunized surplus is convex in parallel shifts\n"
                 "(duration-matched barbell vs 8y liability)")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, "immunization_surplus")

    # ------------------------------------------------------------------
    # 5. Callable bond on a calibrated BDT tree
    #    5.5% coupon (above the 10y par yield, so the call is in play),
    #    10y maturity, callable at par on coupon dates from year 5,
    #    short-rate vol sigma = 12% (stated assumption).
    # ------------------------------------------------------------------
    callable_bond = CallableBond(
        face=100.0, coupon_rate=0.055, maturity=10.0,
        first_call_years=5.0, call_price=100.0, sigma=0.12,
    )
    callable_summary = callable_bond.summary(curve)
    tree = ShortRateTree(curve, 10.0, sigma=0.12)
    callable_summary["tree_max_calibration_error"] = max(
        abs(r["error"]) for r in tree.calibration_errors()
    )
    callable_summary["vol_sensitivity"] = [
        {
            "sigma": sigma,
            **CallableBond(100.0, 0.055, 10.0, 5.0, sigma=sigma).summary(curve),
        }
        for sigma in (0.08, 0.12, 0.16)
    ]
    # Effective duration as yields fall toward/through the call.
    callable_summary["duration_by_shift"] = [
        {
            "shift_bp": float(s),
            "callable_price": callable_bond.price(curve.shifted(s * 1e-4)),
            "straight_price": callable_bond.straight_price(curve.shifted(s * 1e-4)),
            "callable_effective_duration": effective_duration(
                callable_bond.price, curve.shifted(s * 1e-4)
            ),
        }
        for s in (-150, -100, -50, 0, 50, 100)
    ]
    print(
        f"Callable 5.5% 10y NC5: straight {callable_summary['straight_price']:.3f}, "
        f"callable {callable_summary['callable_price']:.3f}, option "
        f"{callable_summary['option_value']:.3f}, eff. duration "
        f"{callable_summary['callable_effective_duration']:.3f} vs straight "
        f"{callable_summary['straight_effective_duration']:.3f}, eff. convexity "
        f"{callable_summary['callable_effective_convexity']:.1f} vs straight "
        f"{callable_summary['straight_effective_convexity']:.1f}"
    )

    shift_grid = np.arange(-200, 201, 25)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(shift_grid,
            [callable_bond.straight_price(curve.shifted(s * 1e-4)) for s in shift_grid],
            "o-", label="Straight bond", linewidth=1.8)
    ax.plot(shift_grid,
            [callable_bond.price(curve.shifted(s * 1e-4)) for s in shift_grid],
            "s-", label="Callable (NC5, at par)", linewidth=1.8)
    ax.axhline(100.0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Parallel curve shift (bp)")
    ax.set_ylabel("Price (per 100 face)")
    ax.set_title("Callable bond price compression (negative convexity)\n"
                 "5.5% 10y, BDT tree, sigma = 12%")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, "callable_price_compression")

    # ------------------------------------------------------------------
    # 6. Twist scenario grid for floater / inverse / fixed
    # ------------------------------------------------------------------
    scenario_instruments = {
        "Fixed coupon 4% 10y": INSTRUMENTS["Fixed coupon 4% 10y"],
        "Floater 10y (+50bp)": INSTRUMENTS["Floater 10y (+50bp)"],
        "Inverse floater 10y (2x)": inverse,
    }
    scenario_rows = instrument_scenario_pnl(scenario_instruments, curve)
    scenario_names = list(TWIST_SCENARIOS_BP)
    labels = list(scenario_instruments)
    pnl_matrix = np.array(
        [
            [
                next(
                    r["pnl_pct"]
                    for r in scenario_rows
                    if r["scenario"] == name and r["label"] == label
                )
                for label in labels
            ]
            for name in scenario_names
        ]
    )
    fig, ax = plt.subplots(figsize=(8, 5.5))
    limit = np.max(np.abs(pnl_matrix))
    image = ax.imshow(pnl_matrix, cmap="RdYlGn", vmin=-limit, vmax=limit,
                      aspect="auto")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=20, ha="left")
    ax.set_yticks(range(len(scenario_names)))
    ax.set_yticklabels(scenario_names)
    for i in range(len(scenario_names)):
        for j in range(len(labels)):
            ax.text(j, i, f"{pnl_matrix[i, j]:+.1f}%", ha="center", va="center",
                    fontsize=9)
    ax.set_title("Scenario P&L (% of base price) under curve twists")
    fig.colorbar(image, ax=ax, label="P&L (%)")
    fig.tight_layout()
    save_figure(fig, "twist_scenario_heatmap")

    # ------------------------------------------------------------------
    # 7. DV01 hedge vs key-rate hedge under twists
    #    Hedge bonds carry coupons at the real par yields for their
    #    tenors, face 1m per unit.
    # ------------------------------------------------------------------
    def par_bond(tenor: float) -> FixedCouponBond:
        return FixedCouponBond(
            1_000_000, snapshot.yields_pct[tenor] / 100.0, tenor
        )

    hedge_comparison = hedge_residuals_under_twists(
        PORTFOLIO,
        dv01_hedge_bond=par_bond(10.0),
        key_rate_hedge_bonds=[par_bond(t) for t in (2.0, 5.0, 10.0, 20.0)],
        curve=curve,
    )
    for row in hedge_comparison["scenario_pnl"]:
        print(
            f"{row['scenario']:<24s} unhedged {row['unhedged_pnl']:>12,.0f}  "
            f"DV01-hedged {row['dv01_hedged_pnl']:>12,.0f}  "
            f"key-rate-hedged {row['key_rate_hedged_pnl']:>12,.0f}"
        )

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(scenario_names))
    ax.bar(x - 0.25, [r["unhedged_pnl"] for r in hedge_comparison["scenario_pnl"]],
           width=0.25, label="Unhedged")
    ax.bar(x, [r["dv01_hedged_pnl"] for r in hedge_comparison["scenario_pnl"]],
           width=0.25, label="DV01 hedge (10y only)")
    ax.bar(x + 0.25,
           [r["key_rate_hedged_pnl"] for r in hedge_comparison["scenario_pnl"]],
           width=0.25, label="Key-rate hedge (2/5/10/20y)")
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(scenario_names, rotation=25, ha="left")
    ax.set_ylabel("Portfolio P&L (currency)")
    ax.set_title("Hedge residuals under curve twists")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, "hedge_residuals_twists")

    # ------------------------------------------------------------------
    # Write machine-readable summary + human-readable summary.md
    # ------------------------------------------------------------------
    summary = {
        "data_provenance": snapshot.provenance(),
        "curve_label": curve_label,
        "bootstrap": bootstrap_diag,
        "instruments_real_vs_stylised": comparison,
        "portfolio": {
            "value": PORTFOLIO.value(curve),
            "modified_duration": PORTFOLIO.modified_duration(curve),
            "dv01": PORTFOLIO.dv01(curve),
        },
        "key_rate_profiles": key_rates,
        "key_rate_checks": key_rate_checks,
        "immunization": {
            "liability": "10,000,000 single payment at 8 years",
            "asset_bonds": "3y and 15y fixed coupon, face 1,000,000 per unit",
            "diagnostics": immun_diag,
            "surplus": surplus,
        },
        "callable_bond": callable_summary,
        "twist_scenarios": {
            "node_tenors_years": list(SCENARIO_NODE_TENORS),
            "shifts_bp": {k: list(v) for k, v in TWIST_SCENARIOS_BP.items()},
            "instrument_pnl": scenario_rows,
        },
        "hedge_comparison": hedge_comparison,
    }
    with open(os.path.join(RESULTS_DIR, "extended_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)

    write_summary_md(summary, snapshot)
    print(f"\nWrote results to {os.path.normpath(RESULTS_DIR)}/")


def write_summary_md(summary: dict, snapshot) -> None:
    """Human-readable digest generated from the computed summary."""
    prov = summary["data_provenance"]
    lines = [
        "# Extended analysis summary",
        "",
        "Generated by `scripts/extended_analysis.py` from computed outputs; "
        "see `extended_summary.json` for full precision.",
        "",
        "## Data provenance",
        "",
        f"- Source: {prov['source']}",
        f"- Observation date: {prov['observation_date']}",
        f"- Retrieval date: {prov['retrieval_date']}",
        f"- Fallback yields used (assumed, not market data): "
        f"{'yes' if prov['is_fallback'] else 'no'}",
        "- Par yields (%): "
        + ", ".join(
            f"{t}y {y:.2f}"
            for t, y in zip(
                [float(k) for k in prov["yields_pct_by_tenor_years"]],
                prov["yields_pct_by_tenor_years"].values(),
            )
        ),
        "",
        "## Instruments: real curve vs stylized curve (per 100 face)",
        "",
        "| Instrument | Real price | Real mod. dur. | Real convexity | "
        "Stylized price | Stylized mod. dur. |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary["instruments_real_vs_stylised"]:
        real, stylised = row["real_curve"], row["stylised_curve"]
        lines.append(
            f"| {row['label']} | {real['price']:.2f} | "
            f"{real['modified_duration']:.2f} | {real['convexity']:.1f} | "
            f"{stylised['price']:.2f} | {stylised['modified_duration']:.2f} |"
        )
    immun = summary["immunization"]
    diag = immun["diagnostics"]
    lines += [
        "",
        "## Immunization (10,000,000 liability at 8 years; 3-year + 15-year barbell)",
        "",
        f"- Quantities (units of 1,000,000 face): "
        + ", ".join(f"{q:.4f}" for q in diag["quantities"]),
        f"- PV assets = PV liability = {diag['asset_value']:,.0f}; "
        f"modified duration {diag['asset_modified_duration']:.3f} both sides",
        f"- Convexity: assets {diag['asset_convexity']:.1f} vs liability "
        f"{diag['liability_convexity']:.1f} "
        f"(cushion {diag['convexity_cushion']:.1f})",
        "- Surplus under parallel shifts: "
        + ", ".join(
            f"{r['shift_bp']:+.0f}bp {r['surplus']:,.0f}"
            for r in immun["surplus"]["parallel_shifts"]
        ),
        "- Surplus under twists: "
        + ", ".join(
            f"{r['scenario'].replace('_', ' ')} {r['surplus']:,.0f}"
            for r in immun["surplus"]["twist_scenarios"]
        ),
        "",
        "## Callable bond (5.5% 10-year, callable at par from year 5, volatility 12%)",
        "",
    ]
    call = summary["callable_bond"]
    lines += [
        f"- Straight price {call['straight_price']:.3f}; callable price "
        f"{call['callable_price']:.3f}; embedded option value "
        f"{call['option_value']:.3f} per 100 face",
        f"- Effective duration: callable {call['callable_effective_duration']:.3f} "
        f"vs straight {call['straight_effective_duration']:.3f}",
        f"- Effective convexity: callable {call['callable_effective_convexity']:.1f} "
        f"vs straight {call['straight_effective_convexity']:.1f} "
        "(negative convexity from the call)",
        "- Option value by vol: "
        + ", ".join(
            f"volatility {v['sigma']:.0%} -> {v['option_value']:.3f}"
            for v in call["vol_sensitivity"]
        ),
        "",
        "## Hedge residuals under twists (currency P&L)",
        "",
        "| Scenario | Unhedged | DV01 hedge | Key-rate hedge |",
        "|---|---:|---:|---:|",
    ]
    for row in summary["hedge_comparison"]["scenario_pnl"]:
        lines.append(
            f"| {row['scenario'].replace('_', ' ')} | {row['unhedged_pnl']:,.0f} | "
            f"{row['dv01_hedged_pnl']:,.0f} | {row['key_rate_hedged_pnl']:,.0f} |"
        )
    lines.append("")
    with open(os.path.join(RESULTS_DIR, "summary.md"), "w") as fh:
        # Normalize negative zero (e.g. a floater duration of -0.00).
        fh.write("\n".join(lines).replace("-0.00", "0.00"))


if __name__ == "__main__":
    main()

"""Non-parallel curve scenarios (twists) and hedge comparison.

Parallel shifts are a convenient fiction; realised curve moves twist.
This module defines a small, stated set of twist scenarios as node
shifts (in basis points) at fixed tenors, linearly interpolated
between nodes and held flat outside them, and evaluates:

* instrument P&L across the scenarios (floater vs inverse floater vs
  fixed bond -- the leveraged inverse floater's twist exposure is the
  point of the exercise), and
* hedge residuals under the same scenarios for a single-instrument
  DV01 hedge versus a multi-instrument key-rate hedge, quantifying how
  much P&L a parallel-shift hedge leaves behind when the curve twists.

Scenario definitions are assumptions, stated here in full so every
number in the results can be reproduced: steepeners/flatteners pivot
around the 5-year point, bull/bear variants distinguish whether the
move is led by falling or rising yields, and a butterfly isolates
belly-versus-wings exposure.
"""

from __future__ import annotations

import numpy as np

from .bonds import Bond
from .curve import YieldCurve
from .portfolio import Portfolio, Position, hedge_quantity
from .risk import DEFAULT_KEY_RATE_NODES, key_rate_dv01_vector

#: Tenors (years) at which scenario shifts are specified.
SCENARIO_NODE_TENORS = (0.25, 1.0, 2.0, 5.0, 10.0, 30.0)

#: Named scenarios: shift in basis points at each node tenor above.
#: Positive = yields rise.  Magnitudes are round, stated assumptions
#: (roughly a large one-month move), not forecasts.
TWIST_SCENARIOS_BP: dict[str, tuple[float, ...]] = {
    "parallel_up_100": (100, 100, 100, 100, 100, 100),
    "parallel_down_100": (-100, -100, -100, -100, -100, -100),
    "bear_steepener": (0, 10, 25, 50, 100, 125),
    "bull_steepener": (-125, -100, -75, -50, -25, 0),
    "bear_flattener": (125, 100, 75, 50, 25, 0),
    "bull_flattener": (0, -25, -50, -75, -100, -125),
    "butterfly_belly_up": (-25, -25, 0, 75, 0, -25),
    "butterfly_belly_down": (25, 25, 0, -75, 0, 25),
}


def scenario_shift_fn(name: str):
    """Return ``shift(t)`` in decimal for a named scenario."""
    if name not in TWIST_SCENARIOS_BP:
        raise ValueError(f"unknown scenario {name!r}")
    shifts = np.array(TWIST_SCENARIOS_BP[name], dtype=float) * 1e-4
    nodes = np.array(SCENARIO_NODE_TENORS, dtype=float)

    def shift(t: float) -> float:
        return float(np.interp(t, nodes, shifts))

    return shift


def scenario_curve(curve: YieldCurve, name: str) -> YieldCurve:
    """The base curve moved by a named scenario."""
    return curve.twisted(scenario_shift_fn(name))


def instrument_scenario_pnl(
    instruments: dict[str, Bond],
    curve: YieldCurve,
    scenario_names=None,
) -> list[dict]:
    """Exact-repricing P&L of each instrument under each scenario.

    Returns rows ``{scenario, label, base_price, scenario_price, pnl,
    pnl_pct}``; P&L is per unit held (face as constructed).
    """
    names = list(scenario_names or TWIST_SCENARIOS_BP)
    rows = []
    for name in names:
        shocked = scenario_curve(curve, name)
        for label, bond in instruments.items():
            base = bond.price(curve)
            scenario_price = bond.price(shocked)
            rows.append(
                {
                    "scenario": name,
                    "label": label,
                    "base_price": base,
                    "scenario_price": scenario_price,
                    "pnl": scenario_price - base,
                    "pnl_pct": 100.0 * (scenario_price - base) / base,
                }
            )
    return rows


def key_rate_hedge_quantities(
    portfolio: Portfolio,
    hedge_bonds: list[Bond],
    curve: YieldCurve,
    nodes=DEFAULT_KEY_RATE_NODES,
    dv01_weight: float = 3.0,
) -> np.ndarray:
    """Hedge quantities minimising key-rate DV01 mismatch (least squares).

    Solves ``min_q || K_portfolio + K_hedges q ||^2`` where ``K`` are
    key-rate DV01 vectors at ``nodes``, augmented with a heavily
    weighted total-DV01 row so the hedge cannot trade a large parallel
    exposure for a marginally better profile fit (an unconstrained
    profile fit with poorly spanning instruments does exactly that).
    Hedge instruments should span the portfolio's exposure -- e.g.
    2/5/10/20-year benchmarks for a portfolio concentrated inside
    20 years.  Any residual key-rate profile is reported by the caller
    rather than hidden.
    """
    target = key_rate_dv01_vector(portfolio.value, curve, nodes)
    matrix = np.column_stack(
        [key_rate_dv01_vector(bond.price, curve, nodes) for bond in hedge_bonds]
    )
    matrix = np.vstack(
        [matrix, dv01_weight * np.array([b.dv01(curve) for b in hedge_bonds])]
    )
    target = np.append(target, dv01_weight * portfolio.dv01(curve))
    quantities, *_ = np.linalg.lstsq(matrix, -target, rcond=None)
    return quantities


def hedge_residuals_under_twists(
    portfolio: Portfolio,
    dv01_hedge_bond: Bond,
    key_rate_hedge_bonds: list[Bond],
    curve: YieldCurve,
    scenario_names=None,
    nodes=DEFAULT_KEY_RATE_NODES,
) -> dict:
    """Compare unhedged, DV01-hedged and key-rate-hedged P&L by scenario.

    The DV01 hedge shorts a single benchmark to neutralise parallel
    DV01; the key-rate hedge spreads across ``key_rate_hedge_bonds``
    to match the portfolio's key-rate DV01 profile in least squares.
    Both are sized once on the base curve and then repriced exactly
    under each twist, so residuals include convexity and profile
    mismatch, not just first-order terms.
    """
    names = list(scenario_names or TWIST_SCENARIOS_BP)
    dv01_qty = hedge_quantity(portfolio, dv01_hedge_bond, curve)
    dv01_hedged = Portfolio(
        portfolio.positions + [Position(dv01_hedge_bond, dv01_qty)]
    )
    kr_quantities = key_rate_hedge_quantities(
        portfolio, key_rate_hedge_bonds, curve, nodes
    )
    kr_hedged = Portfolio(
        portfolio.positions
        + [Position(bond, float(q)) for bond, q in zip(key_rate_hedge_bonds, kr_quantities)]
    )

    def residual_profile(hedged: Portfolio) -> list[dict]:
        from .risk import key_rate_durations

        return key_rate_durations(hedged.value, curve, nodes)

    rows = []
    for name in names:
        shocked = scenario_curve(curve, name)
        rows.append(
            {
                "scenario": name,
                "unhedged_pnl": portfolio.value(shocked) - portfolio.value(curve),
                "dv01_hedged_pnl": dv01_hedged.value(shocked) - dv01_hedged.value(curve),
                "key_rate_hedged_pnl": kr_hedged.value(shocked) - kr_hedged.value(curve),
            }
        )
    return {
        "dv01_hedge_quantity": float(dv01_qty),
        "key_rate_hedge_quantities": [float(q) for q in kr_quantities],
        "key_rate_nodes_years": [float(n) for n in nodes],
        "residual_key_rate_profile_dv01_hedge": residual_profile(dv01_hedged),
        "residual_key_rate_profile_key_rate_hedge": residual_profile(kr_hedged),
        "scenario_pnl": rows,
    }

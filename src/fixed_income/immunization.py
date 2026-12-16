"""Liability immunization by duration matching with a convexity cushion.

Classical (Redington) immunization funds a liability with assets such
that, on the valuation curve,

1. present value of assets = present value of the liability,
2. DV01 (equivalently modified duration, given equal PVs) of assets =
   DV01 of the liability, and
3. convexity of assets >= convexity of the liability.

Conditions 1-2 make the surplus (assets minus liability) first-order
insensitive to parallel shifts; condition 3 makes it locally convex in
the shift, so the surplus does not fall under small parallel moves in
either direction.  A barbell (short + long bonds) funding a bullet
(single-payment) liability satisfies condition 3 automatically because
dispersed cash flows carry more convexity at the same duration.

What immunization does *not* promise is protection against twists:
duration is a parallel-shift concept, so a steepener or flattener can
drive the surplus negative even when every Redington condition holds.
The scenario evaluation here reports that honestly -- it is the
standard motivation for key-rate / cash-flow-matching refinements.
"""

from __future__ import annotations

import numpy as np

from .bonds import Bond, ZeroCouponBond
from .curve import YieldCurve
from .portfolio import Portfolio, Position
from .scenarios import TWIST_SCENARIOS_BP, scenario_curve


class Liability:
    """A schedule of fixed future payments to be funded.

    Modelled internally as a portfolio of zero-coupon bonds, so PV,
    DV01 and convexity are computed by exactly the same repricing code
    as the assets -- no separate (and potentially inconsistent)
    liability maths.
    """

    def __init__(self, payments: list[tuple[float, float]]):
        """``payments`` is a list of ``(time_years, amount)``."""
        if not payments:
            raise ValueError("liability must have at least one payment")
        if any(t <= 0 or amount <= 0 for t, amount in payments):
            raise ValueError("payment times and amounts must be positive")
        self.payments = sorted(payments)
        self._portfolio = Portfolio(
            [Position(ZeroCouponBond(amount, t), 1.0) for t, amount in self.payments]
        )

    def value(self, curve: YieldCurve) -> float:
        return self._portfolio.value(curve)

    def dv01(self, curve: YieldCurve) -> float:
        return self._portfolio.dv01(curve)

    def modified_duration(self, curve: YieldCurve) -> float:
        return self._portfolio.modified_duration(curve)

    def convexity(self, curve: YieldCurve) -> float:
        return self._portfolio._portfolio_convexity(curve)


def immunizing_portfolio(
    liability: Liability,
    asset_bonds: list[Bond],
    curve: YieldCurve,
) -> tuple[Portfolio, dict]:
    """Solve asset quantities matching liability PV and DV01.

    With two asset bonds the two conditions determine the quantities
    exactly; with more, the minimum-norm least-squares solution is
    used and the (near-zero) matching residuals are reported.  The
    returned diagnostics include asset vs liability convexity, the
    Redington cushion that governs surplus behaviour under parallel
    shifts.
    """
    if len(asset_bonds) < 2:
        raise ValueError("at least two asset bonds are required")
    matrix = np.array(
        [
            [bond.price(curve) for bond in asset_bonds],
            [bond.dv01(curve) for bond in asset_bonds],
        ]
    )
    target = np.array([liability.value(curve), liability.dv01(curve)])
    if len(asset_bonds) == 2:
        quantities = np.linalg.solve(matrix, target)
    else:
        quantities, *_ = np.linalg.lstsq(matrix, target, rcond=None)
    portfolio = Portfolio(
        [Position(bond, float(q)) for bond, q in zip(asset_bonds, quantities)]
    )
    diagnostics = {
        "quantities": [float(q) for q in quantities],
        "asset_value": portfolio.value(curve),
        "liability_value": liability.value(curve),
        "value_mismatch": portfolio.value(curve) - liability.value(curve),
        "asset_dv01": portfolio.dv01(curve),
        "liability_dv01": liability.dv01(curve),
        "dv01_mismatch": portfolio.dv01(curve) - liability.dv01(curve),
        "asset_modified_duration": portfolio.modified_duration(curve),
        "liability_modified_duration": liability.modified_duration(curve),
        "asset_convexity": portfolio._portfolio_convexity(curve),
        "liability_convexity": liability.convexity(curve),
        "convexity_cushion": portfolio._portfolio_convexity(curve)
        - liability.convexity(curve),
    }
    return portfolio, diagnostics


def surplus_under_shifts(
    assets: Portfolio,
    liability: Liability,
    curve: YieldCurve,
    parallel_shifts_bp=(-200, -100, -50, -25, 25, 50, 100, 200),
    scenario_names=None,
) -> dict:
    """Surplus (assets - liability) under parallel shifts and twists.

    Everything is repriced exactly on each shocked curve.  Under
    parallel shifts the surplus should stay at or above its initial
    (~zero) level if the convexity cushion is positive; under twists
    no such guarantee exists and negative surplus is a genuine finding,
    reported as-is.
    """
    base_surplus = assets.value(curve) - liability.value(curve)
    parallel_rows = []
    for shift_bp in parallel_shifts_bp:
        shocked = curve.shifted(shift_bp * 1e-4)
        surplus = assets.value(shocked) - liability.value(shocked)
        parallel_rows.append(
            {
                "shift_bp": float(shift_bp),
                "surplus": surplus,
                "surplus_change": surplus - base_surplus,
            }
        )
    twist_rows = []
    for name in scenario_names or TWIST_SCENARIOS_BP:
        shocked = scenario_curve(curve, name)
        surplus = assets.value(shocked) - liability.value(shocked)
        twist_rows.append(
            {
                "scenario": name,
                "surplus": surplus,
                "surplus_change": surplus - base_surplus,
            }
        )
    return {
        "base_surplus": base_surplus,
        "parallel_shifts": parallel_rows,
        "twist_scenarios": twist_rows,
    }

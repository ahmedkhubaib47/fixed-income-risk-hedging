"""Portfolio aggregation, scenario repricing and duration hedging."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bonds import Bond
from .curve import YieldCurve


@dataclass
class Position:
    """A holding of ``quantity`` units of a bond (negative = short)."""

    bond: Bond
    quantity: float = 1.0

    def value(self, curve: YieldCurve) -> float:
        return self.quantity * self.bond.price(curve)

    def dv01(self, curve: YieldCurve) -> float:
        return self.quantity * self.bond.dv01(curve)


class Portfolio:
    """A collection of bond positions valued on a common curve."""

    def __init__(self, positions: list[Position]):
        if not positions:
            raise ValueError("portfolio must contain at least one position")
        self.positions = list(positions)

    def value(self, curve: YieldCurve) -> float:
        return float(sum(p.value(curve) for p in self.positions))

    def dv01(self, curve: YieldCurve) -> float:
        """Portfolio DV01 (exposure per +1bp parallel shift)."""
        return float(sum(p.dv01(curve) for p in self.positions))

    def modified_duration(self, curve: YieldCurve) -> float:
        """Value-weighted modified duration of the portfolio."""
        value = self.value(curve)
        if value == 0:
            raise ValueError("portfolio value is zero; duration undefined")
        return self.dv01(curve) / (value * 1e-4)

    def pnl_parallel_shock(self, curve: YieldCurve, shift_bp: float) -> float:
        """Exact repricing P&L under a parallel shift of ``shift_bp`` bp."""
        shocked = curve.shifted(shift_bp * 1e-4)
        return self.value(shocked) - self.value(curve)

    def pnl_scenario(self, curve: YieldCurve, shift_fn) -> float:
        """Exact repricing P&L under tenor-dependent shifts ``shift_fn(t)``
        (shifts in decimal, e.g. a steepener or butterfly twist)."""
        return self.value(curve.twisted(shift_fn)) - self.value(curve)

    def shock_table(self, curve: YieldCurve, shifts_bp) -> list[dict]:
        """P&L under a grid of parallel shifts, with the duration-only and
        duration-plus-convexity approximations alongside exact repricing."""
        base_value = self.value(curve)
        dv01 = self.dv01(curve)
        duration = self.modified_duration(curve)
        convexity = self._portfolio_convexity(curve)
        rows = []
        for shift_bp in shifts_bp:
            dy = shift_bp * 1e-4
            exact = self.pnl_parallel_shock(curve, shift_bp)
            duration_approx = -dv01 * shift_bp
            convexity_approx = base_value * (
                -duration * dy + 0.5 * convexity * dy**2
            )
            rows.append(
                {
                    "shift_bp": float(shift_bp),
                    "exact_pnl": exact,
                    "duration_approx_pnl": float(duration_approx),
                    "duration_convexity_approx_pnl": float(convexity_approx),
                }
            )
        return rows

    def _portfolio_convexity(self, curve: YieldCurve) -> float:
        bump = 1e-3
        base = self.value(curve)
        up = self.value(curve.shifted(+bump))
        down = self.value(curve.shifted(-bump))
        return float((up + down - 2.0 * base) / (base * bump**2))


def hedge_quantity(
    portfolio: Portfolio, hedge_bond: Bond, curve: YieldCurve
) -> float:
    """Units of ``hedge_bond`` that neutralize the portfolio DV01.

    A positive result means buying that many units; for a typical long
    portfolio hedged with a normal bond the result is negative (a short
    position in the hedge instrument).
    """
    hedge_dv01 = hedge_bond.dv01(curve)
    if hedge_dv01 == 0:
        raise ValueError("hedge instrument has zero DV01")
    return -portfolio.dv01(curve) / hedge_dv01


def hedged_portfolio(
    portfolio: Portfolio, hedge_bond: Bond, curve: YieldCurve
) -> Portfolio:
    """Return a new portfolio with a DV01-neutralizing hedge position."""
    qty = hedge_quantity(portfolio, hedge_bond, curve)
    return Portfolio(portfolio.positions + [Position(hedge_bond, qty)])


def hedge_effectiveness(
    portfolio: Portfolio,
    hedge_bond: Bond,
    curve: YieldCurve,
    shifts_bp=(-200, -100, -50, 50, 100, 200),
) -> dict:
    """Compare unhedged vs DV01-hedged P&L across parallel shifts.

    A duration hedge removes first-order exposure; residual P&L at large
    shifts reflects convexity mismatch between portfolio and hedge, which
    the returned table makes explicit rather than hiding.
    """
    hedged = hedged_portfolio(portfolio, hedge_bond, curve)
    rows = []
    for shift_bp in shifts_bp:
        rows.append(
            {
                "shift_bp": float(shift_bp),
                "unhedged_pnl": portfolio.pnl_parallel_shock(curve, shift_bp),
                "hedged_pnl": hedged.pnl_parallel_shock(curve, shift_bp),
            }
        )
    return {
        "hedge_quantity": hedge_quantity(portfolio, hedge_bond, curve),
        "portfolio_dv01": portfolio.dv01(curve),
        "hedged_dv01": hedged.dv01(curve),
        "scenario_pnl": rows,
    }

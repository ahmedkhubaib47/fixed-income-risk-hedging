"""Curve, portfolio and hedging tests."""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fixed_income import (  # noqa: E402
    FixedCouponBond,
    FlatCurve,
    InterpolatedCurve,
    Portfolio,
    Position,
    hedge_effectiveness,
    hedge_quantity,
    hedged_portfolio,
)


class TestCurves(unittest.TestCase):
    def test_flat_curve_discount_factor(self):
        curve = FlatCurve(0.05)
        self.assertAlmostEqual(curve.discount_factor(2.0), 1.05**-2, places=12)
        self.assertEqual(curve.discount_factor(0.0), 1.0)

    def test_interpolation_and_flat_extrapolation(self):
        curve = InterpolatedCurve(tenors=[1, 5], rates=[0.02, 0.04])
        self.assertAlmostEqual(curve.zero_rate(3.0), 0.03, places=12)
        self.assertAlmostEqual(curve.zero_rate(0.5), 0.02, places=12)
        self.assertAlmostEqual(curve.zero_rate(10.0), 0.04, places=12)

    def test_forward_rate_flat_curve(self):
        # With annual compounding, the 1y forward starting in 1y on a flat
        # 5% curve is 5% in simple terms over the one-year period.
        curve = FlatCurve(0.05)
        self.assertAlmostEqual(curve.forward_rate(1.0, 2.0), 0.05, places=10)

    def test_shifted_curve(self):
        curve = FlatCurve(0.03).shifted(0.01)
        self.assertAlmostEqual(curve.zero_rate(7.0), 0.04, places=12)


class TestPortfolioAndHedging(unittest.TestCase):
    def setUp(self):
        self.curve = InterpolatedCurve(
            tenors=[0.25, 1, 2, 5, 10, 30],
            rates=[0.043, 0.041, 0.039, 0.040, 0.043, 0.046],
        )
        self.portfolio = Portfolio(
            [
                Position(FixedCouponBond(1_000_000, 0.035, 3.0), 1.0),
                Position(FixedCouponBond(1_000_000, 0.040, 7.0), 1.0),
                Position(FixedCouponBond(1_000_000, 0.045, 15.0), 1.0),
            ]
        )
        self.hedge_bond = FixedCouponBond(1_000_000, 0.043, 10.0)

    def test_value_is_sum_of_positions(self):
        manual = sum(p.value(self.curve) for p in self.portfolio.positions)
        self.assertAlmostEqual(self.portfolio.value(self.curve), manual, places=6)

    def test_hedge_neutralises_dv01(self):
        hedged = hedged_portfolio(self.portfolio, self.hedge_bond, self.curve)
        self.assertAlmostEqual(hedged.dv01(self.curve), 0.0, delta=1.0)

    def test_hedge_quantity_sign(self):
        # Long portfolio, normal hedge bond => short hedge position.
        qty = hedge_quantity(self.portfolio, self.hedge_bond, self.curve)
        self.assertLess(qty, 0.0)

    def test_hedge_reduces_scenario_pnl(self):
        result = hedge_effectiveness(self.portfolio, self.hedge_bond, self.curve)
        for row in result["scenario_pnl"]:
            self.assertLess(abs(row["hedged_pnl"]), abs(row["unhedged_pnl"]))

    def test_duration_approximation_tracks_exact_for_small_shock(self):
        rows = self.portfolio.shock_table(self.curve, shifts_bp=[10])
        row = rows[0]
        self.assertAlmostEqual(
            row["duration_approx_pnl"], row["exact_pnl"], delta=0.02 * abs(row["exact_pnl"])
        )

    def test_convexity_approximation_beats_duration_for_large_shock(self):
        rows = self.portfolio.shock_table(self.curve, shifts_bp=[200])
        row = rows[0]
        self.assertLess(
            abs(row["duration_convexity_approx_pnl"] - row["exact_pnl"]),
            abs(row["duration_approx_pnl"] - row["exact_pnl"]),
        )


if __name__ == "__main__":
    unittest.main()

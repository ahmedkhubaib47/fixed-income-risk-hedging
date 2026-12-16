"""Binomial tree calibration and callable bond tests."""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fixed_income import (  # noqa: E402
    CallableBond,
    FixedCouponBond,
    InterpolatedCurve,
    ShortRateTree,
)

CURVE = InterpolatedCurve(
    tenors=[0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30],
    rates=[0.0446, 0.0463, 0.0475, 0.0478, 0.0476,
           0.0476, 0.0483, 0.0495, 0.0554, 0.0540],
)


class TestTreeCalibration(unittest.TestCase):
    def test_tree_reprices_zero_curve(self):
        tree = ShortRateTree(CURVE, years=10.0, sigma=0.12)
        for row in tree.calibration_errors():
            self.assertAlmostEqual(row["error"], 0.0, delta=1e-10)

    def test_tree_straight_bond_matches_curve_price(self):
        callable_bond = CallableBond(100.0, 0.055, 10.0, first_call_years=5.0)
        curve_price = FixedCouponBond(100.0, 0.055, 10.0, freq=2).price(CURVE)
        self.assertAlmostEqual(
            callable_bond.straight_price(CURVE), curve_price, delta=1e-6
        )

    def test_zero_volatility_still_calibrates(self):
        tree = ShortRateTree(CURVE, years=5.0, sigma=0.0)
        for row in tree.calibration_errors():
            self.assertAlmostEqual(row["error"], 0.0, delta=1e-10)


class TestCallableBond(unittest.TestCase):
    def setUp(self):
        self.bond = CallableBond(
            100.0, 0.055, 10.0, first_call_years=5.0, sigma=0.12
        )

    def test_callable_not_above_straight(self):
        self.assertLessEqual(self.bond.price(CURVE), self.bond.straight_price(CURVE))

    def test_option_value_positive_when_call_in_play(self):
        # 5.5% coupon against a ~4.9% 10y zero rate: the issuer's call
        # is valuable, so the option value is materially positive.
        self.assertGreater(self.bond.option_value(CURVE), 0.5)

    def test_option_value_increases_with_volatility(self):
        low = CallableBond(100.0, 0.055, 10.0, 5.0, sigma=0.08)
        high = CallableBond(100.0, 0.055, 10.0, 5.0, sigma=0.16)
        self.assertGreater(high.option_value(CURVE), low.option_value(CURVE))

    def test_negative_convexity_and_shorter_duration(self):
        summary = self.bond.summary(CURVE)
        self.assertLess(summary["callable_effective_convexity"], 0.0)
        self.assertGreater(summary["straight_effective_convexity"], 0.0)
        self.assertLess(
            summary["callable_effective_duration"],
            summary["straight_effective_duration"],
        )

    def test_price_compression_as_yields_fall(self):
        # Falling yields lift the straight bond far more than the
        # callable bond, whose upside is capped by the call.
        down = CURVE.shifted(-0.015)
        straight_gain = self.bond.straight_price(down) - self.bond.straight_price(CURVE)
        callable_gain = self.bond.price(down) - self.bond.price(CURVE)
        self.assertGreater(straight_gain, callable_gain)
        self.assertGreater(callable_gain, 0.0)

    def test_deep_out_of_the_money_call_worth_little(self):
        # Coupon well below market yields: issuer will not call, so the
        # callable bond trades close to the straight bond.
        bond = CallableBond(100.0, 0.02, 10.0, first_call_years=5.0, sigma=0.12)
        self.assertLess(bond.option_value(CURVE), 0.05)


if __name__ == "__main__":
    unittest.main()

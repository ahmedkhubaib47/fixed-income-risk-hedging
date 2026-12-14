"""Tests against analytically known values.

Run from the repository root with:
    python -m unittest discover -s tests -v
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fixed_income import (  # noqa: E402
    FixedCouponBond,
    FlatCurve,
    FloatingRateBond,
    InterpolatedCurve,
    InverseFloater,
    ZeroCouponBond,
)


class TestFixedCouponBond(unittest.TestCase):
    def test_par_bond_prices_at_face(self):
        # Coupon rate equal to yield => price equals face value.
        bond = FixedCouponBond(face=100.0, coupon_rate=0.05, maturity=10.0, freq=2)
        self.assertAlmostEqual(bond.price_at_yield(0.05), 100.0, places=8)

    def test_premium_and_discount(self):
        bond = FixedCouponBond(face=100.0, coupon_rate=0.05, maturity=10.0, freq=2)
        self.assertGreater(bond.price_at_yield(0.03), 100.0)
        self.assertLess(bond.price_at_yield(0.07), 100.0)

    def test_ytm_round_trip(self):
        bond = FixedCouponBond(face=100.0, coupon_rate=0.045, maturity=7.0, freq=2)
        price = bond.price_at_yield(0.038)
        self.assertAlmostEqual(bond.yield_to_maturity(price), 0.038, places=8)

    def test_modified_duration_matches_formula(self):
        # Shifting an annually-compounded zero curve in parallel gives
        # modified duration = Macaulay / (1 + y).
        ytm, freq = 0.04, 2
        bond = FixedCouponBond(face=100.0, coupon_rate=0.04, maturity=10.0, freq=freq)
        curve = FlatCurve(ytm)
        approx = bond.macaulay_duration(curve) / (1.0 + ytm)
        self.assertAlmostEqual(bond.modified_duration(curve), approx, delta=0.02)

    def test_convexity_positive(self):
        bond = FixedCouponBond(face=100.0, coupon_rate=0.04, maturity=10.0, freq=2)
        self.assertGreater(bond.convexity(FlatCurve(0.04)), 0.0)


class TestZeroCouponBond(unittest.TestCase):
    def test_price(self):
        bond = ZeroCouponBond(face=100.0, maturity=5.0)
        self.assertAlmostEqual(
            bond.price(FlatCurve(0.04)), 100.0 / 1.04**5, places=8
        )

    def test_duration_equals_maturity(self):
        bond = ZeroCouponBond(face=100.0, maturity=7.5)
        self.assertAlmostEqual(
            bond.macaulay_duration(FlatCurve(0.03)), 7.5, places=10
        )


class TestFloatingRateBond(unittest.TestCase):
    def test_par_at_reset_zero_spread(self):
        # Single-curve floater with no spread prices at par on a reset date
        # for any curve shape.
        curve = InterpolatedCurve(
            tenors=[0.25, 1, 2, 5, 10], rates=[0.02, 0.025, 0.03, 0.038, 0.042]
        )
        floater = FloatingRateBond(face=100.0, maturity=5.0, freq=2, spread=0.0)
        self.assertAlmostEqual(floater.price(curve), 100.0, places=6)

    def test_positive_spread_prices_above_par(self):
        curve = FlatCurve(0.03)
        floater = FloatingRateBond(face=100.0, maturity=5.0, freq=2, spread=0.01)
        self.assertGreater(floater.price(curve), 100.0)

    def test_duration_is_small(self):
        # Floater duration is roughly time to next reset, far below a
        # fixed-rate bond of the same maturity.
        curve = FlatCurve(0.04)
        floater = FloatingRateBond(face=100.0, maturity=10.0, freq=2)
        fixed = FixedCouponBond(face=100.0, coupon_rate=0.04, maturity=10.0, freq=2)
        self.assertLess(floater.modified_duration(curve), 1.0)
        self.assertGreater(fixed.modified_duration(curve), 7.0)


class TestInverseFloater(unittest.TestCase):
    def test_duration_exceeds_fixed_bond(self):
        # The defining risk feature: leveraged inverse floaters carry
        # duration well above a fixed-rate bond of equal maturity.
        curve = FlatCurve(0.04)
        inverse = InverseFloater(
            face=100.0, maturity=10.0, fixed_leg=0.12, leverage=2.0, freq=2
        )
        fixed = FixedCouponBond(face=100.0, coupon_rate=0.04, maturity=10.0, freq=2)
        self.assertGreater(
            inverse.modified_duration(curve), fixed.modified_duration(curve)
        )

    def test_coupon_falls_when_rates_rise(self):
        inverse = InverseFloater(
            face=100.0, maturity=5.0, fixed_leg=0.12, leverage=1.0, freq=2
        )
        _, low_rate_cf = inverse.cashflows(FlatCurve(0.02))
        _, high_rate_cf = inverse.cashflows(FlatCurve(0.06))
        self.assertGreater(low_rate_cf[0], high_rate_cf[0])

    def test_coupon_floor_respected(self):
        inverse = InverseFloater(
            face=100.0, maturity=5.0, fixed_leg=0.05, leverage=2.0, freq=2, floor=0.0
        )
        _, amounts = inverse.cashflows(FlatCurve(0.10))
        # Coupons floored at zero; only principal remains at maturity.
        self.assertTrue(all(a >= 0 for a in amounts))
        self.assertAlmostEqual(amounts[-1], 100.0, places=8)


if __name__ == "__main__":
    unittest.main()

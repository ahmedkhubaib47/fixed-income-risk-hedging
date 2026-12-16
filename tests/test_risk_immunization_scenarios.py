"""Key-rate risk, immunization and twist-scenario tests."""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fixed_income import (  # noqa: E402
    FixedCouponBond,
    FloatingRateBond,
    InterpolatedCurve,
    InverseFloater,
    Liability,
    Portfolio,
    Position,
    effective_convexity,
    effective_duration,
    hedge_residuals_under_twists,
    immunizing_portfolio,
    instrument_scenario_pnl,
    key_rate_durations,
    surplus_under_shifts,
    tent_shift_fn,
)
from fixed_income.scenarios import scenario_shift_fn  # noqa: E402

CURVE = InterpolatedCurve(
    tenors=[0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30],
    rates=[0.0446, 0.0463, 0.0475, 0.0478, 0.0476,
           0.0476, 0.0483, 0.0495, 0.0554, 0.0540],
)


class TestKeyRateDurations(unittest.TestCase):
    def setUp(self):
        self.portfolio = Portfolio(
            [
                Position(FixedCouponBond(1_000_000, 0.035, 3.0)),
                Position(FixedCouponBond(1_000_000, 0.040, 7.0)),
                Position(FixedCouponBond(1_000_000, 0.045, 15.0)),
            ]
        )

    def test_tents_form_partition_of_unity(self):
        nodes = (0.5, 2.0, 5.0, 10.0, 20.0, 30.0)
        for t in (0.1, 0.5, 1.3, 3.7, 8.0, 15.0, 25.0, 40.0):
            total = sum(tent_shift_fn(nodes, k, 1.0)(t) for k in range(len(nodes)))
            self.assertAlmostEqual(total, 1.0, places=12)

    def test_key_rate_durations_sum_to_modified_duration(self):
        rows = key_rate_durations(self.portfolio.value, CURVE)
        total = sum(r["key_rate_duration"] for r in rows)
        self.assertAlmostEqual(
            total, self.portfolio.modified_duration(CURVE), delta=0.01
        )

    def test_inverse_floater_key_rates_sum_and_concentrate_long(self):
        inverse = InverseFloater(100.0, 10.0, fixed_leg=0.12, leverage=2.0)
        rows = key_rate_durations(inverse.price, CURVE)
        total = sum(r["key_rate_duration"] for r in rows)
        self.assertAlmostEqual(total, inverse.modified_duration(CURVE), delta=0.05)
        # Exposure concentrates at the long node: forwards late in the
        # bond's life drive the leveraged coupon formula.
        by_node = {r["node_years"]: r["key_rate_duration"] for r in rows}
        self.assertGreater(by_node[10.0], by_node[2.0])
        self.assertGreater(by_node[10.0], 10.0)

    def test_effective_measures_match_bond_measures(self):
        bond = FixedCouponBond(100.0, 0.04, 10.0)
        self.assertAlmostEqual(
            effective_duration(bond.price, CURVE, bump=1e-4),
            bond.modified_duration(CURVE),
            delta=1e-3,
        )
        self.assertGreater(effective_convexity(bond.price, CURVE), 0.0)


class TestImmunization(unittest.TestCase):
    def setUp(self):
        self.liability = Liability([(8.0, 10_000_000.0)])
        self.assets, self.diag = immunizing_portfolio(
            self.liability,
            [FixedCouponBond(1_000_000, 0.047, 3.0),
             FixedCouponBond(1_000_000, 0.050, 15.0)],
            CURVE,
        )

    def test_pv_and_dv01_matched(self):
        self.assertAlmostEqual(self.diag["value_mismatch"], 0.0, delta=1.0)
        self.assertAlmostEqual(self.diag["dv01_mismatch"], 0.0, delta=1.0)
        self.assertAlmostEqual(
            self.diag["asset_modified_duration"],
            self.diag["liability_modified_duration"],
            delta=1e-6,
        )

    def test_barbell_convexity_cushion_positive(self):
        self.assertGreater(self.diag["convexity_cushion"], 0.0)

    def test_surplus_non_negative_under_parallel_shifts(self):
        result = surplus_under_shifts(self.assets, self.liability, CURVE)
        for row in result["parallel_shifts"]:
            self.assertGreaterEqual(row["surplus"], -1.0, row)

    def test_surplus_can_fall_under_twists(self):
        # Duration matching does not immunize against twists; at least
        # one stated twist must show the limitation rather than hide it.
        result = surplus_under_shifts(self.assets, self.liability, CURVE)
        worst = min(r["surplus"] for r in result["twist_scenarios"])
        self.assertLess(worst, 0.0)


class TestTwistScenariosAndHedges(unittest.TestCase):
    def setUp(self):
        self.portfolio = Portfolio(
            [
                Position(FixedCouponBond(1_000_000, 0.035, 3.0)),
                Position(FixedCouponBond(1_000_000, 0.040, 7.0)),
                Position(FixedCouponBond(1_000_000, 0.045, 15.0)),
            ]
        )

    def test_scenario_shift_interpolation(self):
        shift = scenario_shift_fn("bear_steepener")
        self.assertAlmostEqual(shift(0.25), 0.0, places=12)
        self.assertAlmostEqual(shift(10.0), 0.0100, places=12)
        self.assertAlmostEqual(shift(30.0), 0.0125, places=12)
        # Flat extrapolation beyond the last node.
        self.assertAlmostEqual(shift(40.0), 0.0125, places=12)

    def test_inverse_floater_loses_most_in_bear_steepener(self):
        instruments = {
            "fixed": FixedCouponBond(100.0, 0.04, 10.0),
            "floater": FloatingRateBond(100.0, 10.0, spread=0.005),
            "inverse": InverseFloater(100.0, 10.0, 0.12, leverage=2.0),
        }
        rows = instrument_scenario_pnl(
            instruments, CURVE, scenario_names=["bear_steepener"]
        )
        pnl = {r["label"]: r["pnl_pct"] for r in rows}
        self.assertLess(pnl["inverse"], pnl["fixed"])
        self.assertLess(pnl["fixed"], pnl["floater"])

    def test_key_rate_hedge_beats_dv01_hedge_under_twists(self):
        result = hedge_residuals_under_twists(
            self.portfolio,
            dv01_hedge_bond=FixedCouponBond(1_000_000, 0.0486, 10.0),
            key_rate_hedge_bonds=[
                FixedCouponBond(1_000_000, 0.0472, 2.0),
                FixedCouponBond(1_000_000, 0.0470, 5.0),
                FixedCouponBond(1_000_000, 0.0486, 10.0),
                FixedCouponBond(1_000_000, 0.0528, 20.0),
            ],
            curve=CURVE,
        )
        twists = [
            r for r in result["scenario_pnl"]
            if not r["scenario"].startswith("parallel")
        ]
        for row in twists:
            self.assertLess(
                abs(row["key_rate_hedged_pnl"]),
                abs(row["dv01_hedged_pnl"]),
                row,
            )
        # Residual key-rate profile of the key-rate hedge is small.
        residual = result["residual_key_rate_profile_key_rate_hedge"]
        self.assertLess(
            max(abs(r["key_rate_dv01"]) for r in residual),
            0.05 * self.portfolio.dv01(CURVE),
        )


if __name__ == "__main__":
    unittest.main()

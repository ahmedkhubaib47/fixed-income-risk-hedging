"""Bootstrap and FRED market-data tests (no network access required)."""

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fixed_income import FixedCouponBond, bootstrap_zero_curve  # noqa: E402
from fixed_income.market_data import (  # noqa: E402
    FALLBACK_SNAPSHOT,
    TreasuryYieldSnapshot,
    _parse_multi_series_csv,
    _parse_series_csv,
    load_cached_snapshot,
    load_treasury_yields,
    save_snapshot,
)

TENORS = [0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30]
PAR_YIELDS = [0.0439, 0.0458, 0.0469, 0.0472, 0.0470,
              0.0470, 0.0476, 0.0486, 0.0528, 0.0524]


class TestBootstrap(unittest.TestCase):
    def setUp(self):
        self.curve, self.diag = bootstrap_zero_curve(TENORS, PAR_YIELDS)

    def test_par_bonds_reprice_to_par(self):
        # The defining bootstrap identity: every input par bond is
        # worth exactly 100 on the bootstrapped zero curve.
        for row in self.diag:
            self.assertAlmostEqual(row["par_bond_repricing_error"], 0.0, delta=1e-8)

    def test_par_bond_instrument_prices_at_par(self):
        bond = FixedCouponBond(100.0, 0.0486, 10.0, freq=2)
        self.assertAlmostEqual(bond.price(self.curve), 100.0, delta=1e-8)

    def test_zero_rates_above_par_on_upward_curve(self):
        # With an upward-sloping par curve, long zero rates exceed par
        # yields (coupons are discounted at lower short rates).
        by_tenor = {r["tenor_years"]: r for r in self.diag}
        self.assertGreater(by_tenor[30.0]["zero_rate"], by_tenor[30.0]["par_yield"])
        self.assertGreater(by_tenor[10.0]["zero_rate"], by_tenor[10.0]["par_yield"])

    def test_flat_par_curve_bootstraps_to_near_flat_zero(self):
        curve, diag = bootstrap_zero_curve([1, 2, 5, 10], [0.04] * 4)
        for row in diag:
            # Annual-compounded zero equivalent of 4% semiannual par.
            self.assertAlmostEqual(row["zero_rate"], 1.02**2 - 1, delta=1e-6)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            bootstrap_zero_curve([2, 1], [0.04, 0.04])
        with self.assertRaises(ValueError):
            bootstrap_zero_curve([1, 2], [0.04])


class TestMarketDataParsing(unittest.TestCase):
    def test_parse_series_csv_skips_missing(self):
        text = "observation_date,DGS10\n2026-12-11,4.88\n2026-12-12,.\n2026-12-14,4.86\n"
        parsed = _parse_series_csv(text, "DGS10")
        self.assertEqual(parsed, {"2026-12-11": 4.88, "2026-12-14": 4.86})

    def test_parse_multi_series_csv(self):
        header = "observation_date,DGS3MO,DGS6MO,DGS1,DGS2,DGS3,DGS5,DGS7,DGS10,DGS20,DGS30"
        row = "2026-12-14,4.39,4.58,4.69,4.72,4.70,4.70,4.76,4.86,5.28,5.24"
        parsed = _parse_multi_series_csv(header + "\n" + row + "\n")
        self.assertEqual(parsed["DGS10"]["2026-12-14"], 4.86)
        self.assertEqual(parsed["DGS3MO"]["2026-12-14"], 4.39)


class TestSnapshotCache(unittest.TestCase):
    def _snapshot(self):
        return TreasuryYieldSnapshot(
            yields_pct={t: y * 100 for t, y in zip(TENORS, PAR_YIELDS)},
            observation_date="2026-12-14",
            retrieval_date="2026-12-15",
            source="test source",
        )

    def test_cache_round_trip_preserves_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "yields.csv")
            save_snapshot(self._snapshot(), path)
            loaded = load_cached_snapshot(path)
            self.assertEqual(loaded.observation_date, "2026-12-14")
            self.assertEqual(loaded.retrieval_date, "2026-12-15")
            self.assertFalse(loaded.is_fallback)
            self.assertAlmostEqual(loaded.yields_pct[10.0], 4.86)

    def test_fallback_is_labelled_and_dateless(self):
        # Fallback yields must never masquerade as a market snapshot.
        self.assertTrue(FALLBACK_SNAPSHOT.is_fallback)
        self.assertIsNone(FALLBACK_SNAPSHOT.observation_date)

    def test_fallback_refused_by_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                save_snapshot(FALLBACK_SNAPSHOT, os.path.join(tmp, "x.csv"))

    def test_load_prefers_existing_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "yields.csv")
            save_snapshot(self._snapshot(), path)
            loaded = load_treasury_yields(cache_path=path)
            self.assertEqual(loaded.observation_date, "2026-12-14")


if __name__ == "__main__":
    unittest.main()

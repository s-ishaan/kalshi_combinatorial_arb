"""
Unit tests for fees.py (Kalshi taker fee, rounding, fee settings) and the solver's
fee handling. Expected values are worked out by hand in the comments.
"""
import unittest

from book import BookLevel
from fees import (
    UnsupportedFeeTypeError,
    ceil_to,
    effective_fee_settings,
    fill_fee,
    is_supported_fee_type,
    order_outlay,
    resolve_fee_settings,
    taker_fee_per_contract,
)
from solver import solve_combinatorial_arbitrage

NOW = 1_800_000_000.0  # 2027-01-15T08:00:00Z
PAST = "2026-12-01T00:00:00Z"
EARLIER = "2026-11-01T00:00:00Z"
FUTURE = "2027-06-01T00:00:00Z"
SERIES = {"ticker": "KXTEST", "fee_type": "quadratic", "fee_multiplier": 1}


class TestTakerFee(unittest.TestCase):
    def test_fee_at_extremes_and_midpoint(self):
        # 0.07 * 0.01 * 0.99 = 0.000693
        self.assertAlmostEqual(taker_fee_per_contract(0.01), 0.000693, places=12)
        # 0.07 * 0.50 * 0.50 = 0.0175
        self.assertAlmostEqual(taker_fee_per_contract(0.50), 0.0175, places=12)
        # 0.07 * 0.99 * 0.01 = 0.000693
        self.assertAlmostEqual(taker_fee_per_contract(0.99), 0.000693, places=12)

    def test_yes_no_symmetry(self):
        """A NO fill at 1 - P pays the same fee as a YES fill at P."""
        for p in (0.01, 0.07, 0.25, 0.38, 0.5, 0.62, 0.93):
            with self.subTest(p=p):
                self.assertAlmostEqual(taker_fee_per_contract(p), taker_fee_per_contract(1 - p), places=12)

    def test_multiplier_scales_and_zero_is_free(self):
        # 0.5 * 0.0175 = 0.00875
        self.assertAlmostEqual(taker_fee_per_contract(0.5, fee_multiplier=0.5), 0.00875, places=12)
        self.assertEqual(taker_fee_per_contract(0.5, fee_multiplier=0.0), 0.0)
        self.assertEqual(fill_fee(1000, 0.5, fee_multiplier=0.0), 0.0)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            taker_fee_per_contract(1.2)
        with self.assertRaises(ValueError):
            taker_fee_per_contract(0.5, fee_multiplier=-1)


class TestRounding(unittest.TestCase):
    def test_ceil_to_guards_float_error(self):
        self.assertEqual(ceil_to(1.75, 0.01), 1.75)                # exact stays exact
        self.assertEqual(ceil_to(1.7500000000000002, 0.01), 1.75)  # float noise is not a cent
        self.assertEqual(ceil_to(0.1 + 0.2, 0.01), 0.30)           # 0.30000000000000004 -> 0.30
        self.assertEqual(ceil_to(1.7501, 0.01), 1.76)
        self.assertEqual(ceil_to(0.0006931, 0.000001), 0.000694)
        self.assertEqual(ceil_to(0.000693, 0.000001), 0.000693)

    def test_fill_fee_rounds_up_to_micro_dollars(self):
        # 3 contracts at 0.33: 3 * 0.07 * 0.33 * 0.67 = 0.046431 (exact)
        self.assertEqual(fill_fee(3, 0.33), 0.046431)
        # 7 contracts at 0.13: 7 * 0.07 * 0.13 * 0.87 = 0.0554190 (exact)
        self.assertEqual(fill_fee(7, 0.13), 0.055419)
        # 1 contract at 0.123: 0.123 * 0.877 = 0.107871; * 0.07 = 0.00755097 -> rounded up 0.007551
        self.assertEqual(fill_fee(1, 0.123), 0.007551)

    def test_one_contract_at_one_cent_costs_two_cents(self):
        # Price 0.01 + fee 0.000693 = 0.010693 -> rounded up to the cent: 0.02
        outlay, fees = order_outlay([(1, 0.01)])
        self.assertEqual(outlay, 0.02)
        self.assertAlmostEqual(fees, 0.000693, places=12)

    def test_two_levels_in_one_order_are_rounded_once(self):
        # Level A: 1 @ 0.01 -> 0.01 + 0.000693          = 0.010693
        # Level B: 1 @ 0.02 -> 0.02 + 0.07*0.02*0.98   = 0.02 + 0.001372 = 0.021372
        # One order: 0.032065 -> 0.04.  Rounded separately it would be 0.02 + 0.03 = 0.05.
        outlay, _ = order_outlay([(1, 0.01), (1, 0.02)])
        self.assertEqual(outlay, 0.04)

    def test_direct_member_precision(self):
        # 0.010693 -> rounded up to $0.0001: 0.0107
        outlay, _ = order_outlay([(1, 0.01)], balance_precision=0.0001)
        self.assertEqual(outlay, 0.0107)


class TestSolverFees(unittest.TestCase):
    def test_arbitrage_accepted_by_flat_fee_rejected_by_kalshi_fee(self):
        """
        Two outcomes, each 100 @ 0.49.
        Old flat fee: (0.49 + 0.005) * 2 = 0.99 < 1.00 -> 'arbitrage' of $0.01/basket.
        Kalshi fee:   0.07 * 0.49 * 0.51 = 0.017493 per contract;
                      (0.49 + 0.017493) * 2 = 1.014986 > 1.00 -> no arbitrage.
        """
        levels = [
            BookLevel(outcome_idx=0, price=0.49, quantity=100.0),
            BookLevel(outcome_idx=1, price=0.49, quantity=100.0),
        ]
        res = solve_combinatorial_arbitrage(num_outcomes=2, levels=levels, fee_multiplier=1.0)
        self.assertFalse(res["arbitrage_found"])

    def test_rounding_removes_thin_arbitrage(self):
        """
        Two outcomes, 1 contract each @ 0.48.
        Unrounded: fee 0.07 * 0.48 * 0.52 = 0.017472; basket 2 * 0.497472 = 0.994944 < 1.
        Rounded:   each order 0.497472 -> 0.50; cost 1.00; profit 0 -> no arbitrage.
        """
        levels = [
            BookLevel(outcome_idx=0, price=0.48, quantity=1.0),
            BookLevel(outcome_idx=1, price=0.48, quantity=1.0),
        ]
        res = solve_combinatorial_arbitrage(num_outcomes=2, levels=levels)
        self.assertFalse(res["arbitrage_found"])
        # Same book at direct-member precision: 0.497472 -> 0.4975; cost 0.995; profit 0.005.
        res = solve_combinatorial_arbitrage(num_outcomes=2, levels=levels, balance_precision=0.0001)
        self.assertTrue(res["arbitrage_found"])
        self.assertAlmostEqual(res["net_profit"], 0.005, places=6)

    def test_hurdle_rechecked_after_rounding(self):
        """
        Two outcomes, 100 each @ 0.48; 1 day to expiry, so tau = 1/365.
        Unrounded cost: 2 * 100 * 0.497472 = 99.4944.  Rounded: 2 * 49.75 = 99.50.
        Hurdle rate r = 1.84325 -> 1 + r * tau = 1.00505.
          Unrounded: 99.4944 * 1.00505 = 99.99686 <= 100 (the LP accepts)
          Rounded:   99.50   * 1.00505 = 100.00248 > 100 (rejected after rounding)
        """
        levels = [
            BookLevel(outcome_idx=0, price=0.48, quantity=100.0),
            BookLevel(outcome_idx=1, price=0.48, quantity=100.0),
        ]
        res = solve_combinatorial_arbitrage(
            num_outcomes=2, levels=levels, days_to_expiry=1.0, annual_hurdle_rate=1.84325
        )
        self.assertFalse(res["arbitrage_found"])
        # With a 15% hurdle the same trade passes: profit 100 - 99.50 = 0.50.
        res = solve_combinatorial_arbitrage(num_outcomes=2, levels=levels, days_to_expiry=1.0)
        self.assertTrue(res["arbitrage_found"])
        self.assertAlmostEqual(res["net_profit"], 0.50, places=6)

    def test_multiplier_zero_charges_no_fee(self):
        # 100 @ 0.40 in each outcome, no fee: cost 2 * 40.00 = 80.00; profit 20.00
        levels = [
            BookLevel(outcome_idx=0, price=0.40, quantity=100.0),
            BookLevel(outcome_idx=1, price=0.40, quantity=100.0),
        ]
        res = solve_combinatorial_arbitrage(num_outcomes=2, levels=levels, fee_multiplier=0.0)
        self.assertAlmostEqual(res["total_cost"], 80.0, places=6)
        self.assertEqual(res["total_fees"], 0.0)
        self.assertAlmostEqual(res["net_profit"], 20.0, places=6)

    def test_flat_fee_type_refused(self):
        levels = [
            BookLevel(outcome_idx=0, price=0.40, quantity=100.0),
            BookLevel(outcome_idx=1, price=0.40, quantity=100.0),
        ]
        for bad in ("flat", "something_new"):
            with self.subTest(fee_type=bad):
                self.assertFalse(is_supported_fee_type(bad))
                with self.assertRaises(UnsupportedFeeTypeError):
                    solve_combinatorial_arbitrage(num_outcomes=2, levels=levels, fee_type=bad)
        for ok in ("quadratic", "quadratic_with_maker_fees", "quadratic_with_combo_maker_fees", None):
            with self.subTest(fee_type=ok):
                self.assertTrue(is_supported_fee_type(ok))
                res = solve_combinatorial_arbitrage(num_outcomes=2, levels=levels, fee_type=ok)
                self.assertTrue(res["arbitrage_found"])

    def test_missing_type_and_multiplier_assumed(self):
        fee_type, mult, notes = effective_fee_settings(None, None)
        self.assertEqual((fee_type, mult), ("quadratic", 1.0))
        self.assertEqual(notes, ["fee multiplier: assumed 1.0", "fee type: assumed quadratic"])
        fee_type, mult, notes = effective_fee_settings("quadratic_with_maker_fees", 0.5)
        self.assertEqual((fee_type, mult, notes), ("quadratic_with_maker_fees", 0.5, []))


class TestResolveFeeSettings(unittest.TestCase):
    def test_series_only(self):
        r = resolve_fee_settings(SERIES, [], NOW)
        self.assertEqual(r, {"fee_type": "quadratic", "fee_multiplier": 1, "fee_source": "series", "fee_error": None})

    def test_override_applied(self):
        changes = [{"fee_type_override": "quadratic_with_maker_fees", "fee_multiplier_override": 0.5,
                    "scheduled_ts": PAST}]
        r = resolve_fee_settings(SERIES, changes, NOW)
        self.assertEqual((r["fee_type"], r["fee_multiplier"], r["fee_source"]),
                         ("quadratic_with_maker_fees", 0.5, "event_override"))

    def test_one_null_field_uses_series_value(self):
        changes = [{"fee_type_override": None, "fee_multiplier_override": 0.25, "scheduled_ts": PAST}]
        r = resolve_fee_settings(SERIES, changes, NOW)
        self.assertEqual((r["fee_type"], r["fee_multiplier"], r["fee_source"]),
                         ("quadratic", 0.25, "event_override"))

    def test_override_cleared_by_nulls(self):
        """The latest past change has both fields null: the override is cleared."""
        changes = [
            {"fee_type_override": "flat", "fee_multiplier_override": 2.0, "scheduled_ts": EARLIER},
            {"fee_type_override": None, "fee_multiplier_override": None, "scheduled_ts": PAST},
        ]
        r = resolve_fee_settings(SERIES, changes, NOW)
        self.assertEqual((r["fee_type"], r["fee_multiplier"], r["fee_source"]), ("quadratic", 1, "series"))

    def test_future_change_ignored(self):
        changes = [
            {"fee_type_override": None, "fee_multiplier_override": 0.5, "scheduled_ts": EARLIER},
            {"fee_type_override": "flat", "fee_multiplier_override": 3.0, "scheduled_ts": FUTURE},
        ]
        r = resolve_fee_settings(SERIES, changes, NOW)
        self.assertEqual((r["fee_type"], r["fee_multiplier"], r["fee_source"]),
                         ("quadratic", 0.5, "event_override"))

    def test_failed_fee_changes_call_uses_series(self):
        r = resolve_fee_settings(SERIES, None, NOW, fee_changes_error="fee_changes: HTTP 500")
        self.assertEqual((r["fee_type"], r["fee_multiplier"], r["fee_source"]), ("quadratic", 1, "series"))
        self.assertIn("HTTP 500", r["fee_error"])

    def test_everything_unavailable(self):
        r = resolve_fee_settings(None, None, NOW, series_error="series: timeout", fee_changes_error="fee_changes: timeout")
        self.assertEqual((r["fee_type"], r["fee_multiplier"], r["fee_source"]), (None, None, "unavailable"))
        self.assertIn("series: timeout", r["fee_error"])


if __name__ == "__main__":
    unittest.main()

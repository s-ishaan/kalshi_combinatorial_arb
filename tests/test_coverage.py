"""
Unit tests for coverage.py and for coverage gating in replay and the live scanner.
"""
import contextlib
import io
import json
import os
import shutil
import tempfile
import unittest
from decimal import Decimal
from unittest import mock

import main
from backtest import BacktestConfig
from coverage import (
    GAP,
    OVERLAP,
    UNVERIFIED,
    VERIFIED,
    check_coverage,
    load_allowlist,
    strike_step_for_series,
)
from feed import ReplayHarness


def mkt(ticker, strike_type, floor=None, cap=None):
    return {"ticker": ticker, "strike_type": strike_type, "floor_strike": floor, "cap_strike": cap}


# KXHIGHNY-26DEC23 as listed on 2026-12-23 (whole-degree brackets).
HIGHNY = [
    mkt("T58", "less", cap=58),          # <= 57
    mkt("B58.5", "between", 58, 59),
    mkt("B60.5", "between", 60, 61),
    mkt("B62.5", "between", 62, 63),
    mkt("B64.5", "between", 64, 65),
    mkt("T65", "greater", floor=65),     # >= 66
]

# KXINX-26DEC23H1600 shape (0.0001 grid), abbreviated to 4 brackets.
INX = [
    mkt("T6975", "less", cap=6975),                       # <= 6974.9999
    mkt("B6987", "between", 6975, 6999.9999),
    mkt("B7012", "between", 7000, 7024.9999),
    mkt("T7024.9999", "greater", floor=7024.9999),        # >= 7025
]


class TestCheckCoverage(unittest.TestCase):
    def check(self, markets, step=1, me=True, allowlist=None, event="EV"):
        return check_coverage(event, me, markets, step, allowlist)

    def test_full_tiling_whole_degrees(self):
        c = self.check(HIGHNY, step=1)
        self.assertEqual(c.status, VERIFIED, c.reason)
        self.assertTrue(c.verified)

    def test_full_tiling_inx_grid(self):
        self.assertEqual(self.check(INX, step=Decimal("0.0001")).status, VERIFIED)
        # Floats from JSON are read through str(), so 6999.9999 stays exact.
        self.assertEqual(self.check(INX, step=0.0001).status, VERIFIED)

    def test_or_equal_variants_tile(self):
        markets = [mkt("A", "less_or_equal", cap=10), mkt("B", "between", 11, 20), mkt("C", "greater_or_equal", floor=21)]
        self.assertEqual(self.check(markets).status, VERIFIED)

    def test_two_market_split(self):
        self.assertEqual(self.check([mkt("A", "less", cap=50), mkt("B", "greater_or_equal", floor=50)]).status, VERIFIED)

    def test_gap(self):
        markets = [m for m in HIGHNY if m["ticker"] != "B60.5"]  # 60-61 missing
        c = self.check(markets)
        self.assertEqual(c.status, GAP)
        self.assertIn("60 to 61", c.reason)

    def test_gap_from_wrong_semantics(self):
        # greater floor 65 means >= 66; a 'greater' at floor 66 would leave 66 uncovered.
        markets = HIGHNY[:-1] + [mkt("T66", "greater", floor=66)]
        self.assertEqual(self.check(markets).status, GAP)

    def test_overlap(self):
        markets = HIGHNY[:2] + [mkt("B59.5", "between", 59, 61)] + HIGHNY[3:]
        c = self.check(markets)
        self.assertEqual(c.status, OVERLAP)
        self.assertIn("B59.5", c.reason)

    def test_overlap_with_greater_or_equal(self):
        # greater_or_equal floor 65 includes 65, which B64.5 already covers.
        markets = HIGHNY[:-1] + [mkt("T65", "greater_or_equal", floor=65)]
        self.assertEqual(self.check(markets).status, OVERLAP)

    def test_missing_lower_end(self):
        c = self.check(HIGHNY[1:])
        self.assertEqual(c.status, GAP)
        self.assertIn("below 58", c.reason)

    def test_missing_upper_end(self):
        c = self.check(HIGHNY[:-1])
        self.assertEqual(c.status, GAP)
        self.assertIn("above 65", c.reason)

    def test_two_open_ends(self):
        self.assertEqual(self.check(HIGHNY + [mkt("T50", "less", cap=50)]).status, OVERLAP)
        self.assertEqual(self.check(HIGHNY + [mkt("T70", "greater", floor=70)]).status, OVERLAP)

    def test_unknown_step(self):
        c = self.check(HIGHNY, step=None)
        self.assertEqual(c.status, UNVERIFIED)
        self.assertIn("unknown strike step", c.reason)

    def test_strike_off_grid(self):
        markets = HIGHNY[:1] + [mkt("B58.5", "between", 58, 59.5)] + HIGHNY[2:]
        c = self.check(markets, step=1)
        self.assertEqual(c.status, UNVERIFIED)
        self.assertIn("not on the 1 step grid", c.reason)

    def test_missing_strike_value(self):
        c = self.check([mkt("A", "less", cap=None), mkt("B", "greater", floor=10)])
        self.assertEqual(c.status, UNVERIFIED)

    def test_custom_and_other_strike_types(self):
        for kind in ("custom", "functional", "structured", None):
            with self.subTest(strike_type=kind):
                markets = [mkt(f"CAND{i}", kind) for i in range(7)]
                c = self.check(markets, step=1)
                self.assertEqual(c.status, UNVERIFIED)
                self.assertIn("non-numeric", c.reason)

    def test_mutually_exclusive_false_or_missing(self):
        self.assertEqual(self.check(HIGHNY, me=False).status, UNVERIFIED)
        self.assertEqual(self.check(HIGHNY, me=None).status, UNVERIFIED)
        self.assertEqual(self.check(HIGHNY, me="true").status, UNVERIFIED)  # must be the boolean true

    def test_allowlist_match(self):
        markets = [mkt("POPE-A", "custom"), mkt("POPE-B", "custom")]
        allowlist = {"POPE": {"event_ticker": "POPE", "market_tickers": ["POPE-B", "POPE-A"],
                              "reason": "rules include an 'anyone else' market", "rules_url": "https://example.test/rules"}}
        c = self.check(markets, step=None, allowlist=allowlist, event="POPE")
        self.assertEqual(c.status, VERIFIED)
        self.assertIn("allowlisted", c.reason)

    def test_allowlist_mismatch(self):
        markets = [mkt("POPE-A", "custom"), mkt("POPE-B", "custom"), mkt("POPE-C", "custom")]
        allowlist = {"POPE": {"event_ticker": "POPE", "market_tickers": ["POPE-A", "POPE-B"],
                              "reason": "r", "rules_url": "https://example.test/rules"}}
        c = self.check(markets, step=None, allowlist=allowlist, event="POPE")
        self.assertEqual(c.status, UNVERIFIED)
        self.assertIn("POPE-C", c.reason)

    def test_allowlist_still_needs_mutually_exclusive(self):
        allowlist = {"E": {"event_ticker": "E", "market_tickers": ["A"], "reason": "r", "rules_url": "u"}}
        self.assertEqual(self.check([mkt("A", "custom")], me=False, allowlist=allowlist, event="E").status, UNVERIFIED)

    def test_step_table(self):
        self.assertEqual(strike_step_for_series("KXINX"), Decimal("0.0001"))
        self.assertIsNone(strike_step_for_series("KXHIGHNY"))  # rules do not confirm whole degrees
        self.assertIsNone(strike_step_for_series("KXNEWPOPE"))
        self.assertIsNone(strike_step_for_series(None))


class TestAllowlistFile(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_shipped_allowlist_is_empty(self):
        self.assertEqual(load_allowlist(), {})

    def test_load_and_validate(self):
        path = os.path.join(self.tmpdir, "allow.json")
        entry = {"event_ticker": "E", "market_tickers": ["A", "B"], "reason": "r", "rules_url": "u"}
        with open(path, "w") as f:
            json.dump({"entries": [entry]}, f)
        self.assertEqual(load_allowlist(path), {"E": entry})
        with open(path, "w") as f:
            json.dump({"entries": [{"event_ticker": "E", "market_tickers": ["A"]}]}, f)
        with self.assertRaises(ValueError):
            load_allowlist(path)


# ------------------------------------------------------------------------------
# Replay gating
# ------------------------------------------------------------------------------
BOOK = {"orderbook_fp": {"no_dollars": [["0.6000", "100.00"]]}}  # YES asks at 0.40


class TestReplayCoverage(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def snap(self, markets, **extra):
        s = {"timestamp": 1.0, "event_ticker": "EV", "mutually_exclusive": True, "strike_step": 1,
             "markets": [dict(m, orderbook=BOOK) for m in markets]}
        s.update(extra)
        return s

    def test_replay_counts_each_status(self):
        two = [mkt("A", "less", cap=50), mkt("B", "greater_or_equal", floor=50)]
        snaps = [
            self.snap(two),                                                     # verified -> trade
            self.snap([mkt("A", "less", cap=50), mkt("B", "greater", floor=50)]),  # gap at 50
            self.snap([mkt("A", "less_or_equal", cap=50), mkt("B", "greater_or_equal", floor=50)]),  # overlap
            self.snap([mkt("A", "custom"), mkt("B", "custom")]),                 # unverified
            self.snap(two, mutually_exclusive=None),                            # unverified
            self.snap(two, strike_step=None, series_ticker="KXUNKNOWN"),        # unverified: no step
            self.snap(two, strike_step=None, series_ticker="KXINX"),            # table step 0.0001 -> verified
        ]
        path = os.path.join(self.tmpdir, "cov.jsonl")
        with open(path, "w") as f:
            for s in snaps:
                f.write(json.dumps(s) + "\n")
        cfg = BacktestConfig(latency_ms=0.0, half_life_ms=50.0, queue_haircut=1.0)
        harness = ReplayHarness(replay_file_path=path, config=cfg)
        summary = harness.run()
        self.assertEqual(summary["coverage_skipped"], {GAP: 1, OVERLAP: 1, UNVERIFIED: 3})
        self.assertEqual(summary["total_trades_executed"], 2)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            harness.print_report()
        self.assertIn("Coverage Skipped:        gap 1, overlap 1, unverified 3", out.getvalue())


# ------------------------------------------------------------------------------
# Live scanner gating
# ------------------------------------------------------------------------------
class LiveMockClient:
    def __init__(self, events, failing_books=()):
        self.events = events
        self.failing_books = set(failing_books)
        self.book_calls = []

    def get_mutually_exclusive_events(self, limit=50):
        return json.loads(json.dumps(self.events))

    def get_event(self, ticker):
        return next(dict(e) for e in self.events if e["event_ticker"] == ticker)

    def get_series(self, series_ticker):
        return {"ticker": series_ticker, "fee_type": "quadratic", "fee_multiplier": 1}

    def get_orderbook(self, ticker):
        self.book_calls.append(ticker)
        if ticker in self.failing_books:
            raise RuntimeError("Kalshi API HTTP 503: Service Unavailable")
        return {"orderbook_fp": {"no_dollars": [["0.8500", "100.00"]]}}  # YES asks at 0.15


def scan(client):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        main.run_live_scanner(client=client)
    return out.getvalue()


class TestLiveCoverage(unittest.TestCase):
    def test_seven_candidate_event_is_unverified_and_shows_no_profit(self):
        """Like KXNEWPOPE-70: 7 custom-strike candidates. YES asks of 0.15 each would sum to 1.05,
        but cheaper books would look like a huge 'arbitrage' - the scanner must not even fetch them."""
        pope = {"event_ticker": "KXNEWPOPE-70", "series_ticker": "KXNEWPOPE", "title": "Who will the next Pope be?",
                "mutually_exclusive": True,
                "markets": [{"ticker": f"KXNEWPOPE-70-C{i}", "strike_type": "custom"} for i in range(7)]}
        client = LiveMockClient([pope])
        text = scan(client)
        self.assertIn("[Coverage]: unverified", text)
        self.assertIn("no profit shown", text)
        self.assertNotIn("ARBITRAGE", text)
        self.assertNotIn("Net Profit", text)
        self.assertEqual(client.book_calls, [])

    def test_verified_event_is_solved(self):
        # <= 6999.9999 and >= 7000 on the KXINX 0.0001 grid: a complete 2-way split.
        ev = {"event_ticker": "KXINX-TEST", "series_ticker": "KXINX", "title": "S&P", "mutually_exclusive": True,
              "markets": [mkt("KXINX-TEST-LO", "less", cap=7000), mkt("KXINX-TEST-HI", "greater", floor=6999.9999)]}
        text = scan(LiveMockClient([ev]))
        self.assertIn("[Coverage]: verified", text)
        self.assertIn("LIVE ARBITRAGE FOUND", text)  # YES asks 0.15 + 0.15 plus fees, well under 1

    def test_failed_book_fetch_skips_event(self):
        ev = {"event_ticker": "KXINX-TEST", "series_ticker": "KXINX", "title": "S&P", "mutually_exclusive": True,
              "markets": [mkt("KXINX-TEST-LO", "less", cap=7000), mkt("KXINX-TEST-HI", "greater", floor=6999.9999)]}
        with mock.patch("main.time.sleep", lambda s: None):  # skip retry backoff
            text = scan(LiveMockClient([ev], failing_books={"KXINX-TEST-HI"}))
        self.assertIn("book fetch failed for KXINX-TEST-HI", text)
        self.assertIn("HTTP 503", text)
        self.assertNotIn("ARBITRAGE", text)
        self.assertNotIn("Implied Sum", text)


if __name__ == "__main__":
    unittest.main()

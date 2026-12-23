"""
Time to close: replay and the live scanner use each event's real time to settlement
(expected_expiration_time, else close_time) instead of a fixed horizon.
"""
import contextlib
import io
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

import main
from backtest import BacktestConfig
from feed import ReplayHarness, parse_iso_utc, time_to_close

T0 = parse_iso_utc("2026-12-22T00:00:00Z")
BOOK = {"orderbook_fp": {"no_dollars": [["0.6000", "100.00"]]}}  # YES ask 0.40 x 100


def markets(close=None, expected=None, close_b=None, expected_b=None):
    def m(ticker, strike_type, close_time, expected_time, **strikes):
        out = {"ticker": ticker, "strike_type": strike_type, "orderbook": BOOK, **strikes}
        if close_time is not None:
            out["close_time"] = close_time
        if expected_time is not None:
            out["expected_expiration_time"] = expected_time
        return out
    return [m("A", "less", close, expected, cap_strike=50),
            m("B", "greater_or_equal", close_b, expected_b, floor_strike=50)]


class TestTimeToClose(unittest.TestCase):
    def test_close_time(self):
        days, field, past = time_to_close(markets("2026-12-23T00:00:00Z", close_b="2026-12-23T12:00:00Z"), T0)
        self.assertEqual((days, field, past), (1.5, "close_time", False))  # the latest market

    def test_expected_expiration_preferred(self):
        ms = markets("2026-12-23T00:00:00Z", "2026-12-24T00:00:00Z", "2026-12-23T00:00:00Z")
        self.assertEqual(time_to_close(ms, T0), (2.0, "expected_expiration_time", False))

    def test_missing(self):
        self.assertEqual(time_to_close(markets(), T0), (None, None, False))
        self.assertEqual(time_to_close(markets("not a time"), T0), (None, None, False))

    def test_at_or_after_close(self):
        self.assertTrue(time_to_close(markets("2026-12-22T00:00:00Z"), T0)[2])   # at close
        self.assertTrue(time_to_close(markets("2026-12-21T00:00:00Z"), T0)[2])   # after
        # Trading closed, though settlement is later: still can't trade.
        self.assertTrue(time_to_close(markets("2026-12-21T00:00:00Z", "2026-12-23T00:00:00Z"), T0)[2])


class TestReplayTimeToClose(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def replay(self, *market_sets):
        path = os.path.join(self.tmpdir, "ttc.jsonl")
        with open(path, "w") as f:
            for i, ms in enumerate(market_sets):
                ms = [dict(m, ticker=f"{m['ticker']}{i}") for m in ms]  # fresh liquidity each
                f.write(json.dumps({"timestamp": T0, "event_ticker": "EV", "mutually_exclusive": True,
                                    "strike_step": 1, "strike_step_basis": "rules", "markets": ms}) + "\n")
        cfg = BacktestConfig(latency_ms=0.0, half_life_ms=50.0, queue_haircut=1.0, days_to_expiry=3.0)
        harness = ReplayHarness(replay_file_path=path, config=cfg)
        summary = harness.run()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            harness.print_report()
        return summary, out.getvalue()

    def test_close_time_present(self):
        s, text = self.replay(markets("2026-12-23T12:00:00Z"))
        self.assertEqual([t["days_to_expiry"] for t in s["trade_records"]], [1.5])
        self.assertEqual(s["expiry_notes"], [])
        self.assertNotIn("days to expiry: assumed", text)

    def test_expected_expiration_preferred(self):
        s, _ = self.replay(markets("2026-12-23T00:00:00Z", "2026-12-25T00:00:00Z"))
        self.assertEqual([t["days_to_expiry"] for t in s["trade_records"]], [3.0])

    def test_long_horizon_fails_hurdle(self):
        """
        100 each at 0.40: cost 83.36 for a payout of 100 (return 19.96%). A 15% annual hurdle
        over 2 years needs 30%, so the trade is refused; over 1 day it passes.
        """
        s, _ = self.replay(markets("2028-12-22T00:00:00Z"), markets("2026-12-23T00:00:00Z"))
        self.assertEqual([t["days_to_expiry"] for t in s["trade_records"]], [1.0])

    def test_close_time_missing_uses_config(self):
        s, text = self.replay(markets())
        self.assertEqual([t["days_to_expiry"] for t in s["trade_records"]], [3.0])
        self.assertEqual(s["expiry_notes"], ["days to expiry: assumed 3"])
        self.assertIn("Expiry Assumptions:      days to expiry: assumed 3", text)

    def test_close_time_passed_is_skipped(self):
        s, text = self.replay(markets("2026-12-21T00:00:00Z"), markets("2026-12-22T00:00:00Z"),
                              markets("2026-12-23T00:00:00Z"))
        self.assertEqual(s["past_close_skipped"], 2)
        self.assertEqual(len(s["trade_records"]), 1)
        self.assertIn("At or After Close:       2 skipped", text)


class LiveClient:
    def __init__(self, events):
        self.events = events

    def get_mutually_exclusive_events(self, limit=50):
        return json.loads(json.dumps(self.events))

    def get_event(self, ticker):
        return next(dict(e) for e in self.events if e["event_ticker"] == ticker)

    def get_series(self, series_ticker):
        return {"ticker": series_ticker, "fee_type": "quadratic", "fee_multiplier": 1}

    def get_orderbook(self, ticker):
        return BOOK


class TestLiveTimeToClose(unittest.TestCase):
    def scan(self, **times):
        ms = [{k: v for k, v in m.items() if k != "orderbook"} for m in markets(**times)]
        ev = {"event_ticker": "KXINX-T", "series_ticker": "KXINX", "title": "t", "mutually_exclusive": True,
              "markets": [dict(ms[0], cap_strike=7000), dict(ms[1], floor_strike=7000, strike_type="greater_or_equal")]}
        out = io.StringIO()
        with contextlib.redirect_stdout(out), mock.patch("main.time.time", lambda: T0):
            main.run_live_scanner(client=LiveClient([ev]))
        return out.getvalue()

    def test_uses_close_time(self):
        text = self.scan(close="2026-12-23T12:00:00Z")
        self.assertIn("[Expiry]: 1.50 days to the latest close_time", text)
        self.assertIn("PLANNED EDGE (if every leg fills)", text)

    def test_prefers_expected_expiration(self):
        text = self.scan(close="2026-12-23T00:00:00Z", expected="2026-12-24T00:00:00Z")
        self.assertIn("[Expiry]: 2.00 days to the latest expected_expiration_time", text)

    def test_long_horizon_refused(self):
        text = self.scan(close="2028-12-22T00:00:00Z")
        self.assertNotIn("PLANNED EDGE", text)

    def test_missing_assumes_default(self):
        self.assertIn("[Expiry]: days to expiry: assumed 7", self.scan())

    def test_past_close_skips(self):
        text = self.scan(close="2026-12-21T00:00:00Z")
        self.assertIn("at or after close; skipping event", text)
        self.assertNotIn("[YES Depth]", text)


if __name__ == "__main__":
    unittest.main()

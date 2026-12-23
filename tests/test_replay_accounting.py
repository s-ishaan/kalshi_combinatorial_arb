"""
Replay session accounting: used depth per (market ticker, basket, price) across snapshots,
and one capital limit for the whole session.

Unless stated, the config has latency 0 and queue haircut 1 (effective fill factor 1), and
a two-outcome event that tiles the line (verified), so every YES trade is worked by hand:
    YES ask 0.40 (from a NO bid at 0.60): 0.40 + 0.07 * 0.40 * 0.60 = 0.4168 per contract
    C contracts on each outcome: cost 2 * ceil_cent(0.4168 * C), payout C
"""
import contextlib
import io
import json
import os
import shutil
import tempfile
import unittest

from backtest import BacktestConfig
from feed import ReplayHarness


def book(no_bids=(), yes_bids=()):
    """Order book JSON from NO bids and YES bids, each [(price, qty), ...]."""
    return {"orderbook_fp": {
        "no_dollars": [[f"{p:.4f}", f"{q:.2f}"] for p, q in no_bids],
        "yes_dollars": [[f"{p:.4f}", f"{q:.2f}"] for p, q in yes_bids],
    }}


def snapshot(ts, book_a, book_b, tickers=("A", "B"), **extra):
    snap = {
        "timestamp": ts, "event_ticker": "EV", "mutually_exclusive": True,
        "strike_step": 1, "strike_step_basis": "rules",
        "markets": [
            {"ticker": tickers[0], "strike_type": "less", "cap_strike": 50, "orderbook": book_a},
            {"ticker": tickers[1], "strike_type": "greater_or_equal", "floor_strike": 50, "orderbook": book_b},
        ],
    }
    snap.update(extra)
    return snap


YES_100 = book(no_bids=[(0.60, 100)])   # YES ask 0.40 x 100


class ReplayCase(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def harness(self, snaps, cap=1000.0, **cfg):
        path = os.path.join(self.tmpdir, "acct.jsonl")
        with open(path, "w") as f:
            for snap in snaps:
                f.write(json.dumps(snap) + "\n")
        params = dict(latency_ms=0.0, half_life_ms=50.0, queue_haircut=1.0, days_to_expiry=1.0)
        params.update(cfg)
        return ReplayHarness(replay_file_path=path, config=BacktestConfig(**params), capital_cap=cap)

    def trades(self, summary):
        return [(t["timestamp"], t["basket"], t["capital_deployed"], t["planned_profit"]) for t in summary["trade_records"]]


class TestUsedDepth(ReplayCase):
    def test_unchanged_book_offers_nothing_new(self):
        """100 each at 0.40: 2 x 41.68 = 83.36 for 100 -> 16.64. Then the same book again: nothing."""
        s = self.harness([snapshot(1, YES_100, YES_100), snapshot(2, YES_100, YES_100)]).run()
        self.assertEqual(self.trades(s), [(1, "yes", 83.36, 16.64)])

    def test_added_quantity_is_available(self):
        """
        Then 150 displayed on each: used 100, so 50 available.
        50 at 0.40: 0.4168 * 50 = 20.84 per outcome -> cost 41.68, payout 50, profit 8.32.
        """
        more = book(no_bids=[(0.60, 150)])
        s = self.harness([snapshot(1, YES_100, YES_100), snapshot(2, more, more)]).run()
        self.assertEqual(self.trades(s), [(1, "yes", 83.36, 16.64), (2, "yes", 41.68, 8.32)])

    def test_reduced_quantity_clamps_used(self):
        """
        Trade 100; then 60 displayed: used = min(100, 60) = 60, available 0 -> no trade;
        then 100 again: used stays 60, so 40 available.
        40 at 0.40: 0.4168 * 40 = 16.672 -> 16.68 per outcome; cost 33.36, payout 40, profit 6.64.
        """
        fewer = book(no_bids=[(0.60, 60)])
        s = self.harness([
            snapshot(1, YES_100, YES_100), snapshot(2, fewer, fewer), snapshot(3, YES_100, YES_100),
        ]).run()
        self.assertEqual(self.trades(s), [(1, "yes", 83.36, 16.64), (3, "yes", 33.36, 6.64)])

    def test_level_that_disappears_and_returns(self):
        """
        Trade 100 at 0.40 on both. Then outcome A's level is gone (A has no asks, so no trade,
        but the snapshot is evaluated and A's used depth is dropped; B is unchanged). Then it
        returns with 100: A has 100 available but B none, so the YES basket can't trade.
        Then B's level vanishes and returns too: A was never bought again, so both now have
        100 available -> 16.64 again.
        """
        empty = book()
        s = self.harness([
            snapshot(1, YES_100, YES_100),
            snapshot(2, empty, YES_100),     # A gone
            snapshot(3, YES_100, YES_100),   # A back (fresh); B still used
            snapshot(4, YES_100, empty),     # B gone
            snapshot(5, YES_100, YES_100),   # B back (fresh); A still fresh
        ]).run()
        self.assertEqual(self.trades(s), [(1, "yes", 83.36, 16.64), (5, "yes", 83.36, 16.64)])

    def test_haircut_depth_is_used_up(self):
        """
        Queue haircut 0.5: of 100 displayed, 50 fill (2 x 20.84 = 41.68 for 50 -> 8.32), and
        used += 50 / 0.5 = 100, so the rest is lost to competitors: the same book gives nothing.
        """
        s = self.harness([snapshot(1, YES_100, YES_100), snapshot(2, YES_100, YES_100)], queue_haircut=0.5).run()
        self.assertEqual(self.trades(s), [(1, "yes", 41.68, 8.32)])

    def test_baskets_track_depth_separately(self):
        """
        A book with both sides: YES asks 0.40 (NO bids 0.60) and NO asks 0.40 / 0.45 (YES bids
        0.60 / 0.55). Both trade once (YES 16.64; NO 41.68 + 46.74 = 88.42 for 100 -> 11.58),
        then the same book again gives nothing on either side.
        """
        a = book(no_bids=[(0.60, 100)], yes_bids=[(0.60, 100)])
        b = book(no_bids=[(0.60, 100)], yes_bids=[(0.55, 100)])
        s = self.harness([snapshot(1, a, b), snapshot(2, a, b)]).run()
        self.assertEqual(self.trades(s), [(1, "yes", 83.36, 16.64), (1, "no", 88.42, 11.58)])

    def test_skipped_snapshot_leaves_state_alone(self):
        """
        An incomplete snapshot with A's level gone must not reset A's used depth, so the
        repeated book after it still offers nothing.
        """
        s = self.harness([
            snapshot(1, YES_100, YES_100),
            snapshot(2, book(), YES_100, complete=False),
            snapshot(3, YES_100, YES_100),
        ]).run()
        self.assertEqual(self.trades(s), [(1, "yes", 83.36, 16.64)])
        self.assertEqual(s["incomplete_snapshots_skipped"], 1)


class TestSessionCapital(ReplayCase):
    def test_yes_and_no_share_the_cap(self):
        """
        Cap $100. Snapshot 1 (YES only): 83.36 deployed, remaining 16.64.
        Snapshot 2 (NO only, new tickers): the NO solve gets max_capital 16.64, at an
        unrounded 0.4168 + 0.467325 = 0.884125 per set; each outcome's outlay rounds up a
        cent at most, so deployed <= 16.64 + 0.02.
        Snapshot 3 (fresh YES book): nothing left (remaining = max(0, 100 - deployed) = 0).
        """
        no_a, no_b = book(yes_bids=[(0.60, 100)]), book(yes_bids=[(0.55, 100)])
        s = self.harness([
            snapshot(1, YES_100, YES_100),
            snapshot(2, no_a, no_b, tickers=("C", "D")),
            snapshot(3, YES_100, YES_100, tickers=("E", "F")),
        ], cap=100.0).run()
        trades = self.trades(s)
        self.assertEqual([t[:2] for t in trades], [(1, "yes"), (2, "no")])
        self.assertEqual(trades[0][2:], (83.36, 16.64))
        self.assertGreater(trades[1][2], 16.0)
        self.assertLessEqual(trades[1][2], 16.64 + 0.02)
        self.assertLessEqual(s["total_capital_deployed"], 100.0 + 0.02)

    def test_unlimited_cap(self):
        s = self.harness([snapshot(1, YES_100, YES_100), snapshot(2, YES_100, YES_100, tickers=("C", "D"))],
                         cap=None).run()
        self.assertEqual(len(s["trade_records"]), 2)

    def test_consecutive_runs_are_identical(self):
        h = self.harness([
            snapshot(1, YES_100, YES_100), snapshot(2, YES_100, YES_100),
            snapshot(3, book(no_bids=[(0.60, 150)]), book(no_bids=[(0.60, 150)])),
        ], cap=120.0)
        first = h.run()
        second = h.run()
        self.assertEqual(first, second)
        self.assertEqual(len(first["trade_records"]), 2)


class TestReporting(ReplayCase):
    def test_opportunity_snapshots_episodes_and_trades_are_separate(self):
        """
        The same profitable book on snapshots 1-3 (one episode, one trade: depth is used),
        a book with no edge on 4 (YES asks 0.55: 1.10 + fees > 1), then the profitable
        book again on 5-6 (a second episode; the level returned after 4 dropped it, so
        one more trade).
        """
        flat = book(no_bids=[(0.45, 100)])   # YES ask 0.55
        s = self.harness([
            snapshot(1, YES_100, YES_100), snapshot(2, YES_100, YES_100), snapshot(3, YES_100, YES_100),
            snapshot(4, flat, flat),
            snapshot(5, YES_100, YES_100), snapshot(6, YES_100, YES_100),
        ]).run()
        self.assertEqual(s["snapshots_with_opportunity"], 5)
        self.assertEqual(s["opportunity_snapshots"], {"yes": 5, "no": 0})
        self.assertEqual(s["opportunity_episodes"], {"yes": 2, "no": 0})
        self.assertEqual([t[0] for t in self.trades(s)], [1, 5])

    def test_incomplete_snapshot_does_not_end_an_episode(self):
        s = self.harness([
            snapshot(1, YES_100, YES_100),
            snapshot(2, book(), book(), complete=False),     # skipped
            snapshot(3, YES_100, YES_100),
            snapshot(4, YES_100, YES_100, mutually_exclusive=None),  # skipped for both baskets
            snapshot(5, YES_100, YES_100),
        ]).run()
        self.assertEqual(s["opportunity_episodes"], {"yes": 1, "no": 0})
        self.assertEqual(s["snapshots_with_opportunity"], 3)
        self.assertEqual(len(s["trade_records"]), 1)

    def test_episodes_counted_per_basket(self):
        """
        Snapshot 1: YES and NO both profitable. Snapshot 2: only NO (no YES asks), so the YES
        basket is evaluated without an opportunity and its episode ends. Snapshot 3: both again.
        YES: episodes {1}, {3} -> 2. NO: {1, 2, 3} -> 1.
        """
        both_a = book(no_bids=[(0.60, 100)], yes_bids=[(0.60, 100)])
        both_b = book(no_bids=[(0.60, 100)], yes_bids=[(0.55, 100)])
        no_a, no_b = book(yes_bids=[(0.60, 100)]), book(yes_bids=[(0.55, 100)])
        s = self.harness([snapshot(1, both_a, both_b), snapshot(2, no_a, no_b), snapshot(3, both_a, both_b)]).run()
        self.assertEqual(s["opportunity_episodes"], {"yes": 2, "no": 1})
        self.assertEqual(s["opportunity_snapshots"], {"yes": 2, "no": 3})
        self.assertEqual(s["snapshots_with_opportunity"], 3)

    def test_opportunity_ignores_the_cap(self):
        # Cap 0: nothing can be bought, but the full book is still an opportunity.
        s = self.harness([snapshot(1, YES_100, YES_100)], cap=0.0).run()
        self.assertEqual(s["snapshots_with_opportunity"], 1)
        self.assertEqual(s["trade_records"], [])

    def test_net_and_session_return(self):
        """
        Trade 1: 16.64 / 83.36 = 19.9616%. Trade 2 (50 added): 8.32 / 41.68 = 19.9616%.
        Session: 24.96 / 125.04 = 19.9616%. Not annualised.
        """
        more = book(no_bids=[(0.60, 150)])
        h = self.harness([snapshot(1, YES_100, YES_100), snapshot(2, more, more)])
        s = h.run()
        self.assertEqual([round(t["planned_return"], 6) for t in s["trade_records"]], [0.199616, 0.199616])
        self.assertAlmostEqual(s["planned_session_return"], 24.96 / 125.04, places=6)
        self.assertNotIn("average_aroc", s)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            h.print_report()
        text = out.getvalue()
        self.assertIn("Session Return:          planned 19.96% (all legs fill), expected 19.96% (rho 0); not annualised", text)
        self.assertIn("|   $16.64 |   19.96% |   $16.64 |", text)
        self.assertIn("Opportunity Snapshots:   2 (YES 2, NO 0", text)
        self.assertIn("Opportunity Episodes:    YES 1, NO 0", text)
        self.assertNotIn("AROC", text)


if __name__ == "__main__":
    unittest.main()

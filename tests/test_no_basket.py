"""
Unit tests for the NO basket: buying NO on two or more outcomes of a mutually exclusive
event (solver.solve_no_basket). Expected values are worked by hand below.

Fee per contract at price P (multiplier 1): 0.07 * P * (1 - P); it is the same for a NO
at P as for a YES at 1 - P. A YES bid at b is a NO ask at 1 - b.
"""
import contextlib
import io
import json
import re
import os
import random
import shutil
import tempfile
import unittest
from unittest import mock

import main
from backtest import BacktestConfig, simulate_execution, top_of_book_edge
from feed import ReplayHarness, no_basket_allowed

from book import BookLevel, OrderBook
from solver import (
    NO_BASKET,
    YES_BASKET,
    _payout,
    solve_basket,
    solve_combinatorial_arbitrage,
    solve_no_basket,
)


def no_asks_from_yes_bids(bids, num_outcomes=3):
    """bids: {outcome: [(yes_bid_price, qty), ...]} -> NO asks."""
    book = OrderBook(num_outcomes)
    for outcome, levels in bids.items():
        for price, qty in levels:
            book.add_yes_bid(outcome, price, qty)
    return book.get_no_asks()


def solve(bids, num_outcomes=3, **kw):
    # Multiplier 1.0, no haircut or cap, 1 day to expiry.
    kw.setdefault("days_to_expiry", 1.0)
    return solve_no_basket(num_outcomes, no_asks_from_yes_bids(bids, num_outcomes), **kw)


class TestNoBasketTargets(unittest.TestCase):
    def test_three_outcomes_full_depth(self):
        """
        YES bids 0.40x100, 0.40x100, 0.35x100 -> NO asks 0.60, 0.60, 0.65, 100 each.
        Buy 100 of each: T = 300, payout = T - max N = 300 - 100 = 200.
          NO at 0.60: fee 0.07 * 0.60 * 0.40 = 0.0168/contract; 100 -> 60 + 1.68 = 61.68
          NO at 0.65: fee 0.07 * 0.65 * 0.35 = 0.015925; 100 -> 65 + 1.5925 = 66.5925 -> 66.60
          cost = 61.68 + 61.68 + 66.60 = 189.96; profit = 200 - 189.96 = 10.04
        """
        r = solve({0: [(0.40, 100)], 1: [(0.40, 100)], 2: [(0.35, 100)]})
        self.assertTrue(r["arbitrage_found"])
        self.assertEqual(r["basket"], NO_BASKET)
        self.assertAlmostEqual(r["guaranteed_payout"], 200.0, places=6)
        self.assertAlmostEqual(r["total_cost"], 189.96, places=6)
        self.assertAlmostEqual(r["net_profit"], 10.04, places=6)
        self.assertEqual(r["order_outlays"], [61.68, 61.68, 66.6])

    def test_thin_third_outcome_buys_fifty_of_each(self):
        """
        Same, but the third outcome has only 50. Per full set (one NO on each of the 3):
        cost 0.6168 + 0.6168 + 0.665925 = 1.899525, pays 2 -> profit 0.100475.
        A pair (NO on two outcomes only) costs 1.2336 and pays 1 -> loss. So 50 sets.
          NO at 0.60 x 50: 30 + 0.84 = 30.84 (twice)
          NO at 0.65 x 50: 32.5 + 0.79625 = 33.29625 -> 33.30
          cost = 30.84 + 30.84 + 33.30 = 94.98; payout = 150 - 50 = 100; profit 5.02
        """
        r = solve({0: [(0.40, 100)], 1: [(0.40, 100)], 2: [(0.35, 50)]})
        self.assertTrue(r["arbitrage_found"])
        self.assertEqual(r["contracts_per_outcome"], [50.0, 50.0, 50.0])
        self.assertAlmostEqual(r["guaranteed_payout"], 100.0, places=6)
        self.assertAlmostEqual(r["total_cost"], 94.98, places=6)
        self.assertAlmostEqual(r["net_profit"], 5.02, places=6)

    def test_third_outcome_without_bids(self):
        """
        YES bids 0.60x100, 0.55x100; the third outcome has no bids (N_2 = 0).
        NO asks 0.40 and 0.45. Buy 100 of each: T = 200, payout = 200 - 100 = 100
        (if outcome 2 or none resolves YES, both pay: 200; the worst case is 100).
          NO at 0.40: fee 0.07 * 0.40 * 0.60 = 0.0168; 100 -> 40 + 1.68 = 41.68
          NO at 0.45: fee 0.07 * 0.45 * 0.55 = 0.017325; 100 -> 45 + 1.7325 -> 46.74
          cost = 41.68 + 46.74 = 88.42; profit = 100 - 88.42 = 11.58
        """
        r = solve({0: [(0.60, 100)], 1: [(0.55, 100)]})
        self.assertTrue(r["arbitrage_found"])
        self.assertEqual(r["contracts_per_outcome"], [100.0, 100.0, 0.0])
        self.assertAlmostEqual(r["guaranteed_payout"], 100.0, places=6)
        self.assertAlmostEqual(r["total_cost"], 88.42, places=6)
        self.assertAlmostEqual(r["net_profit"], 11.58, places=6)
        self.assertEqual(r["order_outlays"], [41.68, 46.74, 0.0])

    def test_no_trade(self):
        """
        YES bids 0.40, 0.40, 0.15 -> NO asks 0.60, 0.60, 0.85.
          full set: 0.6168 + 0.6168 + (0.85 + 0.07 * 0.85 * 0.15 = 0.858925) = 2.092525 > 2
          a pair on the 0.60s: 1.2336 for a payout of 1; any pair with 0.85 is worse.
        Nothing pays, so no trade.
        """
        r = solve({0: [(0.40, 100)], 1: [(0.40, 100)], 2: [(0.15, 100)]})
        self.assertFalse(r["arbitrage_found"])
        self.assertEqual(r["net_profit"], 0.0)

    def test_needs_two_outcomes(self):
        # NO on a single outcome pays 0 when that outcome resolves YES.
        r = solve({0: [(0.90, 100)]})
        self.assertFalse(r["arbitrage_found"])

    def test_multiplier_zero_and_cap(self):
        """
        Multiplier 0: no fees. NO asks 0.60, 0.60, 0.65 per set cost 1.85, pays 2.
        Cap $92.50 -> exactly 50 sets: cost 92.50, payout 100, profit 7.50.
        """
        r = solve({0: [(0.40, 100)], 1: [(0.40, 100)], 2: [(0.35, 100)]}, fee_multiplier=0.0, max_capital=92.5)
        self.assertTrue(r["arbitrage_found"])
        self.assertAlmostEqual(r["total_fees"], 0.0, places=9)
        self.assertAlmostEqual(r["total_cost"], 92.5, places=6)
        self.assertAlmostEqual(r["net_profit"], 7.5, places=6)

    def test_order_rounding_rejects_thin_edge(self):
        """
        Two outcomes, 1 contract each, multiplier 0.1. YES bids 0.55, 0.46 -> NO asks 0.45, 0.54.
          unrounded: 0.45 + 0.1*0.07*0.45*0.55 (0.0017325) + 0.54 + 0.1*0.07*0.54*0.46 (0.0017388)
                     = 0.9934713 < payout 1, so the LP buys one of each
          rounded per order: 0.4517325 -> 0.46, 0.5417388 -> 0.55; cost 1.01 > 1 -> rejected
        """
        r = solve({0: [(0.55, 1)], 1: [(0.46, 1)]}, num_outcomes=2, fee_multiplier=0.1)
        self.assertFalse(r["arbitrage_found"])
        # Without fees the same book is a trade: 0.99 for 1, profit 0.01.
        r = solve({0: [(0.55, 1)], 1: [(0.46, 1)]}, num_outcomes=2, fee_multiplier=0.0)
        self.assertTrue(r["arbitrage_found"])
        self.assertAlmostEqual(r["net_profit"], 0.01, places=6)

    def test_dispatch(self):
        levels = [BookLevel(0, 0.30, 10), BookLevel(1, 0.30, 10)]
        self.assertEqual(solve_basket(YES_BASKET, 2, levels)["basket"], YES_BASKET)
        self.assertEqual(solve_basket(NO_BASKET, 2, levels)["basket"], NO_BASKET)
        self.assertEqual(
            solve_basket(YES_BASKET, 2, levels)["net_profit"],
            solve_combinatorial_arbitrage(2, levels)["net_profit"],
        )
        with self.assertRaises(ValueError):
            solve_basket("maybe", 2, levels)


class TestNoBasketPayoutBruteForce(unittest.TestCase):
    @staticmethod
    def realized(contracts, yes_outcome):
        """Pays 1 per NO contract on every outcome that did not resolve YES."""
        return sum(n for m, n in enumerate(contracts) if m != yes_outcome)

    def test_payout_formula_against_every_result(self):
        rng = random.Random(7)
        for _ in range(500):
            M = rng.randint(2, 6)
            contracts = [rng.choice([0, 0, rng.randint(1, 100)]) for _ in range(M)]
            # Every possible result: one outcome resolves YES, or none does (None).
            results = [self.realized(contracts, s) for s in list(range(M)) + [None]]
            self.assertEqual(_payout(NO_BASKET, contracts), min(results), contracts)
            self.assertEqual(results[-1], sum(contracts))  # none resolves YES pays T

    def test_solved_baskets_pay_at_least_the_payout_in_every_result(self):
        rng = random.Random(11)
        found = 0
        for _ in range(60):
            M = rng.randint(2, 5)
            bids = {
                m: [(round(rng.uniform(0.05, 0.70), 2), rng.randint(1, 80)) for _ in range(rng.randint(0, 2))]
                for m in range(M)
            }
            r = solve(bids, num_outcomes=M)
            if not r["arbitrage_found"]:
                continue
            found += 1
            contracts = r["contracts_per_outcome"]
            worst = min(self.realized(contracts, s) for s in list(range(M)) + [None])
            self.assertAlmostEqual(r["guaranteed_payout"], worst, places=6)
            self.assertGreater(worst - r["total_cost"], 0)
        self.assertGreater(found, 0)  # the random books include some trades


class TestGatingAndEdges(unittest.TestCase):
    def test_no_basket_allowed(self):
        for status in ("verified", "assumed", "gap", "unverified"):
            self.assertEqual(no_basket_allowed(True, status), (True, None))
        self.assertEqual(no_basket_allowed(True, "overlap"), (False, "overlap"))
        for me in (False, None, "true"):
            self.assertEqual(no_basket_allowed(me, "verified"), (False, "not_mutually_exclusive"))

    def test_top_of_book_edges(self):
        """
        YES asks 0.40 and 0.45 (best per outcome; deeper 0.50 ignored):
          1 - (0.40 + 0.0168) - (0.45 + 0.017325) = 0.115875
        NO asks 0.40 and 0.45 = YES bids 0.60 and 0.55:
          (0.60 - 0.0168) + (0.55 - 0.017325) - 1 = 0.115875
        """
        levels = [BookLevel(0, 0.40, 10), BookLevel(0, 0.50, 10), BookLevel(1, 0.45, 10)]
        self.assertAlmostEqual(top_of_book_edge("yes", levels, 2), 0.115875, places=9)
        self.assertAlmostEqual(top_of_book_edge("no", levels, 2), 0.115875, places=9)
        # YES needs every outcome; NO needs two outcomes whose bid exceeds its fee.
        self.assertIsNone(top_of_book_edge("yes", levels, 3))
        self.assertIsNotNone(top_of_book_edge("no", levels, 3))
        self.assertIsNone(top_of_book_edge("no", [BookLevel(0, 0.40, 10)], 3))  # one outcome only
        # An outcome counts only if its bid exceeds its fee. With multiplier 20 the fee at a
        # 0.30 bid is 20 * 0.07 * 0.30 * 0.70 = 0.294 < 0.30 (counts); at a 0.20 bid it is
        # 20 * 0.07 * 0.20 * 0.80 = 0.224 > 0.20 (excluded), leaving one outcome -> None.
        self.assertIsNotNone(top_of_book_edge("no", [BookLevel(0, 0.70, 1), BookLevel(1, 0.70, 1)], 2, 20.0))
        self.assertIsNone(top_of_book_edge("no", [BookLevel(0, 0.70, 1), BookLevel(1, 0.80, 1)], 2, 20.0))

    def test_simulate_execution_applies_same_haircut_to_no_basket(self):
        """
        Third target book with haircut 0.5 and no latency: 50 NO at 0.40 and 0.45.
          41.68 / 2 = 20.84; 0.45 x 50: 22.5 + 0.86625 = 23.36625 -> 23.37
          cost 44.21, payout 100 - 50 = 50, PnL 5.79
        """
        levels = no_asks_from_yes_bids({0: [(0.60, 100)], 1: [(0.55, 100)]})
        cfg = BacktestConfig(latency_ms=0.0, half_life_ms=50.0, queue_haircut=0.5, days_to_expiry=1.0)
        sim = simulate_execution(levels, 3, cfg, basket="no")
        self.assertTrue(sim["executed"])
        self.assertEqual(sim["basket"], "no")
        self.assertAlmostEqual(sim["guaranteed_payout"], 50.0, places=4)
        self.assertAlmostEqual(sim["capital_deployed"], 44.21, places=4)
        self.assertAlmostEqual(sim["net_pnl"], 5.79, places=4)
        # The same levels as YES asks: the YES basket needs all 3 outcomes -> no trade.
        self.assertFalse(simulate_execution(levels, 3, cfg)["executed"])


def mkt(ticker, strike_type, floor=None, cap=None, book=None):
    return {"ticker": ticker, "strike_type": strike_type, "floor_strike": floor, "cap_strike": cap,
            "orderbook": book}


# YES bids 0.60 and 0.55 -> NO asks 0.40 and 0.45 (no YES asks at all).
NO_BOOK_A = {"orderbook_fp": {"yes_dollars": [["0.6000", "100.00"]]}}
NO_BOOK_B = {"orderbook_fp": {"yes_dollars": [["0.5500", "100.00"]]}}
# NO bids 0.60 on each -> YES asks 0.40 (no YES bids).
YES_BOOK = {"orderbook_fp": {"no_dollars": [["0.6000", "100.00"]]}}


class TestReplayNoBasket(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def replay(self, snaps):
        path = os.path.join(self.tmpdir, "no.jsonl")
        with open(path, "w") as f:
            for i, snap in enumerate(snaps):
                # Own tickers per snapshot: each book is fresh liquidity.
                snap = dict(snap, markets=[dict(m, ticker=f"{m['ticker']}{i}") for m in snap["markets"]])
                f.write(json.dumps({"timestamp": 1000.0 + i, "event_ticker": "EV", "strike_step": 1,
                                    "strike_step_basis": "rules", **snap}) + "\n")
        cfg = BacktestConfig(latency_ms=0.0, half_life_ms=50.0, queue_haircut=1.0, days_to_expiry=1.0)
        harness = ReplayHarness(replay_file_path=path, config=cfg)
        summary = harness.run()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            harness.print_report()
        return summary, out.getvalue()

    def test_gating(self):
        """
        Each NO trade is the third target: NO asks 0.40 and 0.45, 100 each -> $11.58
        (41.68 + 46.74 = 88.42 for a payout of 100).
        """
        tiled = [mkt("A", "less", cap=50, book=NO_BOOK_A), mkt("B", "greater_or_equal", floor=50, book=NO_BOOK_B)]
        custom = [mkt("A", "custom", book=NO_BOOK_A), mkt("B", "custom", book=NO_BOOK_B)]
        gap = [mkt("A", "less", cap=50, book=NO_BOOK_A), mkt("B", "greater", floor=50, book=NO_BOOK_B)]
        overlap = [mkt("A", "less_or_equal", cap=50, book=NO_BOOK_A),
                   mkt("B", "greater_or_equal", floor=50, book=NO_BOOK_B)]
        summary, text = self.replay([
            {"mutually_exclusive": True, "markets": tiled},     # verified: NO trades
            {"mutually_exclusive": True, "markets": custom},    # unverified: YES refused, NO trades
            {"mutually_exclusive": True, "markets": gap},       # gap: YES refused, NO trades
            {"mutually_exclusive": True, "markets": overlap},   # overlap: both refused
            {"mutually_exclusive": False, "markets": tiled},    # not ME: both refused
            {"markets": tiled},                                 # ME missing: both refused
        ])
        nb = summary["no_basket"]
        self.assertEqual(nb["snapshots"], 3)
        self.assertEqual(nb["refused"], {"overlap": 1, "not_mutually_exclusive": 2})
        self.assertEqual(nb["trades"], 3)
        self.assertAlmostEqual(nb["planned_profit"], 3 * 11.58, places=4)
        self.assertAlmostEqual(nb["capital_deployed"], 3 * 88.42, places=4)
        self.assertEqual([t["basket"] for t in summary["trade_records"]], ["no"] * 3)
        self.assertEqual([t["coverage_status"] for t in summary["trade_records"]],
                         ["verified", "unverified", "gap"])
        # The YES counters still describe YES eligibility: 1 verified, gap 1, overlap 1, unverified 3.
        self.assertEqual(summary["by_coverage"]["verified"]["snapshots"], 1)
        self.assertEqual(summary["coverage_skipped"], {"gap": 1, "overlap": 1, "unverified": 3})
        self.assertEqual(summary["by_set"]["yes_verified"]["trades"], 0)
        # NO edge: (0.60 - 0.0168) + (0.55 - 0.017325) - 1 = 0.115875 on all 3 NO snapshots.
        e = summary["top_of_book_edges"]["no"]
        self.assertAlmostEqual(e["best"], 0.115875, places=6)
        self.assertEqual((e["positive_snapshots"], e["snapshots_with_edge"]), (3, 3))
        self.assertIsNone(summary["top_of_book_edges"]["yes_verified"]["best"])  # no YES asks
        self.assertIn("NO basket:    3 trades, $265.26 locked, planned profit (all legs fill) $34.74", text)
        self.assertIn("(NO basket: relies on at most one YES)", text)
        self.assertIn("NO basket:    +$0.1159 at 1970-01-01 00:16:40; positive in 3 of 3 snapshots", text)
        self.assertIn("refused: overlap 1, not mutually exclusive 2", text)

    def test_both_baskets_on_one_snapshot_reported_separately(self):
        """
        One verified snapshot with YES asks 0.40/0.40 (from NO bids 0.60) and NO asks
        0.40/0.45 (from YES bids 0.60/0.55): different liquidity, so both trade.
          YES: 100 each at 0.40 -> 2 x 41.68 = 83.36 for 100 -> 16.64
          NO:  88.42 for 100 -> 11.58
        """
        book_a = {"orderbook_fp": {"no_dollars": [["0.6000", "100.00"]], "yes_dollars": [["0.6000", "100.00"]]}}
        book_b = {"orderbook_fp": {"no_dollars": [["0.6000", "100.00"]], "yes_dollars": [["0.5500", "100.00"]]}}
        tiled = [mkt("A", "less", cap=50, book=book_a), mkt("B", "greater_or_equal", floor=50, book=book_b)]
        summary, text = self.replay([{"mutually_exclusive": True, "markets": tiled}])
        self.assertAlmostEqual(summary["by_set"]["yes_verified"]["planned_profit"], 16.64, places=4)
        self.assertAlmostEqual(summary["by_set"]["no"]["planned_profit"], 11.58, places=4)
        self.assertEqual(summary["by_set"]["yes_assumed"]["trades"], 0)
        self.assertEqual(summary["total_trades_executed"], 2)
        self.assertIn("YES verified: 1 trades, $83.36 locked, planned profit (all legs fill) $16.64", text)
        self.assertIn("| YES verified", text)
        self.assertIn("| NO", text)


class LiveClient:
    def __init__(self, events, books):
        self.events, self.books = events, books
        self.book_calls, self.limits = [], []

    def get_mutually_exclusive_events(self, limit=50):
        self.limits.append(limit)
        return json.loads(json.dumps(self.events))

    def get_event(self, ticker):
        return next(dict(e) for e in self.events if e["event_ticker"] == ticker)

    def get_series(self, series_ticker):
        return {"ticker": series_ticker, "fee_type": "quadratic", "fee_multiplier": 1}

    def get_orderbook(self, ticker):
        self.book_calls.append(ticker)
        return self.books[ticker]


def scan(client, limit=5, **kwargs):
    # Haircut 1.0 so the hand-worked full-book targets apply; other assumptions at their defaults.
    kwargs.setdefault("config", main.assumed_config(queue_haircut=1.0))
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        main.run_live_scanner(limit=limit, client=client, **kwargs)
    return out.getvalue()


class TestLiveNoBasket(unittest.TestCase):
    BOOKS = {"E-A": NO_BOOK_A, "E-B": NO_BOOK_B}

    def event(self, **kw):
        ev = {"event_ticker": "E", "series_ticker": "KXUNKNOWN", "title": "t", "mutually_exclusive": True,
              "markets": [{"ticker": "E-A", "strike_type": "custom"}, {"ticker": "E-B", "strike_type": "custom"}]}
        ev.update(kw)
        return ev

    def test_unverified_event_allowed_for_no_refused_for_yes(self):
        text = scan(LiveClient([self.event()], self.BOOKS))
        self.assertIn("[Coverage]: unverified", text)
        self.assertIn("YES basket not evaluated", text)
        self.assertIn("*** PLANNED EDGE (if every leg fills); NO basket: relies on at most one YES ***", text)
        # Third target; 7 days still clears the hurdle. NO asks 0.40 and 0.45 x 100:
        #   leg A 40.00 + 0.07*100*0.40*0.60 = 41.68; leg B 45.00 + 0.07*100*0.45*0.55 = 46.7325 -> 46.74
        #   payout 200 - 100 = 100; cost 88.42; planned profit 11.58
        self.assertIn("Planned Payout: $100.00 | Planned Cost: $88.42 | Planned Profit: $11.58 (2 legs)", text)
        # No NO bids to unwind into and a lone NO leg's worst case is 0, so one filled leg loses its outlay.
        # p = 0.680395: rho 0  p^2*11.58 - p(1-p)*(41.68 + 46.74) = 5.3608 - 19.2277 = -13.87
        #               rho 1  p*11.58 = 7.88; P(loss) = 2p(1-p) = 0.435; break-even p = 88.42/100 = 0.884
        self.assertIn("Expected P&L: -$13.87 (rho 0), -$2.99 (rho 0.5), $7.88 (rho 1) | P(loss) 0.435 (rho 0)", text)
        self.assertIn("Break-even Leg Fill p (rho 0): 0.884", text)
        self.assertIn("[!] NEGATIVE EXPECTED P&L at rho 0", text)
        self.assertNotIn("ARBITRAGE", text.upper())
        self.assertNotIn("RISK-FREE", text.upper())

    def test_not_mutually_exclusive_refuses_both(self):
        for me in (False, None):
            with self.subTest(mutually_exclusive=me):
                client = LiveClient([self.event(mutually_exclusive=me)], self.BOOKS)
                text = scan(client)
                self.assertIn("NO basket not evaluated: mutually_exclusive is not true", text)
                self.assertEqual(client.book_calls, [])
                self.assertNotIn("Net:", text)

    def test_overlap_refuses_no(self):
        markets = [{"ticker": "E-A", "strike_type": "less_or_equal", "cap_strike": 50},
                   {"ticker": "E-B", "strike_type": "greater_or_equal", "floor_strike": 50}]
        ev = self.event(series_ticker="KXINX", markets=markets)
        client = LiveClient([ev], self.BOOKS)
        text = scan(client)
        self.assertIn("[Coverage]: overlap", text)
        self.assertIn("NO basket not evaluated: coverage found an overlap", text)
        self.assertEqual(client.book_calls, [])

    def test_limit_is_passed_through(self):
        client = LiveClient([], {})
        scan(client, limit=50)
        self.assertEqual(client.limits, [50])
        with mock.patch("sys.argv", ["main.py", "--mode", "live", "--limit", "12"]), \
                mock.patch("main.run_live_scanner") as run:
            main.main()
        self.assertEqual(run.call_args.kwargs["limit"], 12)
        self.assertIsNone(run.call_args.kwargs["event"])

    def test_event_option_scans_one_event(self):
        client = LiveClient([self.event()], self.BOOKS)
        client.get_mutually_exclusive_events = None  # must not be called
        text = scan(client, event="E")
        self.assertIn("Scanning event E:", text)
        self.assertIn("[1] E: t", text)
        with mock.patch("sys.argv", ["main.py", "--mode", "live", "--event", "KXINX-X", "--capital", "50"]), \
                mock.patch("main.run_live_scanner") as run:
            main.main()
        self.assertEqual(run.call_args.kwargs["event"], "KXINX-X")
        self.assertEqual(run.call_args.kwargs["capital"], 50.0)

    def test_capital_applies_per_event(self):
        # Two identical events, $50 each: both plans are capped at $50 (+ at most $0.01 per outcome).
        ev2 = self.event(event_ticker="E2", markets=[{"ticker": "E-A", "strike_type": "custom"},
                                                     {"ticker": "E-B", "strike_type": "custom"}])
        text = scan(LiveClient([self.event(), ev2], self.BOOKS), capital=50.0)
        costs = re.findall(r"Planned Cost: \$([\d.]+)", text)
        self.assertEqual(len(costs), 2)
        for c in costs:
            self.assertLessEqual(float(c), 50.02)
            self.assertGreater(float(c), 49.0)
        self.assertIn("Capital limit per event: $50.00", text)


class FakeHttp(main.KalshiPublicClient):
    """Serves /events pages from a list, recording the queries."""
    def __init__(self, pages):
        super().__init__()
        self.pages, self.queries = pages, []

    def _get(self, endpoint):
        self.queries.append(endpoint)
        return self.pages[len(self.queries) - 1]


def me_event(i, me=True, n=2):
    return {"event_ticker": f"E{i}", "mutually_exclusive": me, "markets": [{"ticker": f"E{i}-{k}"} for k in range(n)]}


class TestEventPaging(unittest.TestCase):
    def test_limit_counts_mutually_exclusive_events_across_pages(self):
        pages = [
            {"events": [me_event(1), me_event(2, me=False), me_event(3, n=1)], "cursor": "c1"},
            {"events": [me_event(4, me=False)], "cursor": "c 2"},
            {"events": [me_event(5), me_event(6), me_event(7)], "cursor": "c3"},
        ]
        client = FakeHttp(pages)
        found = client.get_mutually_exclusive_events(limit=3)
        self.assertEqual([e["event_ticker"] for e in found], ["E1", "E5", "E6"])
        self.assertEqual(len(client.queries), 3)
        self.assertNotIn("cursor", client.queries[0])
        self.assertIn("&cursor=c1", client.queries[1])
        self.assertIn("&cursor=c%202", client.queries[2])

    def test_stops_when_cursor_ends(self):
        client = FakeHttp([{"events": [me_event(1)], "cursor": ""}])
        self.assertEqual(len(client.get_mutually_exclusive_events(limit=10)), 1)
        self.assertEqual(len(client.queries), 1)

    def test_stops_after_twenty_pages(self):
        client = FakeHttp([{"events": [me_event(i, me=False)], "cursor": f"c{i}"} for i in range(30)])
        self.assertEqual(client.get_mutually_exclusive_events(limit=5), [])
        self.assertEqual(len(client.queries), 20)


if __name__ == "__main__":
    unittest.main()

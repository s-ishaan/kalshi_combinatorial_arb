"""
Unit tests for the NO basket: buying NO on two or more outcomes of a mutually exclusive
event (solver.solve_no_basket). Expected values are worked by hand below.

Fee per contract at price P (multiplier 1): 0.07 * P * (1 - P); it is the same for a NO
at P as for a YES at 1 - P. A YES bid at b is a NO ask at 1 - b.
"""
import itertools
import random
import unittest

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


if __name__ == "__main__":
    unittest.main()

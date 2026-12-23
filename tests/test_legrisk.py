"""
Leg risk model (legrisk.py): sizing on haircut depth, all-or-nothing legs, hold vs unwind,
exact enumeration vs Monte Carlo, and break-even fill probability.

Defaults: latency 25 ms, half-life 45 ms -> p = 0.5 ** (25 / 45) = 0.680395; queue
haircut 0.75; unwind slippage $0.01; multiplier 1.
"""
import json
import math
import os
import unittest

import numpy as np

from book import ContractType, OrderBook
from feed import parse_kalshi_orderbook
from legrisk import (
    Leg,
    LegRiskModel,
    floor_to,
    leg_fill_probability,
    legs_from_plan,
    plan_basket,
    session_distribution,
    unwind_leg,
)

P = leg_fill_probability(25.0, 45.0)
FIXTURE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "synthetic_replay_sp500.jsonl")


def synthetic_model(line_idx, max_capital, **kw):
    snap = json.loads(open(FIXTURE).read().splitlines()[line_idx])
    m = len(snap["markets"])
    book = OrderBook(m)
    for i, market in enumerate(snap["markets"]):
        parse_kalshi_orderbook(book, i, market["orderbook"])
    plan = plan_basket(book.get_canonical_asks(), m, "yes", 0.75, days_to_expiry=1.0, max_capital=max_capital)
    legs = legs_from_plan(plan, book.get_bids(ContractType.YES))
    return plan, LegRiskModel(legs, "yes", m, plan["net_profit"], plan["total_cost"], 0.75, **kw)


def no_basket_model(**kw):
    """YES bids .60/.55/.30 (NO asks .40/.45/.70) and NO bids .38/.43/.68, 100 each, haircut 1."""
    book = OrderBook(3)
    for i, (yes_bid, no_bid) in enumerate(((0.60, 0.38), (0.55, 0.43), (0.30, 0.68))):
        book.add_yes_bid(i, yes_bid, 100)
        book.add_synthetic_no_bid(i, no_bid, 100)
    plan = plan_basket(book.get_no_asks(), 3, "no", 1.0, days_to_expiry=1.0)
    legs = legs_from_plan(plan, book.get_bids(ContractType.NO))
    return plan, LegRiskModel(legs, "no", 3, plan["net_profit"], plan["total_cost"], 1.0, **kw)


class TestBasics(unittest.TestCase):
    def test_fill_probability(self):
        self.assertAlmostEqual(P, 0.680395, places=6)
        self.assertEqual(leg_fill_probability(0.0, 45.0), 1.0)
        self.assertAlmostEqual(leg_fill_probability(45.0, 45.0), 0.5)
        with self.assertRaises(ValueError):
            leg_fill_probability(10.0, 0.0)

    def test_floor_to(self):
        self.assertEqual(floor_to(13.442025), 13.44)
        self.assertEqual(floor_to(2.04), 2.04)          # float noise does not drop a cent
        self.assertEqual(floor_to(0.1 + 0.2), 0.3)
        self.assertEqual(floor_to(0.009), 0.0)

    def test_unwind_leg(self):
        """
        187.5 YES contracts into YES bids 0.20 x 100, haircut 0.75, slippage 0.01:
          usable 75 at 0.19: 75 * 0.19 = 14.25, fee 0.07 * 75 * 0.19 * 0.81 = 0.807975
          proceeds floor(14.25 - 0.807975 = 13.442025) = 13.44
          unsold 112.5, marked at 0.19: 21.375 - 0.07 * 112.5 * 0.19 * 0.81 (1.2119625)
          = 20.1630375 -> 20.16
        """
        u = unwind_leg(187.5, [(0.20, 100)], 0.75)
        self.assertEqual(u, {"sold": 75.0, "proceeds": 13.44, "unsold": 112.5, "marked": 20.16})

    def test_unwind_best_bid_first_and_no_bid(self):
        """
        50 contracts into bids 0.30 x 20 and 0.50 x 40 (haircut 1): 40 at 0.49 first, then 10 at 0.29.
          40 * 0.49 = 19.60, fee 0.07 * 40 * 0.49 * 0.51 = 0.69972
          10 * 0.29 = 2.90,  fee 0.07 * 10 * 0.29 * 0.71 = 0.14413
          proceeds floor(22.50 - 0.84385 = 21.65615) = 21.65
        """
        self.assertEqual(unwind_leg(50, [(0.30, 20), (0.50, 40)], 1.0)["proceeds"], 21.65)
        self.assertEqual(unwind_leg(50, [], 1.0), {"sold": 0.0, "proceeds": 0.0, "unsold": 50.0, "marked": 0.0})
        # A bid at or below the slippage sells for 0.
        self.assertEqual(unwind_leg(10, [(0.01, 10)], 1.0)["proceeds"], 0.0)


class TestSyntheticTrades(unittest.TestCase):
    def test_1505(self):
        """
        Planned on 0.75 x displayed depth with the $500 session cap: 187.5 contracts per
        outcome, outlays 39.60 + 87.63 + 52.83 = 180.06, payout 187.5, planned 7.44.
        Worst case (legs 2 and 3 fill): unwind 31.70 + 47.55 + 17.04 + 25.56 = 121.85 against
        87.63 + 52.83 = 140.46 -> -18.61; if the unsold contracts are worth 0:
        31.70 + 17.04 - 140.46 = -91.72.
        """
        plan, model = synthetic_model(5, 500.0)
        self.assertEqual(plan["contracts_per_outcome"], [187.5, 187.5, 187.5])
        self.assertAlmostEqual(model.planned_cost, 180.06, places=6)
        self.assertAlmostEqual(model.planned_profit, 7.44, places=6)
        d0 = model.distribution(P, 0.0)
        self.assertAlmostEqual(d0["expected_pnl"], -6.65, delta=0.01)
        self.assertAlmostEqual(model.distribution(P, 0.5)["expected_pnl"], -0.79, delta=0.01)
        self.assertAlmostEqual(model.distribution(P, 1.0)["expected_pnl"], 5.06, delta=0.01)
        # Every partial fill loses: P(loss) = 1 - p^3 - (1 - p)^3.
        self.assertAlmostEqual(d0["p_loss"], 1 - P ** 3 - (1 - P) ** 3, places=9)
        self.assertAlmostEqual(d0["p_loss"], 0.652, delta=0.001)
        self.assertAlmostEqual(d0["p_all_fill"], P ** 3, places=9)
        self.assertAlmostEqual(d0["worst_case"], -18.61, places=6)
        self.assertAlmostEqual(d0["worst_case_unsold_zero"], -91.72, places=6)
        self.assertAlmostEqual(model.break_even_p(), 0.877, delta=0.001)

    def test_1515(self):
        _, model = synthetic_model(15, 500.0 - 180.06)
        self.assertAlmostEqual(model.planned_cost, 132.70, places=6)
        self.assertAlmostEqual(model.planned_profit, 2.30, places=6)
        self.assertAlmostEqual(model.distribution(P, 0.0)["expected_pnl"], -6.87, delta=0.01)
        self.assertAlmostEqual(model.distribution(P, 0.5)["expected_pnl"], -2.65, delta=0.01)
        self.assertAlmostEqual(model.distribution(P, 1.0)["expected_pnl"], 1.56, delta=0.01)
        self.assertAlmostEqual(model.distribution(P, 0.0)["p_loss"], 0.652, delta=0.001)
        self.assertAlmostEqual(model.break_even_p(), 0.949, delta=0.001)

    def test_rho_one_is_all_or_nothing(self):
        _, model = synthetic_model(5, 500.0)
        d = model.distribution(P, 1.0)
        self.assertAlmostEqual(d["expected_pnl"], P * model.planned_profit, places=9)
        self.assertAlmostEqual(d["p_loss"], 0.0, places=12)

    def test_zero_latency_expected_equals_planned(self):
        _, model = synthetic_model(5, 500.0)
        for rho in (0.0, 0.5, 1.0):
            d = model.distribution(leg_fill_probability(0.0, 45.0), rho)
            self.assertAlmostEqual(d["expected_pnl"], model.planned_profit, places=9)
            self.assertEqual(d["p_all_fill"], 1.0)

    def test_session(self):
        """Trades independent: expected P&L adds up exactly; P(loss) is simulated."""
        _, m1 = synthetic_model(5, 500.0)
        _, m2 = synthetic_model(15, 500.0 - 180.06)
        s0 = session_distribution([m1.distribution(P, 0.0), m2.distribution(P, 0.0)])
        self.assertAlmostEqual(s0["planned_profit"], 9.74, places=6)
        self.assertAlmostEqual(s0["expected_pnl"], -13.52, delta=0.01)
        self.assertAlmostEqual(s0["p_loss"], 0.814, delta=0.01)
        s5 = session_distribution([m1.distribution(P, 0.5), m2.distribution(P, 0.5)])
        self.assertAlmostEqual(s5["expected_pnl"], -3.45, delta=0.01)
        s1 = session_distribution([m1.distribution(P, 1.0), m2.distribution(P, 1.0)])
        self.assertAlmostEqual(s1["expected_pnl"], 6.63, delta=0.01)
        # Same seed, same output.
        again = session_distribution([m1.distribution(P, 0.0), m2.distribution(P, 0.0)])
        self.assertEqual(s0, again)


class TestNoBasket(unittest.TestCase):
    def test_targets(self):
        """
        Planned: NO on all three, 100 each: outlays 41.68 + 46.74 + 71.47 = 159.89, payout
        300 - 100 = 200, planned 40.11.
        Only legs 1 and 2 fill: hold pays at worst 200 - 100 = 100 for 88.42 -> +11.58;
        unwinding them (NO bids .38 / .43 less slippage, less fees) would lose, so hold.
        """
        plan, model = no_basket_model()
        self.assertAlmostEqual(model.planned_profit, 40.11, places=6)
        self.assertAlmostEqual(model.planned_cost, 159.89, places=6)
        two = model.outcome((True, True, False))
        self.assertEqual(two["choice"], "hold")
        self.assertAlmostEqual(two["pnl"], 11.58, places=6)
        d0 = model.distribution(P, 0.0)
        self.assertAlmostEqual(d0["expected_pnl"], 9.37, delta=0.01)
        self.assertAlmostEqual(model.distribution(P, 1.0)["expected_pnl"], 27.29, delta=0.01)
        self.assertAlmostEqual(d0["p_loss"], 0.504, delta=0.001)

    def test_unwind_chosen_when_better(self):
        # Only leg 3 (NO at 0.70) fills: hold pays at worst 0 (outcome 3 YES) -> -71.47;
        # unwind into the 0.68 NO bid recovers most of it.
        _, model = no_basket_model()
        one = model.outcome((False, False, True))
        self.assertEqual(one["choice"], "unwind")
        self.assertGreater(one["pnl"], -71.47)


class TestMonteCarlo(unittest.TestCase):
    def test_monte_carlo_matches_exact(self):
        """Forcing Monte Carlo (max_exact_legs=0) agrees with enumeration within 4 standard errors."""
        _, exact = synthetic_model(5, 500.0)
        _, mc = synthetic_model(5, 500.0, max_exact_legs=0, mc_paths=40_000, seed=7)
        self.assertTrue(exact.exact)
        self.assertFalse(mc.exact)
        for rho in (0.0, 0.5, 1.0):
            de, dm = exact.distribution(P, rho), mc.distribution(P, rho)
            values, probs = de["support"]
            sd = math.sqrt(float(probs @ (values - de["expected_pnl"]) ** 2))
            se = sd / math.sqrt(40_000)
            self.assertLess(abs(dm["expected_pnl"] - de["expected_pnl"]), 4 * se + 1e-9, rho)
            se_p = math.sqrt(de["p_loss"] * (1 - de["p_loss"]) / 40_000)
            self.assertLess(abs(dm["p_loss"] - de["p_loss"]), 4 * se_p + 1e-9, rho)
            self.assertTrue(dm["method"].startswith("monte_carlo"))

    def test_same_seed_same_output(self):
        _, a = synthetic_model(5, 500.0, max_exact_legs=0, seed=3)
        _, b = synthetic_model(5, 500.0, max_exact_legs=0, seed=3)
        da, db = a.distribution(P, 0.3), b.distribution(P, 0.3)
        self.assertEqual({k: v for k, v in da.items() if k != "support"},
                         {k: v for k, v in db.items() if k != "support"})

    def test_more_than_twelve_legs_uses_monte_carlo(self):
        legs = [Leg(i, 10.0, 0.5, [(0.03, 10)]) for i in range(13)]  # 13 YES legs at $0.05/contract
        model = LegRiskModel(legs, "yes", 13, planned_profit=3.5, planned_cost=6.5, queue_haircut=1.0)
        self.assertFalse(model.exact)
        d = model.distribution(P, 0.0)
        self.assertEqual(d["method"], "monte_carlo (10000 paths, seed 20261223)")
        self.assertAlmostEqual(d["p_all_fill"], P ** 13, delta=0.01)

    def test_break_even_none(self):
        legs = [Leg(0, 1.0, 0.6, []), Leg(1, 1.0, 0.6, [])]
        model = LegRiskModel(legs, "yes", 2, planned_profit=-0.2, planned_cost=1.2, queue_haircut=1.0)
        self.assertIsNone(model.break_even_p())

    def test_rho_validation(self):
        _, model = synthetic_model(5, 500.0)
        with self.assertRaises(ValueError):
            model.distribution(P, 1.5)

    def test_percentiles(self):
        """At rho = 0 the 95th percentile is the planned profit (P(all fill) = 0.315 > 5%)."""
        _, model = synthetic_model(5, 500.0)
        d = model.distribution(P, 0.0)
        self.assertAlmostEqual(d["p95"], model.planned_profit, places=6)
        self.assertAlmostEqual(d["p5"], d["worst_case"], places=6)
        values, probs = d["support"]
        self.assertAlmostEqual(float(probs.sum()), 1.0, places=12)
        self.assertTrue(np.all(probs >= 0))


if __name__ == "__main__":
    unittest.main()

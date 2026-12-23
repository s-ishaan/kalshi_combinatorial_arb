"""
Unit tests for solver.py (LP optimizer, marginal values, budget constraints).
"""
import unittest
from book import BookLevel
from solver import solve_combinatorial_arbitrage


class TestSolver(unittest.TestCase):
    def test_two_outcome_arbitrage(self):
        """Asks at 0.40 and 0.40 (sum=0.80) must trigger an arbitrage."""
        levels = [
            BookLevel(outcome_idx=0, price=0.40, quantity=100.0),
            BookLevel(outcome_idx=1, price=0.40, quantity=100.0),
        ]
        res = solve_combinatorial_arbitrage(
            num_outcomes=2,
            levels=levels,
            fee_multiplier=1.0,
            days_to_expiry=1.0,
        )
        self.assertTrue(res["arbitrage_found"])
        self.assertAlmostEqual(res["guaranteed_payout"], 100.0, places=2)
        # Fee per contract at P=0.40: 0.07 * 0.40 * 0.60 = 0.0168
        # Fill fee: 100 * 0.0168 = 1.680000 (already a multiple of $0.000001)
        # Order outlay per outcome: 100 * 0.40 + 1.68 = 41.68 (already a whole cent)
        # Total cost: 2 * 41.68 = 83.36;  profit: 100 - 83.36 = 16.64
        self.assertAlmostEqual(res["total_cost"], 83.36, places=6)
        self.assertAlmostEqual(res["total_fees"], 3.36, places=6)
        self.assertAlmostEqual(res["net_profit"], 16.64, places=6)
        self.assertEqual(res["allocations"], [100.0, 100.0])

    def test_no_arbitrage_when_sum_exceeds_one(self):
        """Asks at 0.55 and 0.55 (sum=1.10) must reject arbitrage."""
        levels = [
            BookLevel(outcome_idx=0, price=0.55, quantity=100.0),
            BookLevel(outcome_idx=1, price=0.55, quantity=100.0),
        ]
        res = solve_combinatorial_arbitrage(num_outcomes=2, levels=levels)
        self.assertFalse(res["arbitrage_found"])
        self.assertEqual(res["net_profit"], 0.0)
        self.assertEqual(res["total_cost"], 0.0)
        self.assertEqual(res["allocations"], [0.0, 0.0])

    def test_missing_outcome_rejection(self):
        """If liquidity exists for only 1 of 2 outcomes, no hedge is possible."""
        levels = [
            BookLevel(outcome_idx=0, price=0.30, quantity=100.0),
        ]
        res = solve_combinatorial_arbitrage(num_outcomes=2, levels=levels)
        self.assertFalse(res["arbitrage_found"])
        self.assertEqual(res["guaranteed_payout"], 0.0)

    def test_budget_constraint_prioritizes_cheap_liquidity(self):
        """When budget is capped, solver must consume the 0.38 tier before the 0.46 tier."""
        levels = [
            BookLevel(outcome_idx=0, price=0.38, quantity=50.0),  # level 0
            BookLevel(outcome_idx=0, price=0.46, quantity=100.0), # level 1
            BookLevel(outcome_idx=1, price=0.38, quantity=50.0),  # level 2
            BookLevel(outcome_idx=1, price=0.46, quantity=100.0), # level 3
        ]
        # Fee at 0.38: 0.07 * 0.38 * 0.62 = 0.016492 -> effective price 0.396492.
        # LP cost of all 50 cheap contracts in both outcomes: 50 * 0.396492 * 2 = $39.6492.
        res = solve_combinatorial_arbitrage(
            num_outcomes=2,
            levels=levels,
            fee_multiplier=1.0,
            max_capital=39.6492,
        )
        self.assertTrue(res["arbitrage_found"])
        # After rounding, per outcome: fill fee 50 * 0.016492 = 0.824600;
        # outlay 50 * 0.38 + 0.8246 = 19.8246 -> rounded up to 19.83.
        # Total 2 * 19.83 = 39.66, which exceeds the $39.6492 cap by $0.0108:
        # allowed, since it is under one balance_precision ($0.01) per outcome ($0.02).
        self.assertAlmostEqual(res["total_cost"], 39.66, places=6)
        self.assertLessEqual(res["total_cost"], 39.6492 + 2 * 0.01)
        self.assertAlmostEqual(res["net_profit"], 50.0 - 39.66, places=6)
        # Should allocate 50 to level 0 & 2, and 0 to level 1 & 3
        self.assertAlmostEqual(res["allocations"][0], 50.0, places=2)
        self.assertAlmostEqual(res["allocations"][1], 0.0, places=2)
        self.assertAlmostEqual(res["allocations"][2], 50.0, places=2)
        self.assertAlmostEqual(res["allocations"][3], 0.0, places=2)

    def test_marginal_values_sum_to_one_without_binding_hurdle(self):
        """Stationarity on t: the payout-floor duals sum to 1 + hurdle dual, so 1 when the hurdle is slack."""
        levels = [
            BookLevel(outcome_idx=0, price=0.30, quantity=100.0),
            BookLevel(outcome_idx=1, price=0.30, quantity=100.0),
            BookLevel(outcome_idx=2, price=0.30, quantity=100.0),
        ]
        res = solve_combinatorial_arbitrage(
            num_outcomes=3,
            levels=levels,
            fee_multiplier=1.0,
        )
        self.assertTrue(res["arbitrage_found"])
        marginal_values = res.get("marginal_values", [])
        self.assertEqual(len(marginal_values), 3)
        self.assertAlmostEqual(sum(marginal_values), 1.0, places=6)
        self.assertNotIn("state_prices", res)


if __name__ == "__main__":
    unittest.main()


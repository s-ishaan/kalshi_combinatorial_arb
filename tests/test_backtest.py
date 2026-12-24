"""
Unit tests for backtest.py (Execution realism, queue haircuts, latency decay, capacity curves).
"""
import unittest
from book import BookLevel
from backtest import BacktestConfig, simulate_execution, generate_capacity_curve


class TestBacktest(unittest.TestCase):
    def test_latency_sets_fill_probability_not_size(self):
        """
        45ms latency with 45ms half-life -> leg fill probability p = 0.50, reported only.
        Sizing uses the 0.80 queue haircut alone: 100 * 0.80 = 80 contracts per outcome.
        Per outcome: fill fee 80 * 0.07 * 0.40 * 0.60 = 1.344; outlay 32 + 1.344 = 33.344
        -> rounded up to 33.35. Cost 2 * 33.35 = 66.70; planned PnL 80 - 66.70 = 13.30.
        """
        config = BacktestConfig(
            latency_ms=45.0,
            half_life_ms=45.0,
            queue_haircut=0.80,
            fee_multiplier=1.0,
            days_to_expiry=1.0,
        )
        levels = [
            BookLevel(outcome_idx=0, price=0.40, quantity=100.0),
            BookLevel(outcome_idx=1, price=0.40, quantity=100.0),
        ]
        res = simulate_execution(levels, 2, config)
        self.assertTrue(res["executed"])
        self.assertAlmostEqual(res["leg_fill_probability"], 0.50, places=6)
        self.assertAlmostEqual(res["sizing_factor"], 0.80, places=6)
        self.assertAlmostEqual(res["guaranteed_payout"], 80.0, places=4)
        self.assertAlmostEqual(res["capital_deployed"], 66.70, places=4)
        self.assertAlmostEqual(res["net_pnl"], 13.30, places=4)
        # Latency changes nothing about size.
        fast = simulate_execution(levels, 2, BacktestConfig(latency_ms=0.0, queue_haircut=0.80, days_to_expiry=1.0))
        self.assertEqual(fast["capital_deployed"], res["capital_deployed"])

    def test_config_validation(self):
        # Negative latency
        with self.assertRaises(ValueError):
            BacktestConfig(latency_ms=-5.0)

        # Zero half-life
        with self.assertRaises(ValueError):
            BacktestConfig(half_life_ms=0.0)

        # Invalid queue haircut (outside 0..1)
        with self.assertRaises(ValueError):
            BacktestConfig(queue_haircut=1.5)

        # Correlation outside 0..1, negative slippage
        with self.assertRaises(ValueError):
            BacktestConfig(leg_correlation=1.2)
        with self.assertRaises(ValueError):
            BacktestConfig(unwind_slippage=-0.01)

        # Negative fee multiplier, non-positive balance precision
        with self.assertRaises(ValueError):
            BacktestConfig(fee_multiplier=-1.0)
        with self.assertRaises(ValueError):
            BacktestConfig(balance_precision=0.0)

    def test_capacity_curve_marginal_decay(self):
        """
        As capital cap increases, marginal AROC must be non-increasing.

        Caps are chosen at whole-contract fills so every value can be worked out by hand
        (fee M=1, balance precision $0.01, 1 day to expiry, AROC = PnL / cost * 365):
          Effective prices: 0.38 + 0.07*0.38*0.62 = 0.396492;  0.44 + 0.07*0.44*0.56 = 0.457248
          Cap 23.78952 = 30 * 2 * 0.396492 -> 30 cheap per outcome.
              Outlay per outcome: 11.40 + 30*0.016492 (0.49476) = 11.89476 -> 11.90
              Cost 23.80, PnL 30 - 23.80 = 6.20, AROC 6.20/23.80*365 = 95.0840x
          Cap 69.51432 = 23.78952 + 50 * 2 * 0.457248 -> plus 50 @ 0.44 per outcome.
              Outlay: 11.89476 + 22.00 + 50*0.017248 (0.8624) = 34.75716 -> 34.76
              Cost 69.52, PnL 80 - 69.52 = 10.48
              Marginal: (10.48 - 6.20) / (69.52 - 23.80) * 365 = 4.28/45.72*365 = 34.1689x
          Cap 200 (does not bind) -> whole book, 130 per outcome.
              Outlay: 11.89476 + 44.00 + 100*0.017248 (1.7248) = 57.61956 -> 57.62
              Cost 115.24, PnL 130 - 115.24 = 14.76
              Marginal: (14.76 - 10.48) / (115.24 - 69.52) * 365 = 4.28/45.72*365 = 34.1689x
        """
        levels = [
            BookLevel(outcome_idx=0, price=0.38, quantity=30.0),
            BookLevel(outcome_idx=0, price=0.44, quantity=100.0),
            BookLevel(outcome_idx=1, price=0.38, quantity=30.0),
            BookLevel(outcome_idx=1, price=0.44, quantity=100.0),
        ]
        config = BacktestConfig(latency_ms=0.0, queue_haircut=1.0, days_to_expiry=1.0)
        caps = [23.78952, 69.51432, 200.0]
        curve = generate_capacity_curve(levels, 2, config, caps)

        self.assertEqual(len(curve), 3)
        self.assertEqual([round(s["capital_deployed"], 2) for s in curve], [23.80, 69.52, 115.24])
        self.assertEqual([round(s["net_pnl"], 2) for s in curve], [6.20, 10.48, 14.76])
        marginal_arocs = [step["marginal_aroc"] for step in curve]
        self.assertAlmostEqual(marginal_arocs[0], 95.0840, places=2)
        self.assertAlmostEqual(curve[0]["aroc"], 95.0840, places=2)
        self.assertAlmostEqual(marginal_arocs[1], 34.1689, places=2)
        self.assertAlmostEqual(marginal_arocs[2], 34.1689, places=2)

        # The first step has highest marginal AROC, which then decays
        self.assertGreater(marginal_arocs[0], marginal_arocs[1])
        self.assertGreaterEqual(marginal_arocs[1] + 1e-9, marginal_arocs[2])


if __name__ == "__main__":
    unittest.main()


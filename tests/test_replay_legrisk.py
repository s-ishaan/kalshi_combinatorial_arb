"""
Leg risk in replay, the benchmark and the CLI. Defaults: latency 25 ms, half-life 45 ms
(p = 0.680395), queue haircut 0.75, unwind slippage $0.01, session capital $500.
"""
import contextlib
import io
import os
import unittest
from unittest import mock

import main
from feed import ReplayHarness

FIXTURE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "synthetic_replay_sp500.jsonl")


def replay(capital=500.0, **cfg):
    h = ReplayHarness(replay_file_path=FIXTURE, config=main.assumed_config(**cfg), capital_cap=capital)
    summary = h.run()
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        h.print_report()
    return summary, out.getvalue()


class TestSyntheticReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary, cls.text = replay()

    def test_counts_unchanged(self):
        s = self.summary
        self.assertEqual(s["snapshots_with_opportunity"], 8)
        self.assertEqual(s["opportunity_episodes"], {"yes": 2, "no": 0})
        self.assertEqual(s["total_trades_executed"], 2)

    def test_trades(self):
        t1, t2 = self.summary["trade_records"]
        self.assertEqual((t1["iso_time"], t1["capital_deployed"], t1["planned_profit"]), ("2024-10-30 15:05:00", 180.06, 7.44))
        self.assertEqual((t2["iso_time"], t2["capital_deployed"], t2["planned_profit"]), ("2024-10-30 15:15:00", 132.70, 2.30))
        self.assertAlmostEqual(t1["expected_pnl"], -6.65, delta=0.01)
        self.assertAlmostEqual(t2["expected_pnl"], -6.87, delta=0.01)
        self.assertAlmostEqual(t1["p_loss"], 0.652, delta=0.001)
        self.assertAlmostEqual(t1["worst_case"], -18.61, places=4)
        self.assertAlmostEqual(t1["worst_case_unsold_zero"], -91.72, places=4)
        self.assertAlmostEqual(t1["break_even_p"], 0.877, delta=0.001)
        self.assertAlmostEqual(t2["break_even_p"], 0.949, delta=0.001)
        self.assertAlmostEqual(t1["leg_fill_probability"], 0.680395, places=6)
        # Negative expected P&L is flagged, not skipped.
        self.assertTrue(t1["negative_ev"] and t2["negative_ev"])
        self.assertEqual(self.summary["negative_ev_trades"], 2)

    def test_session(self):
        s = self.summary
        self.assertAlmostEqual(s["planned_profit"], 9.74, places=4)
        self.assertAlmostEqual(s["total_capital_deployed"], 312.76, places=4)
        risk = s["session_leg_risk"]
        self.assertAlmostEqual(risk[0.0]["expected_pnl"], -13.52, delta=0.01)
        self.assertAlmostEqual(risk[0.5]["expected_pnl"], -3.45, delta=0.01)
        self.assertAlmostEqual(risk[1.0]["expected_pnl"], 6.63, delta=0.01)
        self.assertAlmostEqual(risk[0.0]["p_loss"], 0.814, delta=0.01)
        self.assertAlmostEqual(risk[0.0]["worst_case"], -18.61 - 14.53, places=4)

    def test_labels(self):
        text = self.text
        self.assertIn("Leg Fill Probability (assumed): 68.04% per leg (latency 25 ms, half-life 45 ms)", text)
        self.assertIn("planned profit (all legs fill) $9.74, expected P&L -$13.52 (rho 0)", text)
        self.assertIn("NEGATIVE EXPECTED P&L", text)
        self.assertIn("2 with negative expected P&L, flagged", text)
        self.assertNotIn("Execution Fill Rate", text)
        self.assertNotIn("realized", text.lower())
        self.assertIn("queue haircut 0.75, leg correlation 0, unwind slippage $0.01, session capital $500.00", text)

    def test_same_seed_same_output(self):
        again, text = replay()
        self.assertEqual(again, self.summary)
        self.assertEqual(text, self.text)

    def test_chosen_rho(self):
        s, text = replay(leg_correlation=0.5)
        self.assertAlmostEqual(s["trade_records"][0]["expected_pnl"], -0.79, delta=0.01)
        self.assertIn("expected P&L", text)
        self.assertIn("(rho 0.5)", text)

    def test_state_independent_of_fills(self):
        """A far lower fill probability changes the risk, not the plan, used depth or locked capital."""
        slow, _ = replay(latency_ms=200.0)
        self.assertEqual(
            [(t["iso_time"], t["capital_deployed"], t["planned_profit"]) for t in slow["trade_records"]],
            [(t["iso_time"], t["capital_deployed"], t["planned_profit"]) for t in self.summary["trade_records"]],
        )
        # p = 0.5 ** (200 / 45) = 0.046: legs rarely fill, so risk changes but the plan does not.
        self.assertLess(slow["trade_records"][0]["p_all_fill"], self.summary["trade_records"][0]["p_all_fill"])
        self.assertNotEqual(slow["expected_pnl"], self.summary["expected_pnl"])
        self.assertEqual(slow["total_capital_deployed"], self.summary["total_capital_deployed"])

    def test_zero_latency_expected_equals_planned(self):
        s, _ = replay(latency_ms=0.0)
        for t in s["trade_records"]:
            self.assertAlmostEqual(t["expected_pnl"], t["planned_profit"], places=6)
        self.assertEqual(s["negative_ev_trades"], 0)


class TestBenchmark(unittest.TestCase):
    def test_benchmark_leg_risk(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            main.run_benchmark()
        text = out.getvalue()
        self.assertIn("Planned Cost:              $179.50", text)
        self.assertIn("Planned Profit (all legs fill): $8.00", text)
        self.assertIn("Break-even Leg Fill p (rho 0): 0.902", text)
        self.assertIn("   0 |   -$10.17 |   0.652 |", text)
        self.assertIn(" 0.5 |    -$2.37 |", text)
        self.assertIn("   1 |     $5.44 |   0.000 |", text)
        self.assertIn("Capacity Curve & Market Impact Analysis (assumes all legs fill)", text)
        self.assertIn("Planned Net Profit:      $10.67 (full displayed book, all legs fill)", text)
        self.assertIn("Resting YES bids (for unwinding)", text)
        self.assertNotIn("realized", text.lower())
        self.assertNotIn("Risk-Free Profit", text)


class TestCli(unittest.TestCase):
    def run_main(self, *args):
        with mock.patch("sys.argv", ["main.py", *args]), \
                mock.patch("main.run_replay") as run_replay, mock.patch("main.run_benchmark") as run_benchmark:
            main.main()
        return run_replay, run_benchmark

    def test_options_reach_replay(self):
        run_replay, _ = self.run_main("--mode", "replay", "--latency-ms", "10", "--half-life-ms", "40",
                                      "--queue-haircut", "0.5", "--leg-correlation", "0.3",
                                      "--unwind-slippage", "0.02", "--capital", "150")
        (dataset,), kwargs = run_replay.call_args
        cfg = kwargs["config"]
        self.assertEqual((cfg.latency_ms, cfg.half_life_ms, cfg.queue_haircut, cfg.leg_correlation, cfg.unwind_slippage),
                         (10.0, 40.0, 0.5, 0.3, 0.02))
        self.assertEqual(kwargs["capital"], 150.0)

    def test_defaults_and_no_limit(self):
        run_replay, _ = self.run_main("--mode", "replay", "--capital", "0")
        kwargs = run_replay.call_args.kwargs
        self.assertIsNone(kwargs["capital"])
        cfg = kwargs["config"]
        self.assertEqual((cfg.latency_ms, cfg.half_life_ms, cfg.queue_haircut, cfg.leg_correlation, cfg.unwind_slippage),
                         (25.0, 45.0, 0.75, 0.0, 0.01))

    def test_options_reach_benchmark(self):
        _, run_benchmark = self.run_main("--mode", "benchmark", "--leg-correlation", "1")
        self.assertEqual(run_benchmark.call_args.args[0].leg_correlation, 1.0)

    def test_invalid_correlation_rejected(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.run_main("--mode", "replay", "--leg-correlation", "1.5")


if __name__ == "__main__":
    unittest.main()

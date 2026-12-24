"""
Unit tests for scripts/edge_summary.py on a small made-up recording.
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import edge_summary


def snapshot(ts, asks, bids, **extra):
    """Two or more markets with one level a side; None leaves that side empty."""
    markets = [
        {"orderbook": {"orderbook_fp": {
            "no_dollars": [] if ask is None else [[f"{1 - ask:.4f}", "10.00"]],
            "yes_dollars": [] if bid is None else [[f"{bid:.4f}", "10.00"]],
        }}}
        for ask, bid in zip(asks, bids)
    ]
    return {"timestamp": ts, "complete": True, "fee_type": "quadratic", "fee_multiplier": 1.0,
            "markets": markets, **extra}


FLAT = ([0.55, 0.55], [0.45, 0.45])       # YES -0.10, NO -0.10
YES_SMALL = ([0.49, 0.50], [0.45, 0.45])  # YES +0.01 before fees, negative after
YES_BIG = ([0.40, 0.40], [0.35, 0.35])    # YES +0.20 before fees, +0.1664 after
NO_BIG = ([0.65, 0.65], [0.60, 0.60])     # NO +0.20 before fees, +0.1664 after
ZERO = ([0.70, 0.30], [0.70, 0.30])       # both exactly 0 up to float noise


class TestEdgeSummary(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "recording.jsonl")

    def summarize(self, *lines):
        with open(self.path, "w", encoding="utf-8") as f:
            for line in lines:
                f.write((line if isinstance(line, str) else json.dumps(line)) + "\n")
        return edge_summary.summarize_recording(self.path)

    def test_made_up_recording(self):
        incomplete = snapshot(30.0, *YES_BIG, complete=False)
        incomplete["markets"][0]["orderbook"] = None
        s = self.summarize(
            snapshot(0.0, *FLAT),
            snapshot(10.0, *YES_SMALL),
            snapshot(20.0, *YES_BIG),
            '{"timestamp": 25.0, "mark',
            incomplete,
            snapshot(40.0, *YES_SMALL),
            snapshot(100.0, *NO_BIG),
            snapshot(3600.0, *YES_BIG),
        )
        self.assertEqual((s["snapshots"], s["incomplete"], s["malformed"]), (7, 1, 1))
        self.assertAlmostEqual(s["hours"], 1.0)
        self.assertAlmostEqual(s["longest_gap_sec"], 3500.0)

        before = s["edges"]["yes", "before"]
        self.assertAlmostEqual(before["best"], 0.20)
        self.assertAlmostEqual(before["median"], 0.01)  # -0.30 -0.10 0.01 0.01 0.20 0.20
        self.assertEqual((before["positive"], before["snapshots_with_edge"]), (4, 6))
        # 10 s to 40 s, across the skipped lines; then a single snapshot (0 s).
        self.assertEqual((before["runs"], before["longest_run_sec"]), (2, 30.0))

        after = s["edges"]["yes", "after"]
        self.assertAlmostEqual(after["best"], 0.20 - 2 * 0.07 * 0.4 * 0.6)
        self.assertEqual((after["positive"], after["runs"], after["longest_run_sec"]), (2, 2, 0.0))

        no = s["edges"]["no", "before"]
        self.assertAlmostEqual(no["best"], 0.20)
        self.assertAlmostEqual(no["median"], -0.10)
        self.assertEqual((no["positive"], no["runs"], no["longest_run_sec"]), (1, 1, 0.0))
        self.assertAlmostEqual(s["edges"]["no", "after"]["best"], 0.20 - 2 * 0.07 * 0.4 * 0.6)

    def test_zero_edge_is_not_positive(self):
        edges = self.summarize(snapshot(0.0, *ZERO))["edges"]
        for basket in ("yes", "no"):
            self.assertAlmostEqual(edges[basket, "before"]["best"], 0.0)
            self.assertEqual(edges[basket, "before"]["positive"], 0)

    def test_missing_side_has_no_edge_and_ends_a_run(self):
        s = self.summarize(
            snapshot(0.0, *YES_BIG),
            snapshot(10.0, [0.40, None], [0.35, None]),
            snapshot(20.0, *YES_BIG),
        )
        yes = s["edges"]["yes", "before"]
        self.assertEqual((yes["snapshots_with_edge"], yes["runs"], yes["longest_run_sec"]), (2, 2, 0.0))
        self.assertEqual(s["edges"]["no", "before"]["snapshots_with_edge"], 2)

    def test_fee_settings(self):
        s = self.summarize(snapshot(0.0, *YES_BIG, fee_multiplier=2.0))
        self.assertAlmostEqual(s["edges"]["yes", "after"]["best"], 0.20 - 4 * 0.07 * 0.4 * 0.6)
        self.assertEqual(s["fee_notes"], [])

        s = self.summarize(snapshot(0.0, *YES_BIG, fee_type=None, fee_multiplier=None))
        self.assertAlmostEqual(s["edges"]["yes", "after"]["best"], 0.20 - 2 * 0.07 * 0.4 * 0.6)
        self.assertIn("fee multiplier: assumed 1.0", s["fee_notes"])

        s = self.summarize(snapshot(0.0, *YES_BIG, fee_type="flat"))
        self.assertAlmostEqual(s["edges"]["yes", "before"]["best"], 0.20)
        self.assertIsNone(s["edges"]["yes", "after"]["best"])

    def test_report_prints_even_when_empty(self):
        for lines in ([], [snapshot(0.0, *YES_BIG)]):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                edge_summary.print_summary(self.path, self.summarize(*lines))
            self.assertIn("Longest gap:", out.getvalue())


if __name__ == "__main__":
    unittest.main()

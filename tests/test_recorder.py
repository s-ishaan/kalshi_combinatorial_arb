"""
Unit tests for the live recorder (record_event_snapshots) with a mocked Kalshi client,
and for source-based replay headings.
"""
import contextlib
import io
import json
import os
import shutil
import tempfile
import unittest

import main
from backtest import BacktestConfig
from feed import (
    KalshiHTTPError,
    ReplayHarness,
    dataset_source_label,
    default_recording_path,
    record_event_snapshots,
)

# Two markets with NO bids at 0.60 -> YES asks at 0.40 each (basket = 0.80, an arbitrage).
BOOK = {"orderbook_fp": {"no_dollars": [["0.6000", "100.00"]], "yes_dollars": [["0.3000", "10.00"]]}}

EVENT = {
    "event_ticker": "TEST-EVENT",
    "series_ticker": "TEST",
    "title": "Test Event",
    "mutually_exclusive": True,
    "markets": [
        {
            "ticker": "TEST-EVENT-T50",
            "yes_sub_title": "49 or below",
            "close_time": "2026-12-23T04:59:00Z",
            "strike_type": "less",
            "cap_strike": 50,
        },
        {
            "ticker": "TEST-EVENT-B50",
            "yes_sub_title": "50 or above",
            "close_time": "2026-12-23T04:59:00Z",
            "strike_type": "greater_or_equal",
            "floor_strike": 50,
        },
    ],
}


class FakeClock:
    """Deterministic clock: sleep() advances time instead of blocking."""

    def __init__(self, start=1_000_000.0):
        self.now = start
        self.sleeps = []

    def time(self):
        return self.now

    def sleep(self, sec):
        self.sleeps.append(sec)
        self.now += sec


class MockClient:
    """
    Mock KalshiPublicClient. failures maps a market ticker to a list of exceptions to
    raise, one per call, before succeeding; the value "always" fails every call.
    Each book fetch takes fetch_sec of fake time.
    """

    def __init__(self, clock, failures=None, fetch_sec=0.5):
        self.clock = clock
        self.failures = {k: (v if v == "always" else list(v)) for k, v in (failures or {}).items()}
        self.fetch_sec = fetch_sec
        self.book_calls = {}

    def get_event(self, event_ticker):
        return json.loads(json.dumps(EVENT))

    def get_orderbook(self, ticker):
        self.book_calls[ticker] = self.book_calls.get(ticker, 0) + 1
        self.clock.now += self.fetch_sec
        pending = self.failures.get(ticker)
        if pending == "always":
            raise RuntimeError(f"Failed to connect to Kalshi API: timed out ({ticker})")
        if pending:
            raise pending.pop(0)
        return json.loads(json.dumps(BOOK))


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class TestRecorder(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.clock = FakeClock()

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def record(self, client, path, count, interval=60.0):
        return record_event_snapshots(
            "TEST-EVENT",
            num_snapshots=count,
            interval_sec=interval,
            output_path=path,
            client=client,
            sleep_fn=self.clock.sleep,
            time_fn=self.clock.time,
            verbose=False,
        )

    def test_appends_and_creates_folder(self):
        """Recording appends to an existing file (never overwrites) and creates missing folders."""
        path = os.path.join(self.tmpdir, "nested", "dir", "rec.jsonl")
        self.record(MockClient(self.clock), path, count=2)
        self.record(MockClient(self.clock), path, count=1)

        rows = read_jsonl(path)
        self.assertEqual(len(rows), 3)
        self.assertLess(rows[0]["timestamp"], rows[1]["timestamp"])
        self.assertLess(rows[1]["timestamp"], rows[2]["timestamp"])

        snap = rows[0]
        self.assertEqual(snap["source"], "kalshi_live")
        self.assertEqual(snap["event_ticker"], "TEST-EVENT")
        self.assertEqual(snap["series_ticker"], "TEST")
        self.assertIs(snap["mutually_exclusive"], True)
        self.assertIs(snap["complete"], True)
        self.assertEqual(snap["timestamp"], snap["started_at"])
        self.assertGreater(snap["ended_at"], snap["started_at"])

        m0, m1 = snap["markets"]
        self.assertEqual(m0["subtitle"], "49 or below")
        self.assertEqual(m0["strike_type"], "less")
        self.assertIsNone(m0["floor_strike"])  # missing in the API -> null
        self.assertEqual(m0["cap_strike"], 50)
        self.assertEqual(m1["floor_strike"], 50)
        self.assertIsNone(m1["cap_strike"])
        self.assertEqual(m0["close_time"], "2026-12-23T04:59:00Z")
        self.assertEqual(m0["orderbook"], BOOK)
        self.assertIsNotNone(m0["fetched_at"])
        self.assertAlmostEqual(snap["fetch_spread_sec"], m1["fetched_at"] - m0["fetched_at"])

    def test_retry_then_success(self):
        """A book that fails (including HTTP 429) is retried with backoff and then saved."""
        path = os.path.join(self.tmpdir, "rec.jsonl")
        client = MockClient(self.clock, failures={
            "TEST-EVENT-T50": [
                KalshiHTTPError("Kalshi API HTTP 429: Too Many Requests", status=429),
                RuntimeError("Failed to connect to Kalshi API: timed out"),
            ],
        })
        summary = self.record(client, path, count=1)

        self.assertEqual(client.book_calls["TEST-EVENT-T50"], 3)
        self.assertEqual(self.clock.sleeps[:2], [1.0, 2.0])  # exponential backoff
        snap = read_jsonl(path)[0]
        self.assertIs(snap["complete"], True)
        self.assertEqual(snap["markets"][0]["orderbook"], BOOK)
        self.assertIsNone(snap["markets"][0]["error"])
        self.assertEqual(snap["markets"][0]["attempts"], 3)
        self.assertEqual(summary["incomplete"], 0)

    def test_retry_after_header_is_respected(self):
        """A 429 with Retry-After waits at least that long before retrying."""
        path = os.path.join(self.tmpdir, "rec.jsonl")
        client = MockClient(self.clock, failures={
            "TEST-EVENT-T50": [KalshiHTTPError("HTTP 429", status=429, retry_after_sec=5.0)],
        })
        self.record(client, path, count=1)
        self.assertEqual(self.clock.sleeps[0], 5.0)

    def test_permanent_failure_marks_incomplete_and_continues(self):
        """After 3 retries a book is saved as null with its error; recording keeps going."""
        path = os.path.join(self.tmpdir, "rec.jsonl")
        client = MockClient(self.clock, failures={"TEST-EVENT-B50": "always"})
        summary = self.record(client, path, count=2)

        rows = read_jsonl(path)
        self.assertEqual(len(rows), 2)
        self.assertEqual(client.book_calls["TEST-EVENT-B50"], 8)  # 2 snapshots x (1 + 3 retries)
        for snap in rows:
            self.assertIs(snap["complete"], False)
            ok, failed = snap["markets"]
            self.assertEqual(ok["orderbook"], BOOK)
            self.assertIsNone(failed["orderbook"])
            self.assertIsNone(failed["fetched_at"])
            self.assertIn("timed out", failed["error"])
            self.assertEqual(failed["attempts"], 4)
        self.assertEqual(summary["snapshots_saved"], 2)
        self.assertEqual(summary["incomplete"], 2)

    def test_interval_is_start_to_start(self):
        """Fetch time does not add drift: snapshot starts stay on a fixed grid."""
        path = os.path.join(self.tmpdir, "rec.jsonl")
        client = MockClient(self.clock, fetch_sec=7.0)  # 2 books -> 14s per snapshot
        summary = self.record(client, path, count=4, interval=60.0)

        starts = [r["started_at"] for r in read_jsonl(path)]
        gaps = [b - a for a, b in zip(starts, starts[1:])]
        self.assertEqual(gaps, [60.0, 60.0, 60.0])
        self.assertAlmostEqual(summary["max_fetch_spread_sec"], 7.0)
        self.assertEqual(summary["late_starts"], 0)

    def test_keyboard_interrupt_exits_cleanly(self):
        """Ctrl-C stops the recording, keeps saved snapshots and returns a summary."""
        path = os.path.join(self.tmpdir, "rec.jsonl")
        clock = self.clock

        def sleep_then_interrupt(sec):
            if clock.sleeps:
                raise KeyboardInterrupt
            clock.sleep(sec)

        summary = record_event_snapshots(
            "TEST-EVENT", num_snapshots=None, interval_sec=60.0, output_path=path,
            client=MockClient(clock), sleep_fn=sleep_then_interrupt, time_fn=clock.time,
            verbose=False,
        )
        self.assertTrue(summary["interrupted"])
        self.assertEqual(summary["snapshots_saved"], 2)
        self.assertEqual(len(read_jsonl(path)), 2)

    def test_default_path(self):
        # 2024-10-30 15:00:00 UTC
        self.assertEqual(
            default_recording_path("KXINX-24OCT30", now=1730300400.0),
            os.path.join("data", "recorded", "KXINX-24OCT30_2024-10-30.jsonl"),
        )

    def test_replay_skips_incomplete_snapshot(self):
        """ReplayHarness skips and counts complete: false snapshots of a recording."""
        path = os.path.join(self.tmpdir, "rec.jsonl")
        self.record(MockClient(self.clock), path, count=1)
        self.record(MockClient(self.clock, failures={"TEST-EVENT-B50": "always"}), path, count=1)

        cfg = BacktestConfig(latency_ms=10.0, half_life_ms=50.0, queue_haircut=1.0)
        harness = ReplayHarness(replay_file_path=path, config=cfg)
        summary = harness.run()
        self.assertEqual(summary["total_snapshots"], 2)
        self.assertEqual(summary["incomplete_snapshots_skipped"], 1)
        self.assertEqual(summary["total_trades_executed"], 1)


class TestReplayHeadings(unittest.TestCase):
    """Both replay headings come from the snapshots' "source" key, never the filename."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def write(self, name, sources):
        path = os.path.join(self.tmpdir, name)
        with open(path, "w", encoding="utf-8") as f:
            for i, src in enumerate(sources):
                snap = {"timestamp": 1000.0 + i, "markets": [
                    {"ticker": "A", "orderbook": BOOK}, {"ticker": "B", "orderbook": BOOK},
                ]}
                if src is not None:
                    snap["source"] = src
                f.write(json.dumps(snap) + "\n")
        return path

    def headings(self, path):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            main.run_replay(path)
        text = out.getvalue()
        engine = [l for l in text.splitlines() if "BASKET ARBITRAGE ENGINE -" in l]
        report = [l for l in text.splitlines() if "EXECUTION REPORT" in l]
        self.assertEqual(len(engine), 1)
        self.assertEqual(len(report), 1)
        return engine[0].strip(), report[0].strip()

    def test_synthetic_heading(self):
        # Filename deliberately misleading: the key decides.
        path = self.write("kalshi_recording.jsonl", ["synthetic", "synthetic"])
        self.assertEqual(
            self.headings(path),
            ("MUTUALLY EXCLUSIVE BASKET ARBITRAGE ENGINE - SYNTHETIC FIXTURE REPLAY",
             "SYNTHETIC FIXTURE REPLAY - EXECUTION REPORT"),
        )

    def test_kalshi_recording_heading(self):
        path = self.write("synthetic_replay.jsonl", ["kalshi_live", "kalshi_live"])
        self.assertEqual(
            self.headings(path),
            ("MUTUALLY EXCLUSIVE BASKET ARBITRAGE ENGINE - KALSHI RECORDING REPLAY",
             "KALSHI RECORDING REPLAY - EXECUTION REPORT"),
        )

    def test_unknown_source_heading(self):
        for name, sources in [
            ("synthetic_missing.jsonl", [None, None]),
            ("mixed.jsonl", ["synthetic", "kalshi_live"]),
            ("partly_missing.jsonl", ["kalshi_live", None]),
            ("other.jsonl", ["polymarket", "polymarket"]),
        ]:
            with self.subTest(name=name):
                path = self.write(name, sources)
                self.assertEqual(
                    self.headings(path),
                    ("MUTUALLY EXCLUSIVE BASKET ARBITRAGE ENGINE - UNKNOWN SOURCE REPLAY",
                     "UNKNOWN SOURCE REPLAY - EXECUTION REPORT"),
                )

    def test_bundled_fixture_is_synthetic(self):
        repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.assertEqual(
            dataset_source_label(os.path.join(repo, "data", "synthetic_replay_sp500.jsonl")),
            "SYNTHETIC FIXTURE",
        )


if __name__ == "__main__":
    unittest.main()

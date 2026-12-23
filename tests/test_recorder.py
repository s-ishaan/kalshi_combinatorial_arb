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
from unittest import mock

import main
from backtest import BacktestConfig
from feed import (
    KalshiHTTPError,
    ReplayHarness,
    dataset_source_label,
    default_recording_path,
    ensure_trailing_newline,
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
            "expected_expiration_time": "2026-12-23T20:00:00Z",
            "strike_type": "less",
            "cap_strike": 50,
            "status": "active",
        },
        {
            "ticker": "TEST-EVENT-B50",
            "yes_sub_title": "50 or above",
            "close_time": "2026-12-23T04:59:00Z",
            "strike_type": "greater_or_equal",
            "floor_strike": 50,
            "status": "active",
        },
    ],
}


class FakeClock:
    """Deterministic clock: sleep() advances time instead of blocking."""

    # 2026-12-22T04:59:00Z, one day before the mocked markets' close_time, so replayed
    # recordings have a real time to close (1 day) and clear the hurdle.
    def __init__(self, start=1_797_915_540.0):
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

    def __init__(self, clock, failures=None, fetch_sec=0.5, series=None, event_overrides=None):
        self.clock = clock
        self.failures = {k: (v if v == "always" else list(v)) for k, v in (failures or {}).items()}
        self.fetch_sec = fetch_sec
        self.book_calls = {}
        self.series = series if series is not None else {"ticker": "TEST", "fee_type": "quadratic", "fee_multiplier": 1}
        # event_overrides: list of dicts merged into successive get_event responses
        # (the last one repeats); None leaves the override fields absent.
        self.event_overrides = list(event_overrides or [])
        self.event_calls = 0
        self.series_calls = 0

    def get_event(self, event_ticker):
        event = json.loads(json.dumps(EVENT))
        if self.event_overrides:
            idx = min(self.event_calls, len(self.event_overrides) - 1)
            event.update(self.event_overrides[idx])
        self.event_calls += 1
        return event

    def get_series(self, series_ticker):
        self.series_calls += 1
        return dict(self.series)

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
        self.assertEqual(m0["expected_expiration_time"], "2026-12-23T20:00:00Z")
        self.assertIsNone(m1["expected_expiration_time"])  # missing in the API -> null
        self.assertEqual(m0["orderbook"], BOOK)
        self.assertEqual(m0["status"], "active")
        self.assertIsNone(snap["strike_step"])  # series TEST is not in the step table
        self.assertIsNone(snap["strike_step_basis"])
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

    def test_series_fetched_once_and_overrides_absent(self):
        """The series is fetched once; with no event overrides the series values are saved."""
        path = os.path.join(self.tmpdir, "rec.jsonl")
        client = MockClient(self.clock)
        summary = self.record(client, path, count=3)
        self.assertEqual(client.series_calls, 1)
        for snap in read_jsonl(path):
            self.assertEqual((snap["fee_type"], snap["fee_multiplier"], snap["fee_source"]), ("quadratic", 1, "series"))
            self.assertIsNone(snap["fee_error"])
        self.assertEqual(summary["fee_settings"]["fee_source"], "series")

    def test_event_override_resolved_every_snapshot(self):
        """
        Overrides are re-read from each snapshot's event fetch, so a change mid-recording is
        picked up. get_event calls: #0 at start, then one per snapshot (#1, #2, #3).
        """
        path = os.path.join(self.tmpdir, "rec.jsonl")
        client = MockClient(self.clock, event_overrides=[
            {},                                                                     # start
            {},                                                                     # snapshot 1: absent
            {"fee_type_override": None, "fee_multiplier_override": 0.5},            # snapshot 2: partly null
            {"fee_type_override": "quadratic_with_maker_fees", "fee_multiplier_override": 0.25},  # snapshot 3: set
        ])
        self.record(client, path, count=3)
        self.assertEqual(client.series_calls, 1)
        got = [(s["fee_type"], s["fee_multiplier"], s["fee_source"]) for s in read_jsonl(path)]
        self.assertEqual(got, [
            ("quadratic", 1, "series"),
            ("quadratic", 0.5, "event_override"),
            ("quadratic_with_maker_fees", 0.25, "event_override"),
        ])

    def test_cut_off_line_then_append(self):
        """A file whose last line was cut off gets a newline before the next snapshot is appended."""
        path = os.path.join(self.tmpdir, "rec.jsonl")
        # Series KXINX has a known step, so the recorded split is verified on replay.
        self.record(MockClient(self.clock, event_overrides=[{"series_ticker": "KXINX"}]), path, count=1)
        with open(path, "a", encoding="utf-8") as f:
            f.write('{"timestamp": 123, "source": "kalshi_li')  # interrupted write, no newline

        summary = self.record(MockClient(self.clock, event_overrides=[{"series_ticker": "KXINX"}]), path, count=1)
        self.assertTrue(summary["repaired_cut_off_line"])

        with open(path, encoding="utf-8") as f:
            lines = f.read().split("\n")
        self.assertEqual(lines[-1], "")  # file ends in a newline
        self.assertEqual(lines[1], '{"timestamp": 123, "source": "kalshi_li')  # cut-off line kept, alone
        self.assertEqual(json.loads(lines[2])["source"], "kalshi_live")  # new snapshot on its own line

        cfg = BacktestConfig(latency_ms=10.0, half_life_ms=50.0, queue_haircut=1.0)
        harness = ReplayHarness(replay_file_path=path, config=cfg)
        result = harness.run()
        self.assertEqual(result["malformed_lines_skipped"], 1)
        self.assertEqual(result["total_snapshots"], 2)
        # Both snapshots show the same mocked book; its depth is used by the first trade.
        self.assertEqual(result["total_trades_executed"], 1)
        self.assertEqual(dataset_source_label(path), "KALSHI RECORDING")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            harness.print_report()
        self.assertIn("Malformed Lines Skipped: 1", out.getvalue())

    def test_ensure_trailing_newline_leaves_clean_files_alone(self):
        empty = os.path.join(self.tmpdir, "empty.jsonl")
        open(empty, "w").close()
        clean = os.path.join(self.tmpdir, "clean.jsonl")
        with open(clean, "w") as f:
            f.write('{"a": 1}\n')
        self.assertFalse(ensure_trailing_newline(empty))
        self.assertFalse(ensure_trailing_newline(clean))
        self.assertFalse(ensure_trailing_newline(os.path.join(self.tmpdir, "missing.jsonl")))
        self.assertEqual(os.path.getsize(empty), 0)
        with open(clean) as f:
            self.assertEqual(f.read(), '{"a": 1}\n')

    def test_replay_and_label_skip_malformed_lines(self):
        path = os.path.join(self.tmpdir, "mixed.jsonl")
        good = {"timestamp": 1.0, "source": "synthetic",
                "markets": [{"ticker": "A", "orderbook": BOOK}, {"ticker": "B", "orderbook": BOOK}]}
        with open(path, "w", encoding="utf-8") as f:
            f.write(json.dumps(good) + "\n")
            f.write("not json at all\n")
            f.write("[1, 2, 3]\n")  # valid JSON but not a snapshot object
            f.write(json.dumps(good) + "\n")
            f.write('{"timestamp": 3.0, "sour')  # cut off at end of file
        self.assertEqual(dataset_source_label(path), "SYNTHETIC FIXTURE")
        cfg = BacktestConfig(latency_ms=10.0, half_life_ms=50.0, queue_haircut=1.0)
        result = ReplayHarness(replay_file_path=path, config=cfg).run()
        self.assertEqual(result["malformed_lines_skipped"], 3)
        self.assertEqual(result["total_snapshots"], 2)

    def test_strike_step_saved_from_table(self):
        path = os.path.join(self.tmpdir, "rec.jsonl")
        client = MockClient(self.clock, event_overrides=[{"series_ticker": "KXINX"}])
        self.record(client, path, count=1)
        snap = read_jsonl(path)[0]
        self.assertEqual(snap["strike_step"], 0.0001)
        self.assertEqual(snap["strike_step_basis"], "rules")
        # less cap 50 / greater_or_equal floor 50 on the 0.0001 grid: replay verifies and trades.
        cfg = BacktestConfig(latency_ms=0.0, half_life_ms=50.0, queue_haircut=1.0)
        summary = ReplayHarness(replay_file_path=path, config=cfg).run()
        self.assertEqual(summary["coverage_skipped"], {"gap": 0, "overlap": 0, "unverified": 0})
        self.assertEqual(summary["total_trades_executed"], 1)
        self.assertEqual(summary["by_coverage"]["verified"]["trades"], 1)

    def test_history_basis_saved_and_replayed_as_assumed(self):
        path = os.path.join(self.tmpdir, "rec.jsonl")
        client = MockClient(self.clock, event_overrides=[{"series_ticker": "KXHIGHNY"}])
        self.record(client, path, count=1)
        snap = read_jsonl(path)[0]
        self.assertEqual((snap["strike_step"], snap["strike_step_basis"]), (1, "history"))
        cfg = BacktestConfig(latency_ms=0.0, half_life_ms=50.0, queue_haircut=1.0)
        summary = ReplayHarness(replay_file_path=path, config=cfg).run()
        self.assertEqual(summary["by_coverage"]["assumed"]["trades"], 1)
        self.assertEqual(summary["by_coverage"]["verified"]["trades"], 0)

    def test_default_path(self):
        # 2024-10-30 15:00:00 UTC
        self.assertEqual(
            default_recording_path("KXINX-24OCT30", now=1730300400.0),
            os.path.join("data", "recorded", "KXINX-24OCT30_2024-10-30.jsonl"),
        )

    def test_replay_skips_incomplete_snapshot(self):
        """ReplayHarness skips and counts complete: false snapshots of a recording."""
        path = os.path.join(self.tmpdir, "rec.jsonl")
        kxinx = [{"series_ticker": "KXINX"}]  # known strike step -> coverage verified
        self.record(MockClient(self.clock, event_overrides=kxinx), path, count=1)
        self.record(MockClient(self.clock, failures={"TEST-EVENT-B50": "always"}, event_overrides=kxinx), path, count=1)

        cfg = BacktestConfig(latency_ms=10.0, half_life_ms=50.0, queue_haircut=1.0)
        harness = ReplayHarness(replay_file_path=path, config=cfg)
        summary = harness.run()
        self.assertEqual(summary["total_snapshots"], 2)
        self.assertEqual(summary["incomplete_snapshots_skipped"], 1)
        self.assertEqual(summary["total_trades_executed"], 1)

    def _replay(self, path):
        # latency 0 and no haircut -> full 100-contract depth; 2 days to expiry
        cfg = BacktestConfig(latency_ms=0.0, half_life_ms=50.0, queue_haircut=1.0)
        harness = ReplayHarness(replay_file_path=path, config=cfg)
        return harness, harness.run()

    def _write_snaps(self, name, fee_fields_list):
        path = os.path.join(self.tmpdir, name)
        with open(path, "w", encoding="utf-8") as f:
            for i, fee_fields in enumerate(fee_fields_list):
                # A two-way split that covers every result (verified coverage).
                snap = {"timestamp": 1000.0 + i, "source": "kalshi_live", "event_ticker": "EV",
                        "mutually_exclusive": True, "strike_step": 1, "strike_step_basis": "rules",
                        "markets": [
                            {"ticker": "A", "strike_type": "less", "cap_strike": 50, "orderbook": BOOK},
                            {"ticker": "B", "strike_type": "greater_or_equal", "floor_strike": 50, "orderbook": BOOK},
                        ]}
                snap.update(fee_fields)
                f.write(json.dumps(snap) + "\n")
        return path

    def test_replay_uses_saved_multiplier(self):
        """
        Two outcomes, 100 YES @ 0.40 each (NO bids at 0.60).
        M = 1: per outcome 40 + 100 * 0.07 * 0.4 * 0.6 = 41.68; cost 83.36; PnL 16.64.
        M = 0: per outcome 40.00; cost 80.00; PnL 20.00.
        """
        _, s1 = self._replay(self._write_snaps("m1.jsonl", [{"fee_type": "quadratic", "fee_multiplier": 1}]))
        _, s0 = self._replay(self._write_snaps("m0.jsonl", [{"fee_type": "quadratic", "fee_multiplier": 0}]))
        self.assertAlmostEqual(s1["cumulative_pnl"], 16.64, places=4)
        self.assertAlmostEqual(s0["cumulative_pnl"], 20.00, places=4)
        self.assertEqual(s1["fee_notes"], [])

    def test_replay_missing_multiplier_assumes_one(self):
        path = self._write_snaps("missing.jsonl", [{}, {"fee_type": None, "fee_multiplier": None}])
        harness, summary = self._replay(path)
        # The second snapshot repeats the first's book, whose depth the first trade used.
        self.assertAlmostEqual(summary["cumulative_pnl"], 16.64, places=4)
        self.assertEqual(summary["total_trades_executed"], 1)
        self.assertEqual(summary["fee_notes"], ["fee multiplier: assumed 1.0", "fee type: assumed quadratic"])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            harness.print_report()
        self.assertIn("fee multiplier: assumed 1.0; fee type: assumed quadratic", out.getvalue())

    def test_replay_skips_unsupported_fee_type(self):
        path = self._write_snaps("flat.jsonl", [
            {"fee_type": "flat", "fee_multiplier": 1},
            {"fee_type": "mystery", "fee_multiplier": 1},
            {"fee_type": "quadratic_with_combo_maker_fees", "fee_multiplier": 1},
        ])
        _, summary = self._replay(path)
        self.assertEqual(summary["total_snapshots"], 3)
        self.assertEqual(summary["unsupported_fee_type_skipped"], 2)
        self.assertEqual(summary["total_trades_executed"], 1)

    def test_replay_never_calls_network(self):
        path = self._write_snaps("offline.jsonl", [{}])

        def no_network(*args, **kwargs):
            raise AssertionError("replay must not call the network")

        with mock.patch("urllib.request.urlopen", no_network):
            _, summary = self._replay(path)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                main.run_replay(path)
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

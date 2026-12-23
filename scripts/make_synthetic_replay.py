#!/usr/bin/env python3
"""
Regenerate the synthetic replay fixture (data/synthetic_replay_sp500.jsonl).

This dataset is a hand-built synthetic fixture, not data captured from Kalshi. It
contains 25 one-minute snapshots of a 3-outcome S&P 500 closing-bracket event,
starting 2024-10-30 15:00:00 UTC. The YES asks implied by the best NO bids sum to:

  * 0.91 at steps 5-8   (built-in arbitrage window #1)
  * 0.94 at steps 15-18 (built-in arbitrage window #2)
  * 1.04 at every other step (no arbitrage)

Every snapshot carries "source": "synthetic", which the replay uses for its
headings, plus "mutually_exclusive": true, "strike_step": 0.01 (basis "rules": the
fixture defines its own grid) and numeric strikes
(less than 5800, 5800 to 5850 inclusive, greater than 5850) that tile the whole line,
so the replay's coverage check verifies it.

Because the arbitrage windows are planted, P&L from replaying this fixture
exercises the code path; it is not evidence of a tradable edge.

Usage:
    python3 scripts/make_synthetic_replay.py data/synthetic_replay_sp500.jsonl
"""
import argparse
import json
from datetime import datetime, timezone

START_TS = datetime(2024, 10, 30, 15, 0, 0, tzinfo=timezone.utc).timestamp()
NUM_SNAPSHOTS = 25
INTERVAL_SEC = 60.0

EVENT_TICKER = "KXINX-24OCT30-CLOSE"
EVENT_TITLE = "S&P 500 Daily Closing Bracket"
STRIKE_STEP = 0.01
# (ticker, subtitle, strike_type, floor_strike, cap_strike). With step 0.01 these cover
# (-inf, 5799.99], [5800, 5850] and [5850.01, +inf): every value exactly once.
MARKETS = [
    ("KXINX-CLOSE-B5800", "S&P 500 below 5800", "less", None, 5800),
    ("KXINX-CLOSE-5800TO5850", "S&P 500 5800 to 5850", "between", 5800, 5850),
    ("KXINX-CLOSE-A5850", "S&P 500 above 5850", "greater", 5850, None),
]
# Resting YES bids are identical in every regime.
YES_BIDS = [
    [["0.2000", "100.00"]],
    [["0.4500", "100.00"]],
    [["0.2500", "100.00"]],
]

# NO-bid ladders per outcome, per regime. Implied YES ask = 1 - best NO bid.
NO_BIDS_BASELINE = [  # 0.25 + 0.51 + 0.28 = 1.04
    [["0.7500", "150.00"], ["0.7200", "300.00"]],
    [["0.4900", "200.00"], ["0.4500", "400.00"]],
    [["0.7200", "150.00"], ["0.6800", "300.00"]],
]
NO_BIDS_WINDOW_1 = [  # 0.20 + 0.45 + 0.26 = 0.91
    [["0.8000", "250.00"], ["0.7600", "400.00"]],
    [["0.5500", "300.00"], ["0.5000", "500.00"]],
    [["0.7400", "200.00"], ["0.7000", "350.00"]],
]
NO_BIDS_WINDOW_2 = [  # 0.22 + 0.46 + 0.26 = 0.94
    [["0.7800", "200.00"], ["0.7500", "300.00"]],
    [["0.5400", "250.00"], ["0.4900", "400.00"]],
    [["0.7400", "180.00"], ["0.7100", "300.00"]],
]


def no_bids_for_step(step: int):
    if 5 <= step <= 8:
        return NO_BIDS_WINDOW_1
    if 15 <= step <= 18:
        return NO_BIDS_WINDOW_2
    return NO_BIDS_BASELINE


def build_snapshot(step: int) -> dict:
    no_bids = no_bids_for_step(step)
    return {
        "timestamp": START_TS + step * INTERVAL_SEC,
        "event_ticker": EVENT_TICKER,
        "event_title": EVENT_TITLE,
        "mutually_exclusive": True,
        "strike_step": STRIKE_STEP,
        "strike_step_basis": "rules",
        "markets": [
            {
                "ticker": ticker,
                "subtitle": subtitle,
                "strike_type": strike_type,
                "floor_strike": floor_strike,
                "cap_strike": cap_strike,
                "orderbook": {
                    "orderbook_fp": {
                        "no_dollars": no_bids[i],
                        "yes_dollars": YES_BIDS[i],
                    }
                },
            }
            for i, (ticker, subtitle, strike_type, floor_strike, cap_strike) in enumerate(MARKETS)
        ],
        "source": "synthetic",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate the synthetic replay fixture.")
    parser.add_argument("output_path", help="Path of the JSONL file to write")
    args = parser.parse_args()

    with open(args.output_path, "w", encoding="utf-8") as f:
        for step in range(NUM_SNAPSHOTS):
            f.write(json.dumps(build_snapshot(step)) + "\n")
    print(f"Wrote {NUM_SNAPSHOTS} synthetic snapshots to {args.output_path}")


if __name__ == "__main__":
    main()

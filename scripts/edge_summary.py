#!/usr/bin/env python3
"""
Summarise the top-of-book edge in a recording, before and after taker fees.

Edges are per $1 set, using the best price on each outcome and ignoring depth:

  * YES before fees: 1 - sum(best YES asks). Needs an ask on every outcome.
  * NO before fees:  sum(best YES bids) - 1. Needs bids on at least two outcomes.
  * After fees:      backtest.top_of_book_edge at the snapshot's fee multiplier
                     (assumed 1.0 if the recording has none).

A snapshot is positive if its edge is above 1e-9 (so float noise around zero isn't
counted). A run is a stretch of consecutive positive snapshots, timed from its first
to its last snapshot, so a run of one lasts 0 s. Incomplete and malformed snapshots are
skipped: they neither extend nor end a run. A snapshot with no edge ends one.

This only measures prices. It doesn't check coverage, so a YES edge means something only
if the outcomes cover every result (see coverage.py).

Usage:
    python3 scripts/edge_summary.py data/recorded/<file>.jsonl
"""
import argparse
import os
import statistics
import sys
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from backtest import top_of_book_edge
from book import OrderBook
from feed import parse_kalshi_orderbook, parse_snapshot_line
from fees import effective_fee_settings, is_supported_fee_type
from solver import NO_BASKET, YES_BASKET

POSITIVE_EDGE = 1e-9

Series = List[Tuple[float, Optional[float]]]  # (timestamp, edge or None)


def summarize_series(series: Series) -> Dict[str, Any]:
    """Best, median, positive count and positive runs of one edge over time."""
    edges = [edge for _, edge in series if edge is not None]
    runs: List[List[float]] = []  # [first timestamp, last timestamp]
    in_run = False
    for ts, edge in series:
        positive = edge is not None and edge > POSITIVE_EDGE
        if positive and in_run:
            runs[-1][1] = ts
        elif positive:
            runs.append([ts, ts])
        in_run = positive
    return {
        "snapshots_with_edge": len(edges),
        "best": max(edges) if edges else None,
        "median": statistics.median(edges) if edges else None,
        "positive": sum(edge > POSITIVE_EDGE for edge in edges),
        "runs": len(runs),
        "longest_run_sec": max((end - start for start, end in runs), default=0.0),
    }


def summarize_recording(path: str) -> Dict[str, Any]:
    timestamps: List[float] = []
    incomplete = malformed = 0
    fee_notes = set()
    series: Dict[Tuple[str, str], Series] = {
        (basket, when): [] for basket in (YES_BASKET, NO_BASKET) for when in ("before", "after")
    }

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            snapshot = parse_snapshot_line(line)
            if snapshot is None:
                malformed += 1
                continue
            ts = snapshot["timestamp"]
            timestamps.append(ts)
            if snapshot.get("complete", True) is False:
                incomplete += 1
                continue

            markets = snapshot["markets"]
            book = OrderBook(num_outcomes=len(markets))
            for i, market in enumerate(markets):
                parse_kalshi_orderbook(book, i, market["orderbook"])

            raw_fee_type = snapshot.get("fee_type")
            multiplier = None
            if is_supported_fee_type(raw_fee_type):
                _, multiplier, notes = effective_fee_settings(raw_fee_type, snapshot.get("fee_multiplier"))
                fee_notes.update(notes)
            else:
                fee_notes.add(f"fee type {raw_fee_type!r} isn't modelled: no after-fee edge")

            for basket, levels in ((YES_BASKET, book.get_canonical_asks()), (NO_BASKET, book.get_no_asks())):
                # A zero multiplier gives exactly 1 - sum(asks) and sum(YES bids) - 1.
                before = top_of_book_edge(basket, levels, len(markets), 0.0)
                after = None if multiplier is None else top_of_book_edge(basket, levels, len(markets), multiplier)
                series[basket, "before"].append((ts, before))
                series[basket, "after"].append((ts, after))

    return {
        "snapshots": len(timestamps),
        "hours": (timestamps[-1] - timestamps[0]) / 3600 if timestamps else 0.0,
        "incomplete": incomplete,
        "malformed": malformed,
        "longest_gap_sec": max((b - a for a, b in zip(timestamps, timestamps[1:])), default=0.0),
        "fee_notes": sorted(fee_notes),
        "edges": {key: summarize_series(s) for key, s in series.items()},
    }


def print_summary(path: str, summary: Dict[str, Any]) -> None:
    def edge_text(edge: Optional[float]) -> str:
        return "n/a" if edge is None else f"{edge:+.4f}"

    print(f"Recording:    {os.path.basename(path)}")
    print(f"Snapshots:    {summary['snapshots']:,} over {summary['hours']:.2f} hours")
    print(f"Skipped:      {summary['incomplete']} incomplete, {summary['malformed']} malformed (malformed lines are not counted as snapshots)")
    print(f"Longest gap:  {summary['longest_gap_sec']:.1f} s between snapshots")
    for note in summary["fee_notes"]:
        print(f"Fees:         {note}")
    print("\nTop-of-book edge, $ per $1 set:")
    print("  Basket | Fees   |    Best |  Median |        Positive | Runs | Longest run")
    print("  " + "-" * 74)
    for (basket, when), e in summary["edges"].items():
        positive = f"{e['positive']:,} of {e['snapshots_with_edge']:,}"
        print(
            f"  {basket.upper():<6} | {when:<6} | {edge_text(e['best']):>7} | {edge_text(e['median']):>7} | "
            f"{positive:>15} | {e['runs']:>4} | {e['longest_run_sec']:>9,.0f} s"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarise top-of-book edges in a recording.")
    parser.add_argument("path", help="JSONL recording made by main.py --mode record")
    args = parser.parse_args()
    print_summary(args.path, summarize_recording(args.path))


if __name__ == "__main__":
    main()

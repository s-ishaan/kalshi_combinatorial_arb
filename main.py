"""
main.py: Unified CLI & Execution Engine for Prediction Market Combinatorial Arbitrage.

Supported Modes:
  1. --mode replay   (Default): Order book replay over a synthetic fixture of 1-minute snapshots (not Kalshi data).
  2. --mode live     : Real-time scanner pulling live mutually exclusive events from Kalshi's public API.
  3. --mode benchmark: Synthetic 3-outcome FOMC interest rate decision benchmark with depth capacity curve.
  4. --mode record   : Append live order book snapshots of one Kalshi event to a JSONL file.
"""
import argparse
import sys
import time
from typing import Optional

from book import OrderBook, ContractType, Side
from solver import solve_combinatorial_arbitrage, solve_no_basket
from backtest import BacktestConfig, simulate_execution, generate_capacity_curve, top_of_book_edge
from feed import (
    KalshiPublicClient,
    ReplayHarness,
    parse_kalshi_orderbook,
    dataset_source_label,
    record_event_snapshots,
    fetch_fee_settings,
    _fetch_with_retry,
    NO_BASKET_LABEL,
    no_basket_allowed,
    time_to_close,
)
from coverage import check_coverage, load_allowlist, step_entry_for_series
from fees import effective_fee_settings, is_supported_fee_type


def run_benchmark() -> None:
    """Runs the 5-stage FOMC simulation benchmark with capacity curves."""
    print("=" * 76)
    print("  MUTUALLY EXCLUSIVE BASKET ARBITRAGE ENGINE - BENCHMARK RUN")
    print("=" * 76)

    outcome_labels = {
        0: "Fed Cut >= 50 bps",
        1: "Fed Cut 25 bps",
        2: "Pause / Hike",
    }
    num_outcomes = len(outcome_labels)

    print(f"\n[1] Initializing L2 Order Book for {num_outcomes} Mutually Exclusive Outcomes:")
    for idx, label in outcome_labels.items():
        print(f"    Outcome {idx}: {label}")

    book = OrderBook(num_outcomes=num_outcomes)

    # Outcome 0:
    book.add_direct_yes_ask(outcome_idx=0, price=0.18, quantity=150.0)
    book.add_direct_yes_ask(outcome_idx=0, price=0.22, quantity=300.0)

    # Outcome 1: Direct YES Ask + Synthetic YES Ask (NO Bid @ 0.52 -> YES Ask @ 0.48)
    book.add_direct_yes_ask(outcome_idx=1, price=0.48, quantity=200.0)
    book.add_order(
        outcome_idx=1,
        contract_type=ContractType.NO,
        side=Side.BID,
        price=0.52,
        quantity=100.0,
    )
    book.add_direct_yes_ask(outcome_idx=1, price=0.54, quantity=400.0)

    # Outcome 2:
    book.add_direct_yes_ask(outcome_idx=2, price=0.24, quantity=250.0)
    book.add_synthetic_no_bid(outcome_idx=2, no_bid_price=0.72, quantity=350.0)

    canonical_asks = book.get_canonical_asks()
    print("\n[2] Aggregated Canonical YES Ask Liquidity:")
    print(f"    {'Outcome':<22} | {'Price':<8} | {'Depth (Contracts)':<18}")
    print("    " + "-" * 54)
    for lvl in canonical_asks:
        label = outcome_labels[lvl.outcome_idx]
        print(f"    {label:<22} | ${lvl.price:<7.2f} | {lvl.quantity:<18.1f}")

    top_prices = [
        min(lvl.price for lvl in canonical_asks if lvl.outcome_idx == m)
        for m in range(num_outcomes)
    ]
    top_sum = sum(top_prices)
    print(f"\n    Top-of-Book Implied Sum: ${top_sum:.2f} (Synthetic discount: ${(1.0 - top_sum):.2f})")

    print("\n[3] Solving Combinatorial Arbitrage (HiGHS LP Solver):")
    days_to_expiry = 2.0
    hurdle_rate = 0.15

    solver_res = solve_combinatorial_arbitrage(
        num_outcomes=num_outcomes,
        levels=canonical_asks,
        fee_multiplier=1.0,
        days_to_expiry=days_to_expiry,
        annual_hurdle_rate=hurdle_rate,
    )

    if not solver_res["arbitrage_found"]:
        print("    [!] No risk-free arbitrage satisfying hurdle rate found.")
        return

    print("    Arbitrage Detected:     YES")
    print(f"    Gross Guaranteed Payout: ${solver_res['guaranteed_payout']:,.2f}")
    print(f"    Total Acquisition Cost:  ${solver_res['total_cost']:,.2f} (including ${solver_res['total_fees']:,.2f} Kalshi taker fees, M=1.0)")
    print(f"    Net Risk-Free Profit:    ${solver_res['net_profit']:,.2f}")

    print("\n    Extracted Arrow-Debreu State Prices (Implied Risk-Neutral Probabilities):")
    for m, prob in enumerate(solver_res["state_prices"]):
        print(f"      P({outcome_labels[m]}): {prob * 100:.2f}%")
    print(f"      Total Probability Mass: {sum(solver_res['state_prices']) * 100:.2f}%")

    print("\n[4] Simulating Realistic Execution Under Latency & Queue Competition:")
    config = BacktestConfig(
        latency_ms=25.0,
        half_life_ms=45.0,
        queue_haircut=0.75,
        fee_multiplier=1.0,
        days_to_expiry=days_to_expiry,
        annual_hurdle_rate=hurdle_rate,
    )

    sim_res = simulate_execution(
        levels=canonical_asks,
        num_outcomes=num_outcomes,
        config=config,
    )

    print(f"    Execution Survival Prob: {sim_res['survival_prob'] * 100:.2f}%  (Half-life: {config.half_life_ms}ms, Delay: {config.latency_ms}ms)")
    print(f"    Effective Fill Factor:   {sim_res['effective_fill_factor'] * 100:.2f}% (Queue Haircut: {config.queue_haircut * 100:.0f}%)")
    print(f"    Realized Capital Deployed: ${sim_res['capital_deployed']:,.2f}")
    print(f"    Realized Net PnL:          ${sim_res['net_pnl']:,.2f}")
    print(f"    Annualized Return (AROC):   {sim_res['aroc']:.2f}x (Annualized across {days_to_expiry} days)")

    print("\n[5] Capital Capacity Curve & Market Impact Analysis:")
    capital_brackets = [25.0, 50.0, 75.0, 100.0, 150.0, 250.0]
    curve = generate_capacity_curve(
        levels=canonical_asks,
        num_outcomes=num_outcomes,
        config=config,
        capital_steps=capital_brackets,
    )

    print(f"    {'Budget Cap':>10} | {'Deployed':>10} | {'Net PnL':>10} | {'AROC':>9} | {'Marginal AROC':>14}")
    print("    " + "-" * 62)
    for row in curve:
        print(
            f"    ${row['capital_cap']:9.2f} | "
            f"${row['capital_deployed']:9.2f} | "
            f"${row['net_pnl']:9.2f} | "
            f"{row['aroc']:8.2f}x | "
            f"{row['marginal_aroc']:13.2f}x"
        )

    print("\n" + "=" * 76)
    print("  SIMULATION RUN COMPLETED SUCCESSFULLY")
    print("=" * 76)


def run_replay(file_path: str = "data/synthetic_replay_sp500.jsonl") -> None:
    """Replays order book snapshots from a JSONL file (by default, the synthetic fixture)."""
    print("=" * 76)
    label = dataset_source_label(file_path)
    print(f"  MUTUALLY EXCLUSIVE BASKET ARBITRAGE ENGINE - {label} REPLAY")
    print("=" * 76)
    print(f"  Source Dataset: {file_path}")

    config = BacktestConfig(
        latency_ms=25.0,
        half_life_ms=45.0,
        queue_haircut=0.75,
        fee_multiplier=1.0,
        days_to_expiry=1.0,
        annual_hurdle_rate=0.15,
    )

    harness = ReplayHarness(replay_file_path=file_path, config=config, capital_cap=500.0)
    harness.run()
    harness.print_report()


def _money(x: float) -> str:
    """Signed dollars, e.g. +$0.0480 or -$0.3503."""
    return f"{'+' if x >= 0 else '-'}${abs(x):.4f}"


# Used only when no market of an event has an expected_expiration_time or close_time.
LIVE_DEFAULT_DAYS_TO_EXPIRY = 7.0


def run_live_scanner(limit: int = 5, client: Optional[KalshiPublicClient] = None) -> None:
    """Scans active mutually exclusive events directly from Kalshi's public API."""
    print("=" * 76)
    print("  KALSHI LIVE MARKET SCANNER (PUBLIC UNIFIED FEED)")
    print("=" * 76)

    client = client or KalshiPublicClient()
    allowlist = load_allowlist()
    series_cache = {}  # series fee settings are fetched once per series
    try:
        events = client.get_mutually_exclusive_events(limit=limit)
    except Exception as e:
        print(f"[!] Error connecting to Kalshi API: {e}")
        return

    print(f"Discovered {len(events)} active mutually exclusive events:\n")

    for idx, e in enumerate(events, 1):
        ticker = e["event_ticker"]
        title = e.get("title", ticker)
        markets = e.get("markets", [])
        print(f"[{idx}] {ticker}: {title}")
        print(f"    Constituent Markets: {len(markets)}")

        # Fee overrides are read from the event object itself (GET /events/<ticker>).
        fee = fetch_fee_settings(client, ticker, series_cache=series_cache)
        if not is_supported_fee_type(fee["fee_type"]):
            print(f"    [Fees]: unsupported fee type {fee['fee_type']!r}; skipping event.")
            print("-" * 76)
            continue
        fee_type, fee_multiplier, fee_notes = effective_fee_settings(fee["fee_type"], fee["fee_multiplier"])
        print(
            f"    [Fees]: type={fee_type}, multiplier={fee_multiplier:g}, source={fee['fee_source']}"
            + (f" ({'; '.join(fee_notes)})" if fee_notes else "")
            + (f" [error: {fee['fee_error']}]" if fee.get("fee_error") else "")
        )

        step_entry = step_entry_for_series(e.get("series_ticker"))
        coverage = check_coverage(
            ticker,
            e.get("mutually_exclusive"),
            markets,
            step_entry.step if step_entry else None,
            allowlist,
            step_basis=step_entry.basis if step_entry else None,
            assumption=step_entry.assumption if step_entry else "",
        )
        print(f"    [Coverage]: {coverage.status} - {coverage.reason}")
        yes_ok = coverage.solvable
        no_ok, refusal = no_basket_allowed(e.get("mutually_exclusive"), coverage.status)
        if not yes_ok:
            print("    YES basket not evaluated: outcomes not proven to cover every result (no profit shown).")
        elif coverage.assumed:
            # Assumed events may be solved, but no result is an arbitrage or risk-free.
            print(f"    {coverage.conditional_label}")
        if not no_ok:
            why = "coverage found an overlap" if refusal == "overlap" else "mutually_exclusive is not true"
            print(f"    NO basket not evaluated: {why}.")
        if not (yes_ok or no_ok):
            print("-" * 76)
            continue

        # Time to close: capital is locked until settlement (see feed.time_to_close).
        days, field, past_close = time_to_close(markets, time.time())
        if past_close:
            print("    [Expiry]: at or after close; skipping event.")
            print("-" * 76)
            continue
        if days is None:
            days = LIVE_DEFAULT_DAYS_TO_EXPIRY
            print(f"    [Expiry]: days to expiry: assumed {days:g}")
        else:
            print(f"    [Expiry]: {days:.2f} days to the latest {field}")

        # Build the book (YES asks and NO asks); any failed book fetch skips the event.
        book = OrderBook(num_outcomes=len(markets))
        failed = None
        for outcome_idx, m in enumerate(markets):
            ob, err, _ = _fetch_with_retry(
                lambda: client.get_orderbook(m["ticker"]), max_retries=2, backoff_base_sec=0.5, sleep_fn=time.sleep
            )
            if ob is None:
                failed = (m["ticker"], err)
                break
            parse_kalshi_orderbook(book, outcome_idx, ob)
        if failed:
            print(f"    [Depth]: book fetch failed for {failed[0]}: {failed[1]}; skipping event.")
            print("-" * 76)
            continue

        solve_kwargs = dict(
            num_outcomes=len(markets), fee_multiplier=fee_multiplier, fee_type=fee_type, days_to_expiry=days
        )

        if yes_ok:
            canonical_asks = book.get_canonical_asks()
            outcomes_covered = len({lvl.outcome_idx for lvl in canonical_asks})
            print(f"    [YES Depth]: {len(canonical_asks)} ask levels across {outcomes_covered}/{len(markets)} outcomes.")
            if not canonical_asks:
                print("    [YES]: No resting liquidity found in book.")
            elif outcomes_covered == len(markets):
                res = solve_combinatorial_arbitrage(levels=canonical_asks, **solve_kwargs)
                if res["arbitrage_found"] and coverage.assumed:
                    print(f"    *** {coverage.conditional_label} ***")
                    print(
                        f"    Basket Payout (if the assumption holds): ${res['guaranteed_payout']:,.2f} | "
                        f"Cost: ${res['total_cost']:,.2f} | Conditional Net: ${res['net_profit']:,.2f}"
                    )
                elif res["arbitrage_found"]:
                    print(f"    *** LIVE ARBITRAGE FOUND! ***")
                    print(f"    Gross Payout: ${res['guaranteed_payout']:,.2f} | Cost: ${res['total_cost']:,.2f} | Net Profit: ${res['net_profit']:,.2f}")
                else:
                    top_sum = sum(
                        min(lvl.price for lvl in canonical_asks if lvl.outcome_idx == m)
                        for m in range(len(markets))
                    )
                    edge = top_of_book_edge("yes", canonical_asks, len(markets), fee_multiplier)
                    print(f"    Top-of-Book Implied Sum: ${top_sum:.4f}; edge after fees {_money(edge)} (No discount currently)")
            else:
                print("    [YES]: Some outcomes have no resting asks; basket unavailable.")

        if no_ok:
            no_asks = book.get_no_asks()
            no_outcomes = len({lvl.outcome_idx for lvl in no_asks})
            print(f"    [NO Depth]: {len(no_asks)} NO ask levels (from YES bids) across {no_outcomes}/{len(markets)} outcomes.")
            res = solve_no_basket(levels=no_asks, **solve_kwargs)
            edge = top_of_book_edge("no", no_asks, len(markets), fee_multiplier)
            if res["arbitrage_found"]:
                print(f"    *** {NO_BASKET_LABEL} ***")
                print(
                    f"    NO Basket Payout (if at most one YES): ${res['guaranteed_payout']:,.2f} | "
                    f"Cost: ${res['total_cost']:,.2f} | Net: ${res['net_profit']:,.2f}"
                )
            elif edge is None:
                print("    [NO]: fewer than two outcomes have YES bids above their fee; basket unavailable.")
            else:
                print(f"    [NO]: top-of-book edge after fees {_money(edge)} (no trade)")
        print("-" * 76)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Mutually Exclusive Basket Arbitrage Engine & Replay Harness"
    )
    parser.add_argument(
        "--mode",
        choices=["replay", "live", "benchmark", "record"],
        default="replay",
        help="Execution mode: 'replay' (synthetic fixture of 1-minute snapshots), 'live' (live API scanner), 'benchmark' (synthetic FOMC 3-bracket test), 'record' (append live snapshots of --event to a file)",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="data/synthetic_replay_sp500.jsonl",
        help="Path to replay dataset file (for --mode replay)",
    )
    parser.add_argument(
        "--limit", type=int, default=5,
        help="Events to scan (for --mode live, default 5)",
    )
    parser.add_argument("--event", type=str, help="Event ticker to record (for --mode record)")
    parser.add_argument(
        "--interval", type=float, default=60.0,
        help="Seconds between snapshot starts (for --mode record, default 60)",
    )
    parser.add_argument(
        "--count", type=int, default=None,
        help="Snapshots to record (for --mode record; default: until Ctrl-C)",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Recording file to append to (default: data/recorded/<event>_<UTC date>.jsonl)",
    )
    args = parser.parse_args()

    if args.mode == "record":
        if not args.event:
            parser.error("--mode record requires --event")
        if args.interval <= 0:
            parser.error("--interval must be positive")
        if args.count is not None and args.count <= 0:
            parser.error("--count must be positive")
        record_event_snapshots(
            event_ticker=args.event,
            num_snapshots=args.count,
            interval_sec=args.interval,
            output_path=args.output,
        )
        return

    if args.mode == "replay":
        run_replay(args.dataset)
    elif args.mode == "live":
        run_live_scanner(limit=args.limit)
    elif args.mode == "benchmark":
        run_benchmark()


if __name__ == "__main__":
    main()

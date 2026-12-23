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
from legrisk import LegRiskModel, legs_from_plan, plan_basket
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


# Assumed execution parameters (CLI defaults). None of these is measured.
DEFAULT_LATENCY_MS = 25.0
DEFAULT_HALF_LIFE_MS = 45.0
DEFAULT_QUEUE_HAIRCUT = 0.75
DEFAULT_LEG_CORRELATION = 0.0
DEFAULT_UNWIND_SLIPPAGE = 0.01
DEFAULT_REPLAY_CAPITAL = 500.0


def assumed_config(
    latency_ms: float = DEFAULT_LATENCY_MS,
    half_life_ms: float = DEFAULT_HALF_LIFE_MS,
    queue_haircut: float = DEFAULT_QUEUE_HAIRCUT,
    leg_correlation: float = DEFAULT_LEG_CORRELATION,
    unwind_slippage: float = DEFAULT_UNWIND_SLIPPAGE,
    days_to_expiry: float = 1.0,
) -> BacktestConfig:
    return BacktestConfig(
        latency_ms=latency_ms,
        half_life_ms=half_life_ms,
        queue_haircut=queue_haircut,
        fee_multiplier=1.0,
        days_to_expiry=days_to_expiry,
        annual_hurdle_rate=0.15,
        leg_correlation=leg_correlation,
        unwind_slippage=unwind_slippage,
    )


def _assumptions_line(config: BacktestConfig) -> str:
    return (
        f"latency {config.latency_ms:g} ms, half-life {config.half_life_ms:g} ms "
        f"(leg fill probability p = {config.leg_fill_probability:.6f}), queue haircut {config.queue_haircut:g}, "
        f"leg correlation {config.leg_correlation:g}, unwind slippage ${config.unwind_slippage:.2f}"
    )


def _dollars(x: float) -> str:
    return f"{'-' if x < 0 else ''}${abs(x):,.2f}"


def run_benchmark(config: Optional[BacktestConfig] = None) -> None:
    """Runs the FOMC benchmark: full-book plan, leg-risk distribution and capacity curve."""
    print("=" * 76)
    print("  MUTUALLY EXCLUSIVE BASKET ARBITRAGE ENGINE - BENCHMARK RUN")
    print("=" * 76)

    days_to_expiry = 2.0
    hurdle_rate = 0.15
    base = config or assumed_config()
    config = BacktestConfig(**{**base.__dict__, "days_to_expiry": days_to_expiry, "annual_hurdle_rate": hurdle_rate})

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

    # Resting YES bids, which a filled YES leg would be unwound into.
    for outcome_idx, bid in enumerate((0.16, 0.46, 0.22)):
        book.add_yes_bid(outcome_idx, bid, 300.0)

    canonical_asks = book.get_canonical_asks()
    print("\n[2] Aggregated Canonical YES Ask Liquidity:")
    print(f"    {'Outcome':<22} | {'Price':<8} | {'Depth (Contracts)':<18}")
    print("    " + "-" * 54)
    for lvl in canonical_asks:
        label = outcome_labels[lvl.outcome_idx]
        print(f"    {label:<22} | ${lvl.price:<7.2f} | {lvl.quantity:<18.1f}")
    print("    Resting YES bids (for unwinding): " + ", ".join(
        f"{outcome_labels[m]} ${p:.2f} x {q:g}" for m, levels in book.get_bids(ContractType.YES).items() for p, q in levels
    ))

    top_prices = [
        min(lvl.price for lvl in canonical_asks if lvl.outcome_idx == m)
        for m in range(num_outcomes)
    ]
    top_sum = sum(top_prices)
    print(f"\n    Top-of-Book Implied Sum: ${top_sum:.2f} (Synthetic discount: ${(1.0 - top_sum):.2f})")

    print("\n[3] Solving Combinatorial Arbitrage on the Full Displayed Book (HiGHS LP Solver):")
    solver_res = solve_combinatorial_arbitrage(
        num_outcomes=num_outcomes,
        levels=canonical_asks,
        fee_multiplier=1.0,
        days_to_expiry=days_to_expiry,
        annual_hurdle_rate=hurdle_rate,
    )

    if not solver_res["arbitrage_found"]:
        print("    [!] No arbitrage satisfying the hurdle rate found.")
        return

    print("    Arbitrage Detected:     YES")
    print(f"    Gross Guaranteed Payout: ${solver_res['guaranteed_payout']:,.2f} (if every leg fills)")
    print(f"    Total Acquisition Cost:  ${solver_res['total_cost']:,.2f} (including ${solver_res['total_fees']:,.2f} Kalshi taker fees, M=1.0)")
    print(f"    Planned Net Profit:      ${solver_res['net_profit']:,.2f} (full displayed book, all legs fill)")

    print("\n    Extracted Arrow-Debreu State Prices (Implied Risk-Neutral Probabilities):")
    for m, prob in enumerate(solver_res["state_prices"]):
        print(f"      P({outcome_labels[m]}): {prob * 100:.2f}%")
    print(f"      Total Probability Mass: {sum(solver_res['state_prices']) * 100:.2f}%")

    print("\n[4] Leg Risk: Planned on Queue-Haircut Depth, Legs May Not All Fill (no capital cap):")
    print(f"    Assumed: {_assumptions_line(config)}")
    plan = plan_basket(
        canonical_asks, num_outcomes, "yes", queue_haircut=config.queue_haircut,
        fee_multiplier=1.0, days_to_expiry=days_to_expiry, annual_hurdle_rate=hurdle_rate,
    )
    if not plan["arbitrage_found"]:
        print("    [!] No arbitrage on haircut depth.")
    else:
        model = LegRiskModel(
            legs_from_plan(plan, book.get_bids(ContractType.YES)), "yes", num_outcomes,
            planned_profit=plan["net_profit"], planned_cost=plan["total_cost"],
            queue_haircut=config.queue_haircut, unwind_slippage=config.unwind_slippage,
        )
        p = config.leg_fill_probability
        print(f"    Planned Cost:              ${plan['total_cost']:,.2f} ({len(model.legs)} legs: "
              + ", ".join(f"{c:g}" for c in plan["contracts_per_outcome"]) + " contracts)")
        print(f"    Planned Profit (all legs fill): ${plan['net_profit']:,.2f}")
        be = model.break_even_p()
        print(f"    Break-even Leg Fill p (rho 0): {'none' if be is None else f'{be:.3f}'}")
        print(f"    {'rho':>4} | {'Expected':>9} | {'P(loss)':>7} | {'P(all fill)':>11} | {'5th pct':>9} | {'Median':>9} | {'95th pct':>9} | {'Worst':>9}")
        for rho in sorted({0.0, 0.5, 1.0, config.leg_correlation}):
            d = model.distribution(p, rho)
            print(
                f"    {rho:>4g} | {_dollars(d['expected_pnl']):>9} | {d['p_loss']:>7.3f} | {d['p_all_fill']:>11.3f} | "
                f"{_dollars(d['p5']):>9} | {_dollars(d['p50']):>9} | {_dollars(d['p95']):>9} | {_dollars(d['worst_case']):>9}"
            )
        d0 = model.distribution(p, 0.0)
        print(f"    Worst case if unsold, marked contracts end up worth 0: {_dollars(d0['worst_case_unsold_zero'])}"
              + (f" (up to {d0['max_unsold_contracts']:g} contracts unsold, marked)" if d0["max_unsold_contracts"] else ""))

    print("\n[5] Capital Capacity Curve & Market Impact Analysis (assumes all legs fill):")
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
    print("    (Net PnL here is planned: it assumes every leg fills. See [4] for the distribution.)")

    print("\n" + "=" * 76)
    print("  SIMULATION RUN COMPLETED SUCCESSFULLY")
    print("=" * 76)


def run_replay(
    file_path: str = "data/synthetic_replay_sp500.jsonl",
    config: Optional[BacktestConfig] = None,
    capital: Optional[float] = DEFAULT_REPLAY_CAPITAL,
) -> None:
    """Replays order book snapshots from a JSONL file (by default, the synthetic fixture)."""
    print("=" * 76)
    label = dataset_source_label(file_path)
    print(f"  MUTUALLY EXCLUSIVE BASKET ARBITRAGE ENGINE - {label} REPLAY")
    print("=" * 76)
    print(f"  Source Dataset: {file_path}")

    config = config or assumed_config()
    print(f"  Assumed: {_assumptions_line(config)}")

    harness = ReplayHarness(replay_file_path=file_path, config=config, capital_cap=capital)
    harness.run()
    harness.print_report()


def _money(x: float) -> str:
    """Signed dollars, e.g. +$0.0480 or -$0.3503."""
    return f"{'+' if x >= 0 else '-'}${abs(x):.4f}"


# Used only when no market of an event has an expected_expiration_time or close_time.
LIVE_DEFAULT_DAYS_TO_EXPIRY = 7.0

PLANNED_EDGE_LABEL = "PLANNED EDGE (if every leg fills)"


def _print_live_plan(
    plan: dict, book: OrderBook, basket: str, num_outcomes: int, config: BacktestConfig,
    fee_multiplier: float, extra_label: str = "",
) -> None:
    """Prints a live basket's plan (sized on queue-haircut depth) and its leg-risk summary."""
    print(f"    *** {PLANNED_EDGE_LABEL}" + (f"; {extra_label}" if extra_label else "") + " ***")
    bids = book.get_bids(ContractType.YES if basket == "yes" else ContractType.NO)
    model = LegRiskModel(
        legs_from_plan(plan, bids), basket, num_outcomes,
        planned_profit=plan["net_profit"], planned_cost=plan["total_cost"],
        queue_haircut=config.queue_haircut, unwind_slippage=config.unwind_slippage,
        fee_multiplier=fee_multiplier,
    )
    print(
        f"    Planned Payout: ${plan['guaranteed_payout']:,.2f} | Planned Cost: ${plan['total_cost']:,.2f} | "
        f"Planned Profit: ${plan['net_profit']:,.2f} ({len(model.legs)} legs)"
    )
    p = config.leg_fill_probability
    rhos = sorted({0.0, 0.5, 1.0, config.leg_correlation})
    dists = {rho: model.distribution(p, rho) for rho in rhos}
    print("    Expected P&L: " + ", ".join(f"{_dollars(dists[r]['expected_pnl'])} (rho {r:g})" for r in rhos)
          + f" | P(loss) {dists[0.0]['p_loss']:.3f} (rho 0)")
    be = model.break_even_p()
    print(f"    Break-even Leg Fill p (rho 0): {'none' if be is None else f'{be:.3f}'} "
          f"(assumed p = {p:.6f})")
    if dists[config.leg_correlation]["expected_pnl"] < 0:
        print(f"    [!] NEGATIVE EXPECTED P&L at rho {config.leg_correlation:g}")


def run_live_scanner(
    limit: int = 5,
    client: Optional[KalshiPublicClient] = None,
    config: Optional[BacktestConfig] = None,
    capital: Optional[float] = DEFAULT_REPLAY_CAPITAL,
    event: Optional[str] = None,
) -> None:
    """
    Scans mutually exclusive events from Kalshi's public API (or one event, with `event`).
    Baskets are sized on queue-haircut depth and reported with their leg risk. `capital`
    limits each event: the YES basket is planned first and the NO basket gets the rest.
    """
    print("=" * 76)
    print("  KALSHI LIVE MARKET SCANNER (PUBLIC API, READ-ONLY)")
    print("=" * 76)

    config = config or assumed_config()
    print(f"Assumed: {_assumptions_line(config)}")
    print(f"Capital limit per event: {'none' if capital is None else _dollars(capital)}")
    client = client or KalshiPublicClient()
    allowlist = load_allowlist()
    series_cache = {}  # series fee settings are fetched once per series
    try:
        if event:
            events = [client.get_event(event)]
            if not events[0]:
                print(f"[!] Event {event} not found.")
                return
        else:
            events = client.get_mutually_exclusive_events(limit=limit)
    except Exception as e:
        print(f"[!] Error connecting to Kalshi API: {e}")
        return

    if event:
        print(f"Scanning event {event}:\n")
    else:
        print(f"Discovered {len(events)} active mutually exclusive events:\n")

    for idx, e in enumerate(events, 1):
        ticker = e["event_ticker"]
        title = e.get("title", ticker)
        markets = e.get("markets", [])
        print(f"[{idx}] {ticker}: {title}")
        print(f"    Constituent Markets: {len(markets)}")
        if len(markets) < 2:
            print("    Fewer than two markets; skipping event.")
            print("-" * 76)
            continue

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
            # Assumed events may be solved, but no result is risk-free.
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

        # Build the book (asks and bids on both sides); any failed book fetch skips the event.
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

        num = len(markets)
        remaining = capital

        def plan(levels, basket):
            return plan_basket(
                levels, num, basket, queue_haircut=config.queue_haircut, fee_multiplier=fee_multiplier,
                days_to_expiry=days, annual_hurdle_rate=config.annual_hurdle_rate,
                max_capital=remaining, fee_type=fee_type,
            )

        if yes_ok:
            canonical_asks = book.get_canonical_asks()
            outcomes_covered = len({lvl.outcome_idx for lvl in canonical_asks})
            print(f"    [YES Depth]: {len(canonical_asks)} ask levels across {outcomes_covered}/{num} outcomes.")
            if not canonical_asks:
                print("    [YES]: No resting liquidity found in book.")
            elif outcomes_covered == num:
                res = plan(canonical_asks, "yes")
                if res["arbitrage_found"]:
                    _print_live_plan(res, book, "yes", num, config, fee_multiplier,
                                     coverage.conditional_label if coverage.assumed else "")
                    if remaining is not None:
                        remaining = max(0.0, remaining - res["total_cost"])
                else:
                    top_sum = sum(
                        min(lvl.price for lvl in canonical_asks if lvl.outcome_idx == m)
                        for m in range(num)
                    )
                    edge = top_of_book_edge("yes", canonical_asks, num, fee_multiplier)
                    print(f"    Top-of-Book Ask Sum: ${top_sum:.4f}; edge after fees {_money(edge)} (no trade)")
            else:
                print("    [YES]: Some outcomes have no resting asks; basket unavailable.")

        if no_ok:
            no_asks = book.get_no_asks()
            no_outcomes = len({lvl.outcome_idx for lvl in no_asks})
            print(f"    [NO Depth]: {len(no_asks)} NO ask levels (from YES bids) across {no_outcomes}/{num} outcomes.")
            edge = top_of_book_edge("no", no_asks, num, fee_multiplier)
            res = plan(no_asks, "no") if no_asks and remaining != 0.0 else {"arbitrage_found": False}
            if res["arbitrage_found"]:
                _print_live_plan(res, book, "no", num, config, fee_multiplier, NO_BASKET_LABEL)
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
        help="Mutually exclusive events to scan (for --mode live, default 5; at most 20 API pages are read)",
    )
    # Execution assumptions (replay, benchmark and live). None of these is measured.
    parser.add_argument("--latency-ms", type=float, default=DEFAULT_LATENCY_MS,
                        help=f"Assumed order latency in ms (default {DEFAULT_LATENCY_MS:g})")
    parser.add_argument("--half-life-ms", type=float, default=DEFAULT_HALF_LIFE_MS,
                        help=f"Assumed half-life of a displayed opportunity in ms (default {DEFAULT_HALF_LIFE_MS:g}); "
                             "each leg fills with p = 0.5 ** (latency / half-life)")
    parser.add_argument("--queue-haircut", type=float, default=DEFAULT_QUEUE_HAIRCUT,
                        help=f"Assumed share of displayed depth a basket is sized on (default {DEFAULT_QUEUE_HAIRCUT:g})")
    parser.add_argument("--leg-correlation", type=float, default=DEFAULT_LEG_CORRELATION,
                        help="Assumed rho in [0, 1]: chance one draw decides every leg's fill (default 0)")
    parser.add_argument("--unwind-slippage", type=float, default=DEFAULT_UNWIND_SLIPPAGE,
                        help=f"Assumed $ below the bid when unwinding a filled leg (default {DEFAULT_UNWIND_SLIPPAGE:g})")
    parser.add_argument("--capital", type=float, default=DEFAULT_REPLAY_CAPITAL,
                        help=f"Capital limit: per session in --mode replay, per event in --mode live "
                             f"(default {DEFAULT_REPLAY_CAPITAL:g}; 0 or less = no limit)")
    parser.add_argument("--event", type=str, help="Event ticker to record (--mode record) or scan (--mode live)")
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

    try:
        config = assumed_config(
            latency_ms=args.latency_ms,
            half_life_ms=args.half_life_ms,
            queue_haircut=args.queue_haircut,
            leg_correlation=args.leg_correlation,
            unwind_slippage=args.unwind_slippage,
        )
    except ValueError as e:
        parser.error(str(e))

    if args.limit <= 0:
        parser.error("--limit must be positive")
    capital = args.capital if args.capital > 0 else None
    if args.mode == "replay":
        run_replay(args.dataset, config=config, capital=capital)
    elif args.mode == "live":
        run_live_scanner(limit=args.limit, config=config, capital=capital, event=args.event)
    elif args.mode == "benchmark":
        run_benchmark(config)


if __name__ == "__main__":
    main()

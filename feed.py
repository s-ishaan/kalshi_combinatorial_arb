"""
feed.py: Kalshi public API adapter (live market data), order book parser,
snapshot recorder, and snapshot replay engine.
"""
from dataclasses import dataclass
import dataclasses
from datetime import datetime, timezone
from typing import Callable, List, Dict, Any, Optional, Set, Tuple
import json
import os
import time
import urllib.parse
import urllib.request
import urllib.error

from book import BookLevel, ContractType, OrderBook
from solver import NO_BASKET, YES_BASKET, solve_combinatorial_arbitrage
from backtest import BacktestConfig, simulate_execution, sizing_factor, top_of_book_edge
from legrisk import (
    DEFAULT_MC_PATHS,
    DEFAULT_SEED,
    LegRiskModel,
    legs_from_plan,
    plan_basket,
    session_distribution,
    summarize,
)
from fees import effective_fee_settings, is_supported_fee_type, resolve_fee_settings
from coverage import (
    SOLVABLE_STATUSES,
    STATUSES,
    check_coverage,
    load_allowlist,
    resolve_snapshot_step,
    strike_step_basis_for_series,
    strike_step_for_series,
)


class KalshiHTTPError(RuntimeError):
    """HTTP error from the Kalshi API. Carries the status code and any Retry-After value."""

    def __init__(self, message: str, status: int, retry_after_sec: Optional[float] = None):
        super().__init__(message)
        self.status = status
        self.retry_after_sec = retry_after_sec


class KalshiPublicClient:
    """
    Client for unauthenticated public market data from Kalshi's v2 REST API.
    Does not require API keys or credentials for public L2 order book reads.
    """
    BASE_URL = os.getenv("KALSHI_API_BASE_URL", "https://api.elections.kalshi.com/trade-api/v2")

    def __init__(self, timeout_sec: float = 10.0):
        self.timeout_sec = timeout_sec

    def _get(self, endpoint: str) -> Dict[str, Any]:
        url = f"{self.BASE_URL}{endpoint}"
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "KalshiArbResearch/1.0 (Academic/Backtesting Engine)",
                "Accept": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            retry_after: Optional[float] = None
            try:
                header = e.headers.get("Retry-After") if e.headers else None
                retry_after = float(header) if header else None
            except (TypeError, ValueError):
                retry_after = None
            raise KalshiHTTPError(
                f"Kalshi API HTTP {e.code}: {e.reason} ({url})", status=e.code, retry_after_sec=retry_after
            ) from e
        except urllib.error.URLError as e:
            raise RuntimeError(f"Failed to connect to Kalshi API: {e.reason}") from e

    def get_mutually_exclusive_events(
        self, limit: int = 50, max_pages: int = 20, page_size: int = 200
    ) -> List[Dict[str, Any]]:
        """
        Returns up to `limit` open events flagged mutually_exclusive=True with >= 2 markets.
        Follows the API cursor until that many are found or `max_pages` pages have been read.
        """
        found: List[Dict[str, Any]] = []
        cursor: Optional[str] = None
        for _ in range(max_pages):
            query = f"/events?status=open&with_nested_markets=true&limit={page_size}"
            if cursor:
                query += f"&cursor={urllib.parse.quote(cursor)}"
            data = self._get(query)
            for e in data.get("events", []) or []:
                if e.get("mutually_exclusive") is True and len(e.get("markets", []) or []) >= 2:
                    found.append(e)
                    if len(found) >= limit:
                        return found
            cursor = data.get("cursor")
            if not cursor:
                break
        return found

    def get_event(self, event_ticker: str) -> Dict[str, Any]:
        """Fetches full metadata and nested market tickers for a specific event."""
        data = self._get(f"/events/{event_ticker}?with_nested_markets=true")
        return data.get("event", {})

    def get_series(self, series_ticker: str) -> Dict[str, Any]:
        """Fetches series metadata, including fee_type and fee_multiplier."""
        data = self._get(f"/series/{series_ticker}")
        series = data.get("series")
        if not series:
            raise ValueError(f"Series response for {series_ticker} had no series data")
        return series

    def get_orderbook(self, market_ticker: str) -> Dict[str, Any]:
        """Fetches raw L2 order book depth for a specific contract ticker."""
        return self._get(f"/markets/{market_ticker}/orderbook")

    def get_event_orderbooks(self, event_ticker: str) -> Dict[str, Any]:
        """
        Fetches the order books of all constituent markets of an event.

        The books are fetched one after another, not atomically, so they are NOT a
        synchronized snapshot: each book reflects the market at its own fetch time.
        For recording, use record_event_snapshots, which saves per-book fetch times
        and retries failed fetches.
        """
        event = self.get_event(event_ticker)
        markets = event.get("markets", [])
        if not markets:
            raise ValueError(f"Event {event_ticker} has no nested markets.")

        snapshot: Dict[str, Any] = {
            "timestamp": time.time(),
            "event_ticker": event_ticker,
            "event_title": event.get("title", ""),
            "markets": [],
        }

        for m in markets:
            ticker = m["ticker"]
            subtitle = m.get("yes_sub_title") or m.get("subtitle") or ticker
            ob_data = self.get_orderbook(ticker)
            snapshot["markets"].append({
                "ticker": ticker,
                "subtitle": subtitle,
                "orderbook": ob_data,
            })

        return snapshot


def parse_kalshi_orderbook(book: OrderBook, outcome_idx: int, ob_json: Dict[str, Any]) -> int:
    """
    Parses a Kalshi order book payload into the book's YES asks and NO asks.

    Kalshi Market Microstructure Identity:
      Kalshi's internal matching engine stores resting limit orders as bids.
      - A resting bid to buy NO at price p_no with quantity q is synthetically
        equivalent to an ASK to sell YES at (1.00 - p_no) with quantity q.
      - Therefore, any combinatorial basket buyer purchasing YES contracts across outcomes
        executes against resting NO bids (no_dollars) in Kalshi's book.
      - Likewise a resting YES bid at p (yes_dollars) is a NO ask at (1.00 - p), which a
        NO-basket buyer takes. These go to book.get_no_asks(), never to the YES asks.

    Returns:
        Number of valid YES-ask price levels added for this outcome (NO-ask levels from
        YES bids are added to the book but not counted).
    """
    levels_added = 0
    raw_ob = ob_json.get("orderbook", ob_json)

    # 1. Floating-point dollar representation (orderbook_fp)
    if "orderbook_fp" in raw_ob:
        fp = raw_ob["orderbook_fp"]
        # Resting NO bids -> Synthetic YES asks @ (1.00 - p_no)
        for level in fp.get("no_dollars", []):
            try:
                p_no = float(level[0])
                qty = float(level[1])
                if 0.0 < p_no < 1.0 and qty > 0:
                    book.add_synthetic_no_bid(outcome_idx, p_no, qty)
                    levels_added += 1
            except (ValueError, IndexError):
                continue

        # Resting YES bids -> Synthetic NO asks @ (1.00 - p_yes)
        for level in fp.get("yes_dollars", []) or []:
            try:
                p_yes = float(level[0])
                qty = float(level[1])
                if 0.0 < p_yes < 1.0 and qty > 0:
                    book.add_yes_bid(outcome_idx, p_yes, qty)
            except (ValueError, IndexError, TypeError):
                continue

        # Resting YES asks (if exchange provides explicit YES ask tiers)
        for level in fp.get("yes_asks_dollars", []):
            try:
                p_yes = float(level[0])
                qty = float(level[1])
                if 0.0 < p_yes < 1.0 and qty > 0:
                    book.add_direct_yes_ask(outcome_idx, p_yes, qty)
                    levels_added += 1
            except (ValueError, IndexError):
                continue

    # 2. Legacy integer cent representation (orderbook with cent prices 1..99)
    elif "no" in raw_ob or "yes" in raw_ob:
        for level in raw_ob.get("no", []):
            try:
                p_no = float(level[0]) / 100.0
                qty = float(level[1])
                if 0.0 < p_no < 1.0 and qty > 0:
                    book.add_synthetic_no_bid(outcome_idx, p_no, qty)
                    levels_added += 1
            except (ValueError, IndexError):
                continue

        for level in raw_ob.get("yes", []) or []:
            try:
                p_yes = float(level[0]) / 100.0
                qty = float(level[1])
                if 0.0 < p_yes < 1.0 and qty > 0:
                    book.add_yes_bid(outcome_idx, p_yes, qty)
            except (ValueError, IndexError, TypeError):
                continue

        for level in raw_ob.get("yes_asks", []):
            try:
                p_yes = float(level[0]) / 100.0
                qty = float(level[1])
                if 0.0 < p_yes < 1.0 and qty > 0:
                    book.add_direct_yes_ask(outcome_idx, p_yes, qty)
                    levels_added += 1
            except (ValueError, IndexError):
                continue

    return levels_added


# ------------------------------------------------------------------------------
# Time to close
# ------------------------------------------------------------------------------
def parse_iso_utc(value: Any) -> Optional[float]:
    """Parses an ISO-8601 time such as "2026-12-24T04:59:00Z" to a Unix timestamp; None if invalid."""
    if not isinstance(value, str) or not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def time_to_close(
    markets: List[Dict[str, Any]], now_ts: float
) -> Tuple[Optional[float], Optional[str], bool]:
    """
    Days from now_ts until the event's capital is released, from its markets' times.

    Per market, expected_expiration_time is preferred over close_time when present
    (capital is locked until settlement, not just until trading closes); the event uses
    the latest such time among its markets. Returns (days, field used, past_close):
      - days is None when no market has either time (callers assume a configured value);
      - past_close is True when now_ts is at or after the latest close_time, or at or
        after the chosen time (then days is <= 0 and the snapshot can't be traded).
    """
    expiries: List[Tuple[float, str]] = []
    closes: List[float] = []
    for m in markets or []:
        close = parse_iso_utc(m.get("close_time"))
        expected = parse_iso_utc(m.get("expected_expiration_time"))
        if close is not None:
            closes.append(close)
        if expected is not None:
            expiries.append((expected, "expected_expiration_time"))
        elif close is not None:
            expiries.append((close, "close_time"))
    if not expiries:
        return None, None, False
    expiry, field = max(expiries)
    days = (expiry - now_ts) / 86400.0
    past_close = days <= 0 or (bool(closes) and now_ts >= max(closes))
    return days, field, past_close


# ------------------------------------------------------------------------------
# Dataset source labels
# ------------------------------------------------------------------------------
SOURCE_LABELS = {
    "synthetic": "SYNTHETIC FIXTURE",
    "kalshi_live": "KALSHI RECORDING",
}
UNKNOWN_SOURCE_LABEL = "UNKNOWN SOURCE"


def label_for_sources(sources: Set[Optional[str]]) -> str:
    """
    Maps the set of "source" values seen in a dataset to a heading label.
    Only a single, known source gets a specific label; a missing key, an unknown
    value, a mix of sources or an empty file all give UNKNOWN SOURCE.
    """
    if len(sources) == 1:
        (only,) = tuple(sources)
        return SOURCE_LABELS.get(only, UNKNOWN_SOURCE_LABEL)
    return UNKNOWN_SOURCE_LABEL


def parse_snapshot_line(line: str) -> Optional[Dict[str, Any]]:
    """
    Parses one JSONL line into a snapshot dict. Returns None for a malformed line
    (e.g. one cut off by an interrupted write) or a line that is not a JSON object.
    """
    try:
        value = json.loads(line)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def dataset_source_label(file_path: str) -> str:
    """
    Reads every snapshot's "source" key in a JSONL file and returns its heading label.
    Malformed lines are skipped.
    """
    sources: Set[Optional[str]] = set()
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            snapshot = parse_snapshot_line(line)
            if snapshot is not None:
                sources.add(snapshot.get("source"))
    return label_for_sources(sources)


# ------------------------------------------------------------------------------
# Live recorder
# ------------------------------------------------------------------------------
def default_recording_path(event_ticker: str, now: Optional[float] = None) -> str:
    """Default output path: data/recorded/<event_ticker>_<UTC date>.jsonl"""
    ts = time.time() if now is None else now
    date = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")
    return os.path.join("data", "recorded", f"{event_ticker}_{date}.jsonl")


def ensure_trailing_newline(path: str) -> bool:
    """
    If a non-empty file does not end in a newline (its last line was cut off, e.g. by
    an interrupted write), appends one so the next snapshot starts on its own line.
    The cut-off line is left in place; replay skips it as malformed.
    Returns True if a newline was added.
    """
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            if f.tell() == 0:
                return False
            f.seek(-1, os.SEEK_END)
            if f.read(1) == b"\n":
                return False
    except FileNotFoundError:
        return False
    with open(path, "ab") as f:
        f.write(b"\n")
    return True


def _fetch_with_retry(
    fn: Callable[[], Any],
    max_retries: int,
    backoff_base_sec: float,
    sleep_fn: Callable[[float], None],
    max_backoff_sec: float = 30.0,
):
    """
    Calls fn(), retrying up to max_retries times with exponential backoff
    (base, 2*base, 4*base, ...). Any exception is retried, including HTTP 429;
    for an HTTP error with a Retry-After header, the wait is at least that long.

    Returns (result, error_text, attempts); result is None when every attempt failed.
    """
    last_error = ""
    for attempt in range(max_retries + 1):
        try:
            return fn(), None, attempt + 1
        except KeyboardInterrupt:
            raise
        except Exception as e:  # noqa: BLE001 - one bad fetch must not stop the recording
            last_error = f"{type(e).__name__}: {e}"
            if attempt == max_retries:
                break
            wait = backoff_base_sec * (2 ** attempt)
            retry_after = getattr(e, "retry_after_sec", None)
            if retry_after:
                wait = max(wait, retry_after)
            sleep_fn(min(wait, max_backoff_sec))
    return None, last_error, max_retries + 1


def fetch_series(
    client: "KalshiPublicClient",
    series_ticker: Optional[str],
    series_cache: Optional[Dict[str, Tuple[Optional[Dict[str, Any]], Optional[str]]]] = None,
    max_retries: int = 3,
    backoff_base_sec: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Fetches /series/<ticker> with retries (cached per series). Returns (series, error)."""
    if not series_ticker:
        return None, "series: unknown series_ticker"
    if series_cache is not None and series_ticker in series_cache:
        return series_cache[series_ticker]
    series, err, _ = _fetch_with_retry(
        lambda: client.get_series(series_ticker), max_retries, backoff_base_sec, sleep_fn
    )
    result = (series, f"series: {err}" if err else None)
    if series_cache is not None:
        series_cache[series_ticker] = result
    return result


def fetch_fee_settings(
    client: "KalshiPublicClient",
    event_ticker: str,
    event: Optional[Dict[str, Any]] = None,
    series_cache: Optional[Dict[str, Tuple[Optional[Dict[str, Any]], Optional[str]]]] = None,
    max_retries: int = 3,
    backoff_base_sec: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Dict[str, Any]:
    """
    Determines the fee type and multiplier in force for an event, with retries: the
    series fee settings (/series/<ticker>, cached per series) and the event's own
    fee_type_override / fee_multiplier_override (/events/<ticker>, fetched unless
    event is given). See fees.resolve_fee_settings.

    Returns {"fee_type", "fee_multiplier", "fee_source", "fee_error"}.
    """
    event_error: Optional[str] = None
    if event is None:
        event, err, _ = _fetch_with_retry(
            lambda: client.get_event(event_ticker), max_retries, backoff_base_sec, sleep_fn
        )
        if not event:
            event_error = f"event: {err or 'no event data'}"
    series, series_error = fetch_series(
        client, (event or {}).get("series_ticker"), series_cache, max_retries, backoff_base_sec, sleep_fn
    )
    return resolve_fee_settings(series, event, series_error=series_error, event_error=event_error)


def _step_as_number(step) -> Optional[float]:
    """Strike steps are saved as JSON numbers (null if unknown); replay reads them back via str()."""
    return None if step is None else float(step)


def capture_event_snapshot(
    client: "KalshiPublicClient",
    event_ticker: str,
    cached_event: Optional[Dict[str, Any]] = None,
    max_retries: int = 3,
    backoff_base_sec: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    time_fn: Callable[[], float] = time.time,
    series: Optional[Dict[str, Any]] = None,
    series_error: Optional[str] = None,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """
    Captures one snapshot of an event's order books, fetched in sequence (not atomically).

    Fees: the event's fee_type_override / fee_multiplier_override (from this snapshot's
    event fetch, or the cached event if it failed) are resolved against the series fee
    settings and saved as fee_type, fee_multiplier, fee_source and fee_error.

    Returns (snapshot, event_metadata). If the event metadata fetch fails, the last
    good metadata (cached_event) is reused and the error is saved in "event_error".
    A book that still fails after retries is saved as orderbook: null with its error
    text, and the snapshot is marked complete: false.
    """
    started_at = time_fn()

    event, event_error, _ = _fetch_with_retry(
        lambda: client.get_event(event_ticker), max_retries, backoff_base_sec, sleep_fn
    )
    if not event:
        event_error = event_error or "Event response had no event data"
        event = cached_event

    fee_settings = resolve_fee_settings(
        series,
        event,
        series_error=series_error,
        event_error=(
            f"event: {event_error}" + ("; fee override from last good event" if event else "")
            if event_error else None
        ),
    )

    snapshot: Dict[str, Any] = {
        "timestamp": started_at,
        "started_at": started_at,
        "ended_at": None,
        "source": "kalshi_live",
        "event_ticker": event_ticker,
        "series_ticker": (event or {}).get("series_ticker"),
        "event_title": (event or {}).get("title"),
        "mutually_exclusive": (event or {}).get("mutually_exclusive"),
        "strike_step": _step_as_number(strike_step_for_series((event or {}).get("series_ticker"))),
        "strike_step_basis": strike_step_basis_for_series((event or {}).get("series_ticker")),
        "fee_type": (fee_settings or {}).get("fee_type"),
        "fee_multiplier": (fee_settings or {}).get("fee_multiplier"),
        "fee_source": (fee_settings or {}).get("fee_source", "unavailable"),
        "fee_error": (fee_settings or {}).get("fee_error"),
        "complete": True,
        "event_error": event_error,
        "fetch_spread_sec": None,
        "markets": [],
    }

    markets = (event or {}).get("markets") or []
    if not markets:
        snapshot["complete"] = False
        snapshot["event_error"] = event_error or "Event has no nested markets"

    fetch_times: List[float] = []
    for m in markets:
        ticker = m.get("ticker")
        ob, err, attempts = _fetch_with_retry(
            lambda: client.get_orderbook(ticker), max_retries, backoff_base_sec, sleep_fn
        )
        fetched_at = time_fn()
        if ob is None:
            snapshot["complete"] = False
        else:
            fetch_times.append(fetched_at)
        snapshot["markets"].append({
            "ticker": ticker,
            # The API names this field yes_sub_title; older payloads use subtitle.
            "subtitle": m.get("yes_sub_title") or m.get("subtitle"),
            "fetched_at": fetched_at if ob is not None else None,
            "close_time": m.get("close_time"),
            # When the market is expected to settle (capital is locked until then); null if absent.
            "expected_expiration_time": m.get("expected_expiration_time"),
            "strike_type": m.get("strike_type"),
            "floor_strike": m.get("floor_strike"),
            "cap_strike": m.get("cap_strike"),
            "status": m.get("status"),
            "orderbook": ob,
            "error": err,
            "attempts": attempts,
        })

    if fetch_times:
        snapshot["fetch_spread_sec"] = max(fetch_times) - min(fetch_times)
    snapshot["ended_at"] = time_fn()
    return snapshot, event


def record_event_snapshots(
    event_ticker: str,
    num_snapshots: Optional[int] = None,
    interval_sec: float = 60.0,
    output_path: Optional[str] = None,
    client: Optional["KalshiPublicClient"] = None,
    max_retries: int = 3,
    backoff_base_sec: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    time_fn: Callable[[], float] = time.time,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Polls a live Kalshi event and appends L2 order book snapshots to a JSONL file.

    - Appends; never overwrites. Creates the output folder if missing.
      Default path: data/recorded/<event_ticker>_<UTC date>.jsonl
    - The interval is measured start to start, so fetch time does not add drift.
      If a snapshot overruns the interval, the next one starts immediately and the
      schedule restarts from there (no burst of catch-up snapshots).
    - num_snapshots=None records until interrupted. Ctrl-C stops cleanly: each saved
      line is a whole snapshot, and a snapshot still being fetched is discarded.

    Returns a summary dict: path, snapshots_saved, incomplete, max_fetch_spread_sec,
    late_starts, interrupted.
    """
    client = client or KalshiPublicClient()
    path = output_path or default_recording_path(event_ticker, time_fn())
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)

    # The series fee settings are fetched once, at the start (or at the first snapshot
    # whose event fetch succeeds, if the event is unavailable now). The event's fee
    # overrides are re-read from every snapshot's event fetch.
    series: Optional[Dict[str, Any]] = None
    series_error: Optional[str] = None
    series_fetched = False
    start_event, _, _ = _fetch_with_retry(
        lambda: client.get_event(event_ticker), max_retries, backoff_base_sec, sleep_fn
    )
    if start_event and start_event.get("series_ticker"):
        series, series_error = fetch_series(
            client, start_event["series_ticker"], None, max_retries, backoff_base_sec, sleep_fn
        )
        series_fetched = True

    repaired = ensure_trailing_newline(path)
    if repaired and verbose:
        print(f"  [!] {path} did not end in a newline (cut-off last line); added one before appending.")

    summary: Dict[str, Any] = {
        "path": path,
        "repaired_cut_off_line": repaired,
        "fee_settings": None,
        "snapshots_saved": 0,
        "incomplete": 0,
        "max_fetch_spread_sec": None,
        "late_starts": 0,
        "interrupted": False,
    }

    if verbose:
        count_text = "until Ctrl-C" if num_snapshots is None else f"{num_snapshots} snapshots"
        print(f"Recording '{event_ticker}' every {interval_sec:g}s, {count_text}, appending to {path}")

    cached_event: Optional[Dict[str, Any]] = None
    next_start = time_fn()
    i = 0
    try:
        with open(path, "a", encoding="utf-8") as f:
            while num_snapshots is None or i < num_snapshots:
                wait = next_start - time_fn()
                if wait > 0:
                    sleep_fn(wait)
                elif i > 0 and wait < 0:
                    summary["late_starts"] += 1
                    next_start = time_fn()

                if not series_fetched and cached_event and cached_event.get("series_ticker"):
                    series, series_error = fetch_series(
                        client, cached_event["series_ticker"], None, max_retries, backoff_base_sec, sleep_fn
                    )
                    series_fetched = True

                snapshot, event = capture_event_snapshot(
                    client, event_ticker, cached_event,
                    max_retries=max_retries, backoff_base_sec=backoff_base_sec,
                    sleep_fn=sleep_fn, time_fn=time_fn,
                    series=series, series_error=series_error,
                )
                if event:
                    cached_event = event
                summary["fee_settings"] = {
                    k: snapshot[k] for k in ("fee_type", "fee_multiplier", "fee_source", "fee_error")
                }

                f.write(json.dumps(snapshot) + "\n")
                f.flush()
                os.fsync(f.fileno())

                i += 1
                summary["snapshots_saved"] += 1
                if not snapshot["complete"]:
                    summary["incomplete"] += 1
                spread = snapshot["fetch_spread_sec"]
                if spread is not None and (
                    summary["max_fetch_spread_sec"] is None or spread > summary["max_fetch_spread_sec"]
                ):
                    summary["max_fetch_spread_sec"] = spread

                if verbose:
                    total = "?" if num_snapshots is None else num_snapshots
                    status = "complete" if snapshot["complete"] else "INCOMPLETE"
                    spread_text = "n/a" if spread is None else f"{spread:.2f}s"
                    print(
                        f"  [Snapshot {i}/{total}] {len(snapshot['markets'])} markets, {status}, "
                        f"book fetch spread {spread_text}"
                    )

                next_start += interval_sec
    except KeyboardInterrupt:
        summary["interrupted"] = True

    if verbose:
        print_recording_summary(summary)
    return summary


def print_recording_summary(summary: Dict[str, Any]) -> None:
    spread = summary["max_fetch_spread_sec"]
    print("\n" + "=" * 76)
    print("  RECORDING SUMMARY" + ("  (stopped by Ctrl-C)" if summary["interrupted"] else ""))
    print("=" * 76)
    print(f"  Output File:             {summary['path']}")
    fee = summary.get("fee_settings") or {}
    print(
        f"  Fee Settings:            type={fee.get('fee_type')}, multiplier={fee.get('fee_multiplier')}, "
        f"source={fee.get('fee_source')}" + (f" (error: {fee['fee_error']})" if fee.get("fee_error") else "")
    )
    print(f"  Snapshots Saved:         {summary['snapshots_saved']}")
    print(f"  Incomplete Snapshots:    {summary['incomplete']}")
    print(f"  Late Starts:             {summary['late_starts']}")
    print(
        "  Max Book Fetch Spread:   "
        + ("n/a" if spread is None else f"{spread:.3f}s (first to last book fetch in one snapshot)")
    )
    print("=" * 76)


@dataclass
class ReplayTradeRecord:
    """
    One planned trade. Its planned figures assume every leg fills; the leg-risk fields
    are its P&L distribution at the replay's leg correlation (legrisk.py).
    """
    timestamp: float
    iso_time: str
    planned_profit: float      # if all legs fill; never "realized"
    capital_deployed: float    # the full planned cost, locked whether or not legs fill
    guaranteed_payout: float   # if all legs fill
    planned_return: float      # planned_profit / capital_deployed, not annualised
    leg_fill_probability: float
    marginal_values: List[float]
    days_to_expiry: float = 0.0
    coverage_status: str = "verified"   # the snapshot's coverage status
    basket: str = "yes"                 # "yes" or "no"
    legs: int = 0
    expected_pnl: float = 0.0
    p_loss: float = 0.0
    p_all_fill: float = 0.0
    p5: float = 0.0
    p50: float = 0.0
    p95: float = 0.0
    worst_case: float = 0.0              # unsold contracts marked at best bid - slippage
    worst_case_unsold_zero: float = 0.0  # if unsold contracts end up worth 0
    unsold_contracts: float = 0.0        # most contracts left unsold, marked, in any pattern
    break_even_p: Optional[float] = None
    negative_ev: bool = False
    method: str = "exact"


# Trade/edge sets reported separately by the replay.
YES_VERIFIED_SET = "yes_verified"
YES_ASSUMED_SET = "yes_assumed"
NO_SET = "no"
BASKET_SETS = (YES_VERIFIED_SET, YES_ASSUMED_SET, NO_SET)
NO_BASKET_LABEL = "NO basket: relies on at most one YES"


def basket_set(basket: str, coverage_status: str) -> str:
    """The reporting set of a trade or edge: YES-verified, YES-assumed or NO."""
    if basket == NO_BASKET:
        return NO_SET
    return YES_ASSUMED_SET if coverage_status == "assumed" else YES_VERIFIED_SET


def no_basket_allowed(mutually_exclusive: Any, coverage_status: str) -> Tuple[bool, Optional[str]]:
    """
    The NO basket needs only "at most one YES": mutually_exclusive must be true, and the
    coverage check must not have found an overlap (two markets covering one value could
    both resolve YES). Verified, assumed, gap and unverified events are all allowed.
    Returns (allowed, refusal reason key).
    """
    if mutually_exclusive is not True:
        return False, "not_mutually_exclusive"
    if coverage_status == "overlap":
        return False, "overlap"
    return True, None


def _money(x: float, width: int = 9) -> str:
    """Signed dollars right-aligned in width, e.g. '  -$6.65'."""
    text = f"{'-' if x < 0 else ''}${abs(x):,.2f}"
    return f"{text:>{width}}"


class ReplayHarness:
    """
    Event-driven replay harness.
    Replays a sequence of L2 market snapshots from a JSONL file (e.g. the synthetic
    fixture, or a file written by record_event_snapshots), solves for combinatorial arbitrage,
    and applies execution realism (queue priority haircuts & latency decay).

    Session accounting (all reset at the start of run()):
      - Used depth is tracked per (market ticker, basket, price), so the same resting
        liquidity is never bought twice: an unchanged book offers nothing new, and only
        quantity added since the last trade is available.
      - capital_cap is one limit for the whole session, shared by both baskets.
        Capital stays locked until the replay ends.
    """
    def __init__(
        self,
        replay_file_path: str,
        config: Optional[BacktestConfig] = None,
        capital_cap: Optional[float] = 1000.0,
    ):
        self.replay_file_path = replay_file_path
        self.config = config or BacktestConfig()
        self.capital_cap = capital_cap
        self.trade_log: List[ReplayTradeRecord] = []
        self.total_snapshots_processed: int = 0
        self.incomplete_snapshots_skipped: int = 0
        self.unsupported_fee_type_skipped: int = 0
        self.malformed_lines_skipped: int = 0
        self.past_close_skipped: int = 0
        self.expiry_notes: Set[str] = set()
        self.coverage_skipped: Dict[str, int] = {s: 0 for s in STATUSES if s not in SOLVABLE_STATUSES}
        self.coverage_reasons: Dict[str, str] = {}
        self.coverage_solved: Dict[str, int] = {s: 0 for s in SOLVABLE_STATUSES}
        self.assumptions: Set[str] = set()
        self.no_evaluated: int = 0
        self.no_refused: Dict[str, int] = {"overlap": 0, "not_mutually_exclusive": 0}
        self.edges: Dict[str, Dict[str, Any]] = {}
        self.snapshots_with_opportunity: int = 0
        self.opportunity_snapshots: Dict[str, int] = {YES_BASKET: 0, NO_BASKET: 0}
        self.episodes: Dict[str, int] = {YES_BASKET: 0, NO_BASKET: 0}
        self._in_episode: Dict[str, bool] = {YES_BASKET: False, NO_BASKET: False}
        self.sources: Set[Optional[str]] = set()
        self.fee_notes: Set[str] = set()
        self.fee_multipliers_used: Set[float] = set()
        # (basket) -> {(market ticker, price): used contracts}; see run().
        self.used_depth: Dict[str, Dict[Tuple[str, float], float]] = {YES_BASKET: {}, NO_BASKET: {}}
        # rho -> each trade's P&L distribution (for session summaries)
        self._trade_dists: Dict[float, List[Dict[str, Any]]] = {}
        self.capital_deployed_so_far: float = 0.0

    def run(self) -> Dict[str, Any]:
        """
        Replays each snapshot in the dataset file, in order. Never calls the network.
        Malformed lines (e.g. cut off by an interrupted write) are skipped and counted.
        The YES basket is only solved when coverage.check_coverage says the snapshot's
        brackets tile every result: "verified" (step basis rules, or allowlisted) or
        "assumed" (step basis history). The step and basis come from
        coverage.resolve_snapshot_step. Verified and assumed snapshots, trades and P&L
        are reported separately; snapshots with any other status are skipped for the
        YES basket and counted per status (these counters describe YES-basket
        eligibility only).

        The NO basket is evaluated on every usable snapshot where mutually_exclusive is
        true and coverage is not "overlap" (see no_basket_allowed), whatever its YES
        coverage. Both baskets can trade on the same snapshot: they take different
        liquidity (YES asks come from NO bids, NO asks from YES bids). Trades are
        reported as YES-verified, YES-assumed and NO, and so is each set's best
        top-of-book edge (backtest.top_of_book_edge).

        Liquidity: for each basket evaluated on a snapshot, before solving, every
        tracked level is reconciled with the displayed book:
            used      = min(used, displayed quantity)
            used      = 0 if the level is no longer displayed
            available = displayed - used
        After a trade, (contracts taken / effective fill factor) is added to used: the
        haircut treats the rest of that depth as lost to competitors, so it does not
        come back on the next snapshot. A snapshot skipped for a basket leaves that
        basket's state alone.

        Capital: capital_cap (None = unlimited) is a session limit shared by both
        baskets; each solve gets remaining = max(0, cap - deployed so far), YES first,
        then NO. Order rounding may exceed it by at most $0.01 per outcome.

        Fees come from each snapshot's saved fee_type and fee_multiplier (config's own
        fee settings are overridden). A missing or null multiplier is assumed 1.0 and a
        missing type quadratic; snapshots with an unsupported type (e.g. flat) are
        skipped and counted.

        Time to close: each snapshot's days_to_expiry is (latest expected_expiration_time,
        else close_time, among its markets - timestamp) / 86400 (see time_to_close). If no
        market has either, the config's days_to_expiry is used and the report says
        "days to expiry: assumed X". Snapshots at or after close are skipped and counted.

        Reporting separates three things:
          - snapshots with an opportunity: a profitable solve on the full displayed book,
            with the haircut but ignoring used depth and the session cap;
          - episodes: per basket, runs of consecutive snapshots on which that basket was
            evaluated and had an opportunity (snapshots skipped for the basket don't end
            an episode);
          - trades, each with net return = profit / capital (not annualised).
        """
        self.trade_log.clear()
        self.total_snapshots_processed = 0
        self.incomplete_snapshots_skipped = 0
        self.unsupported_fee_type_skipped = 0
        self.malformed_lines_skipped = 0
        self.past_close_skipped = 0
        self.expiry_notes = set()
        self.coverage_skipped = {s: 0 for s in STATUSES if s not in SOLVABLE_STATUSES}
        self.coverage_reasons = {}
        self.coverage_solved = {s: 0 for s in SOLVABLE_STATUSES}
        self.assumptions = set()
        self.no_evaluated = 0
        self.no_refused = {"overlap": 0, "not_mutually_exclusive": 0}
        self.edges = {
            name: {"best": None, "best_timestamp": None, "best_iso_time": None,
                   "positive_snapshots": 0, "snapshots_with_edge": 0}
            for name in BASKET_SETS
        }
        self.snapshots_with_opportunity = 0
        self.opportunity_snapshots = {YES_BASKET: 0, NO_BASKET: 0}
        self.episodes = {YES_BASKET: 0, NO_BASKET: 0}
        self._in_episode = {YES_BASKET: False, NO_BASKET: False}
        self.sources = set()
        allowlist = load_allowlist()
        self.fee_notes = set()
        self.fee_multipliers_used = set()
        self.used_depth = {YES_BASKET: {}, NO_BASKET: {}}
        self.capital_deployed_so_far = 0.0
        self._trade_dists = {rho: [] for rho in self.session_rhos}
        haircut = sizing_factor(self.config)
        p_fill = self.config.leg_fill_probability

        with open(self.replay_file_path, "r", encoding="utf-8") as f:
            for line_idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue

                snapshot = parse_snapshot_line(line)
                if snapshot is None:
                    # e.g. a line cut off by an interrupted write
                    self.malformed_lines_skipped += 1
                    continue
                self.total_snapshots_processed += 1
                self.sources.add(snapshot.get("source"))

                # Snapshots with a missing book are skipped. Files without the key are complete.
                if snapshot.get("complete", True) is False:
                    self.incomplete_snapshots_skipped += 1
                    continue

                raw_fee_type = snapshot.get("fee_type")
                if not is_supported_fee_type(raw_fee_type):
                    self.unsupported_fee_type_skipped += 1
                    continue
                fee_type, fee_multiplier, notes = effective_fee_settings(
                    raw_fee_type, snapshot.get("fee_multiplier")
                )
                self.fee_notes.update(notes)
                self.fee_multipliers_used.add(fee_multiplier)
                ts = snapshot.get("timestamp", float(line_idx))
                days, _, past_close = time_to_close(snapshot.get("markets", []), ts)
                if past_close:
                    self.past_close_skipped += 1
                    continue
                if days is None:
                    days = self.config.days_to_expiry
                    self.expiry_notes.add(f"days to expiry: assumed {days:g}")

                snapshot_config = dataclasses.replace(
                    self.config, fee_type=fee_type, fee_multiplier=fee_multiplier, days_to_expiry=days
                )

                # YES basket: only a basket that provably covers every result.
                step, basis, assumption = resolve_snapshot_step(snapshot)
                coverage = check_coverage(
                    snapshot.get("event_ticker"),
                    snapshot.get("mutually_exclusive"),
                    snapshot.get("markets", []),
                    step,
                    allowlist,
                    step_basis=basis,
                    assumption=assumption,
                )
                yes_ok = coverage.solvable
                if yes_ok:
                    self.coverage_solved[coverage.status] += 1
                    if coverage.assumed:
                        self.coverage_reasons.setdefault(coverage.status, coverage.reason)
                        self.assumptions.add(coverage.conditional_label)
                else:
                    self.coverage_skipped[coverage.status] += 1
                    self.coverage_reasons.setdefault(coverage.status, coverage.reason)

                # NO basket: needs at most one YES, not coverage.
                no_ok, refusal = no_basket_allowed(snapshot.get("mutually_exclusive"), coverage.status)
                if no_ok:
                    self.no_evaluated += 1
                else:
                    self.no_refused[refusal] += 1

                if not (yes_ok or no_ok):
                    continue
                iso_time = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(ts))

                markets = snapshot.get("markets", [])
                num_outcomes = len(markets)
                if num_outcomes < 2:
                    continue

                book = OrderBook(num_outcomes=num_outcomes)
                for outcome_idx, m_data in enumerate(markets):
                    ob = m_data.get("orderbook", {})
                    parse_kalshi_orderbook(book, outcome_idx, ob)

                baskets = []
                if yes_ok:
                    baskets.append((YES_BASKET, book.get_canonical_asks()))
                if no_ok:
                    baskets.append((NO_BASKET, book.get_no_asks()))

                tickers = [m.get("ticker") or f"#{i}" for i, m in enumerate(markets)]
                snapshot_has_opportunity = False
                for basket, levels in baskets:
                    set_name = basket_set(basket, coverage.status)
                    self._record_edge(
                        set_name,
                        top_of_book_edge(basket, levels, num_outcomes, fee_multiplier),
                        ts,
                        iso_time,
                    )

                    # Opportunity: the full displayed book, haircut applied, ignoring used
                    # depth and the session cap. Episodes are runs of these per basket.
                    opportunity = bool(levels) and self._is_opportunity(
                        levels, num_outcomes, snapshot_config, basket
                    )
                    if opportunity:
                        snapshot_has_opportunity = True
                        self.opportunity_snapshots[basket] += 1
                        if not self._in_episode[basket]:
                            self.episodes[basket] += 1
                    self._in_episode[basket] = opportunity

                    # Reconcile used depth with the displayed book; offer only the rest.
                    available, keys, displayed = self._available_levels(basket, levels, tickers)
                    if not available:
                        continue
                    remaining = (
                        None if self.capital_cap is None
                        else max(0.0, self.capital_cap - self.capital_deployed_so_far)
                    )

                    # Plan on displayed depth * queue_haircut (latency doesn't shrink size).
                    plan = plan_basket(
                        available,
                        num_outcomes,
                        basket,
                        queue_haircut=haircut,
                        fee_multiplier=fee_multiplier,
                        days_to_expiry=days,
                        annual_hurdle_rate=snapshot_config.annual_hurdle_rate,
                        max_capital=remaining,
                        balance_precision=snapshot_config.balance_precision,
                        fee_type=fee_type,
                    )

                    if plan["arbitrage_found"] and plan["net_profit"] > 1e-4:
                        # State follows the plan, not random fills: used depth grows by the
                        # planned contracts / haircut, and the full planned cost is locked.
                        used = self.used_depth[basket]
                        for key, taken in zip(keys, plan["allocations"]):
                            if taken > 0 and haircut > 0:
                                used[key] = min(displayed[key], used.get(key, 0.0) + taken / haircut)
                        cost = plan["total_cost"]
                        self.capital_deployed_so_far += cost
                        self.trade_log.append(self._trade_record(
                            plan, book, basket, num_outcomes, fee_multiplier, p_fill,
                            ts, iso_time, days, coverage.status,
                        ))
                if snapshot_has_opportunity:
                    self.snapshots_with_opportunity += 1

        return self.get_summary()

    # Session summaries are reported at these leg correlations (plus the config's).
    session_rhos = (0.0, 0.5, 1.0)

    def _trade_record(
        self, plan, book, basket, num_outcomes, fee_multiplier, p_fill, ts, iso_time, days, coverage_status
    ) -> "ReplayTradeRecord":
        bids = book.get_bids(ContractType.YES if basket == YES_BASKET else ContractType.NO)
        model = LegRiskModel(
            legs_from_plan(plan, bids), basket, num_outcomes,
            planned_profit=plan["net_profit"], planned_cost=plan["total_cost"],
            queue_haircut=sizing_factor(self.config),
            unwind_slippage=self.config.unwind_slippage,
            fee_multiplier=fee_multiplier,
            mc_paths=DEFAULT_MC_PATHS, seed=DEFAULT_SEED,
        )
        rho = self.config.leg_correlation
        rhos = sorted(set(self.session_rhos) | {rho})
        dists = {r: model.distribution(p_fill, r) for r in rhos}
        for r in rhos:
            self._trade_dists.setdefault(r, []).append(dists[r])
        d = summarize(dists[rho])
        cost = plan["total_cost"]
        return ReplayTradeRecord(
            timestamp=ts,
            iso_time=iso_time,
            planned_profit=round(plan["net_profit"], 4),
            capital_deployed=round(cost, 4),
            guaranteed_payout=round(plan["guaranteed_payout"], 4),
            planned_return=round(plan["net_profit"] / cost, 6) if cost > 0 else 0.0,
            leg_fill_probability=round(p_fill, 6),
            marginal_values=plan.get("marginal_values", []),
            days_to_expiry=round(days, 6),
            coverage_status=coverage_status,
            basket=basket,
            legs=d["legs"],
            expected_pnl=d["expected_pnl"],
            p_loss=d["p_loss"],
            p_all_fill=d["p_all_fill"],
            p5=d["p5"],
            p50=d["p50"],
            p95=d["p95"],
            worst_case=d["worst_case"],
            worst_case_unsold_zero=d["worst_case_unsold_zero"],
            unsold_contracts=d["max_unsold_contracts"],
            break_even_p=model.break_even_p(),
            negative_ev=d["expected_pnl"] < 0,
            method=d["method"],
        )

    def session_leg_risk(self, rho: float) -> Dict[str, Any]:
        """Session P&L distribution at a leg correlation, trades independent of each other."""
        return session_distribution(self._trade_dists.get(rho, []), paths=DEFAULT_MC_PATHS, seed=DEFAULT_SEED)

    @staticmethod
    def _is_opportunity(levels: List[BookLevel], num_outcomes: int, config: BacktestConfig, basket: str) -> bool:
        sim = simulate_execution(levels=levels, num_outcomes=num_outcomes, config=config,
                                 capital_cap=None, basket=basket)
        return bool(sim["executed"] and sim["net_pnl"] > 1e-4)

    def _available_levels(
        self, basket: str, levels: List[BookLevel], tickers: List[str]
    ) -> Tuple[List[BookLevel], List[Tuple[str, float]], Dict[Tuple[str, float], float]]:
        """
        Reconciles this basket's used depth with the displayed levels and returns
        (available levels, their (ticker, price) keys, displayed quantity per key).
        """
        displayed: Dict[Tuple[str, float], float] = {}
        for lvl in levels:
            key = (tickers[lvl.outcome_idx], lvl.price)
            displayed[key] = displayed.get(key, 0.0) + lvl.quantity
        # used = min(used, displayed); used = 0 (dropped) if no longer displayed
        self.used_depth[basket] = {
            key: min(used, displayed[key])
            for key, used in self.used_depth[basket].items()
            if key in displayed
        }
        used = self.used_depth[basket]
        available, keys = [], []
        for lvl in levels:
            key = (tickers[lvl.outcome_idx], lvl.price)
            qty = round(lvl.quantity - used.get(key, 0.0), 6)
            if qty > 1e-6:
                available.append(BookLevel(lvl.outcome_idx, lvl.price, qty))
                keys.append(key)
        return available, keys, displayed

    def _record_edge(self, set_name: str, edge: Optional[float], ts: float, iso_time: str) -> None:
        if edge is None:
            return
        rec = self.edges[set_name]
        rec["snapshots_with_edge"] += 1
        if edge > 0:
            rec["positive_snapshots"] += 1
        if rec["best"] is None or edge > rec["best"]:
            rec["best"], rec["best_timestamp"], rec["best_iso_time"] = edge, ts, iso_time

    def get_summary(self) -> Dict[str, Any]:
        """
        Aggregates the session. Planned figures assume every leg fills; expected P&L and
        the leg-risk fields come from legrisk.py at the config's leg correlation.
        """
        total_planned = sum(t.planned_profit for t in self.trade_log)
        total_expected = sum(t.expected_pnl for t in self.trade_log)
        total_capital = sum(t.capital_deployed for t in self.trade_log)

        def totals(trades: List[ReplayTradeRecord]) -> Dict[str, Any]:
            return {
                "trades": len(trades),
                "planned_profit": round(sum(t.planned_profit for t in trades), 4),
                "expected_pnl": round(sum(t.expected_pnl for t in trades), 4),
                "capital_deployed": round(sum(t.capital_deployed for t in trades), 4),
            }

        # YES basket only, by coverage status.
        by_coverage: Dict[str, Dict[str, Any]] = {}
        for status in SOLVABLE_STATUSES:
            trades = [t for t in self.trade_log if t.basket == YES_BASKET and t.coverage_status == status]
            by_coverage[status] = {"snapshots": self.coverage_solved.get(status, 0), **totals(trades)}
        by_set = {
            name: totals([t for t in self.trade_log if basket_set(t.basket, t.coverage_status) == name])
            for name in BASKET_SETS
        }
        no_basket = {
            "snapshots": self.no_evaluated,
            "refused": dict(self.no_refused),
            **by_set[NO_SET],
        }
        edges = {
            name: {**rec, "best": None if rec["best"] is None else round(rec["best"], 6)}
            for name, rec in self.edges.items()
        }
        rhos = sorted(set(self.session_rhos) | {self.config.leg_correlation})
        cfg = self.config

        return {
            "total_snapshots": self.total_snapshots_processed,
            "incomplete_snapshots_skipped": self.incomplete_snapshots_skipped,
            "unsupported_fee_type_skipped": self.unsupported_fee_type_skipped,
            "malformed_lines_skipped": self.malformed_lines_skipped,
            "past_close_skipped": self.past_close_skipped,
            "expiry_notes": sorted(self.expiry_notes),
            "coverage_skipped": dict(self.coverage_skipped),
            "coverage_reasons": dict(self.coverage_reasons),
            "by_coverage": by_coverage,
            "by_set": by_set,
            "no_basket": no_basket,
            "top_of_book_edges": edges,
            "assumptions": sorted(self.assumptions),
            "fee_notes": sorted(self.fee_notes),
            "fee_multipliers_used": sorted(self.fee_multipliers_used),
            "source_label": self.source_label,
            "snapshots_with_opportunity": self.snapshots_with_opportunity,
            "opportunity_snapshots": dict(self.opportunity_snapshots),
            "opportunity_episodes": dict(self.episodes),
            "total_trades_executed": len(self.trade_log),
            "planned_profit": round(total_planned, 4),
            "expected_pnl": round(total_expected, 4),
            "total_capital_deployed": round(total_capital, 4),
            "planned_session_return": round(total_planned / total_capital, 6) if total_capital > 0 else 0.0,
            "expected_session_return": round(total_expected / total_capital, 6) if total_capital > 0 else 0.0,
            "negative_ev_trades": sum(1 for t in self.trade_log if t.negative_ev),
            "assumed_parameters": {
                "latency_ms": cfg.latency_ms,
                "half_life_ms": cfg.half_life_ms,
                "leg_fill_probability": round(cfg.leg_fill_probability, 6),
                "queue_haircut": cfg.queue_haircut,
                "leg_correlation": cfg.leg_correlation,
                "unwind_slippage": cfg.unwind_slippage,
                "capital_cap": self.capital_cap,
            },
            "session_leg_risk": {rho: self.session_leg_risk(rho) for rho in rhos},
            "trade_records": [dict(t.__dict__) for t in self.trade_log],
        }

    @property
    def source_label(self) -> str:
        """Dataset label from the snapshots' "source" key, as seen in the last run()."""
        return label_for_sources(self.sources)

    def print_report(self) -> None:
        """Prints a performance and trade execution summary."""
        summary = self.get_summary()
        params = summary["assumed_parameters"]
        rho = params["leg_correlation"]
        print("\n" + "=" * 76)
        print(f"  {summary['source_label']} REPLAY - EXECUTION REPORT")
        print("=" * 76)
        print(f"  Dataset:                 {self.replay_file_path}")
        print(f"  Snapshots Processed:     {summary['total_snapshots']}")
        print(f"  Malformed Lines Skipped: {summary['malformed_lines_skipped']}")
        print(f"  Incomplete Skipped:      {summary['incomplete_snapshots_skipped']}")
        print(f"  Unsupported Fee Type:    {summary['unsupported_fee_type_skipped']} skipped")
        print(f"  At or After Close:       {summary['past_close_skipped']} skipped")
        # Coverage counters describe YES-basket eligibility only.
        skipped = summary["coverage_skipped"]
        print(
            "  YES Coverage Skipped:    "
            + ", ".join(f"{status} {skipped[status]}" for status in ("gap", "overlap", "unverified"))
            + " (YES-basket eligibility only)"
        )
        by_cov = summary["by_coverage"]
        print(
            "  YES Solved Snapshots:    "
            f"verified {by_cov['verified']['snapshots']}, assumed {by_cov['assumed']['snapshots']}"
        )
        for status, reason in sorted(summary["coverage_reasons"].items()):
            print(f"    first {status} reason: {reason}")
        nb = summary["no_basket"]
        print(
            f"  NO Basket Snapshots:     evaluated {nb['snapshots']}; refused: overlap "
            f"{nb['refused']['overlap']}, not mutually exclusive {nb['refused']['not_mutually_exclusive']}"
        )
        multipliers = ", ".join(f"{m:g}" for m in summary["fee_multipliers_used"]) or "n/a"
        print(f"  Fee Multiplier(s) Used:  {multipliers}")
        if summary["fee_notes"]:
            print(f"  Fee Assumptions:         {'; '.join(summary['fee_notes'])}")
        if summary["expiry_notes"]:
            print(f"  Expiry Assumptions:      {'; '.join(summary['expiry_notes'])}")
        print(
            f"  Leg Fill Probability (assumed): {params['leg_fill_probability'] * 100:.2f}% per leg "
            f"(latency {params['latency_ms']:g} ms, half-life {params['half_life_ms']:g} ms)"
        )
        cap = "none" if params["capital_cap"] is None else f"${params['capital_cap']:,.2f}"
        print(
            f"  Other Assumptions:       queue haircut {params['queue_haircut']:g}, leg correlation {rho:g}, "
            f"unwind slippage ${params['unwind_slippage']:.2f}, session capital {cap}"
        )
        opp, eps = summary["opportunity_snapshots"], summary["opportunity_episodes"]
        print(
            f"  Opportunity Snapshots:   {summary['snapshots_with_opportunity']} "
            f"(YES {opp['yes']}, NO {opp['no']}; full displayed book, ignoring used depth and cap)"
        )
        print(f"  Opportunity Episodes:    YES {eps['yes']}, NO {eps['no']}")
        print(f"  Trades Planned:          {summary['total_trades_executed']}"
              + (f" ({summary['negative_ev_trades']} with negative expected P&L, flagged)"
                 if summary["negative_ev_trades"] else ""))
        print(f"  Capital Locked:          ${summary['total_capital_deployed']:,.2f} (full planned cost, whether or not legs fill)")
        by_set = summary["by_set"]
        for name, title in (("yes_verified", "YES verified:"), ("yes_assumed", "YES assumed: "), ("no", "NO basket:   ")):
            t = by_set[name]
            print(
                f"  {title} {t['trades']} trades, ${t['capital_deployed']:,.2f} locked, planned profit (all legs fill) "
                f"{_money(t['planned_profit']).strip()}, expected P&L {_money(t['expected_pnl']).strip()} (rho {rho:g})"
            )
            if name == "yes_assumed":
                for label in summary["assumptions"]:
                    print(f"    ({label}; not risk-free)")
            if name == "no" and (t["trades"] or nb["snapshots"]):
                print(f"    ({NO_BASKET_LABEL})")
        print("  Best Top-of-Book Edge (per $1 set, after unrounded fees):")
        for name, title in (("yes_verified", "YES verified:"), ("yes_assumed", "YES assumed: "), ("no", "NO basket:   ")):
            e = summary["top_of_book_edges"][name]
            if e["best"] is None:
                print(f"    {title} n/a (no snapshot qualified)")
            else:
                print(
                    f"    {title} {'+' if e['best'] >= 0 else '-'}${abs(e['best']):.4f} at {e['best_iso_time']}; "
                    f"positive in {e['positive_snapshots']} of {e['snapshots_with_edge']} snapshots"
                )
        print(
            f"  Session Return:          planned {summary['planned_session_return'] * 100:.2f}% (all legs fill), "
            f"expected {summary['expected_session_return'] * 100:.2f}% (rho {rho:g}); not annualised"
        )
        print("  Session Leg Risk (trades independent; percentiles simulated, fixed seed):")
        print(f"    {'rho':>4} | {'Planned':>9} | {'Expected':>9} | {'P(loss)':>7} | {'5th pct':>9} | {'Median':>9} | {'95th pct':>9} | {'Worst':>9}")
        for r, sd in summary["session_leg_risk"].items():
            print(
                f"    {r:>4g} | {_money(sd['planned_profit'])} | {_money(sd['expected_pnl'])} | {sd['p_loss']:>7.3f} | "
                f"{_money(sd['p5'])} | {_money(sd['p50'])} | {_money(sd['p95'])} | {_money(sd['worst_case'])}"
            )
        worst_zero = sum(t.worst_case_unsold_zero for t in self.trade_log)
        print(f"    Worst case if unsold, marked contracts end up worth 0: {_money(worst_zero).strip()}")
        print("-" * 76)

        if self.trade_log:
            print(f"  Trades (planned = all legs fill; expected and risk at rho {rho:g}):")
            print(
                f"  {'Timestamp':<19} | {'Locked':>8} | {'Planned':>8} | {'Plan Ret':>8} | {'Expected':>8} | {'P(loss)':>7} | "
                f"{'Worst':>8} | {'If unsold=0':>11} | {'Break-even p':>12} | Basket"
            )
            print("  " + "-" * 127)
            for t in self.trade_log[:10]:
                be = "none" if t.break_even_p is None else f"{t.break_even_p:.3f}"
                flag = "  NEGATIVE EXPECTED P&L" if t.negative_ev else ""
                print(
                    f"  {t.iso_time:<19} | ${t.capital_deployed:>7.2f} | {_money(t.planned_profit, 8)} | "
                    f"{t.planned_return * 100:>7.2f}% | {_money(t.expected_pnl, 8)} | {t.p_loss:>7.3f} | {_money(t.worst_case, 8)} | "
                    f"{_money(t.worst_case_unsold_zero, 11)} | {be:>12} | "
                    + ("NO" if t.basket == NO_BASKET else f"YES {t.coverage_status}")
                    + flag
                )
            if len(self.trade_log) > 10:
                print(f"  ... [{len(self.trade_log) - 10} additional trades logged]")
            print("  'Plan Ret' = planned profit / locked capital, all legs fill, not annualised.")
            print("  'Worst' marks unsold contracts at best bid - slippage; 'If unsold=0' values them at 0.")
        else:
            print("  No executed trades during this session.")
        print("=" * 76 + "\n")


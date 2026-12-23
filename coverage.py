"""
coverage.py: Decides whether an event's markets provably cover every possible result.

Kalshi's mutually_exclusive flag means AT MOST one market resolves YES. It does not
mean that one always does: a "Who will be the next Pope?" event with 7 candidate
markets is mutually exclusive but not exhaustive. Buying one YES in every market is
a risk-free arbitrage only when the markets are also exhaustive, so the YES basket is
only evaluated when coverage is "verified".

Statuses
--------
verified    mutually_exclusive is true, and either
              (a) numeric strikes tile the whole line on the series' known step, or
              (b) the event is in data/coverage_allowlist.json with exactly the same
                  set of market tickers.
gap         numeric strikes on a known step leave some values uncovered.
overlap     numeric strikes on a known step cover some value twice.
unverified  anything else: mutually_exclusive false or missing, unknown step,
            non-numeric strike types (custom, functional, structured, missing),
            strikes off the step grid, or an allowlist entry whose markets differ.

Strike semantics (all bounds inclusive, on a grid of `step`):
    less              (-inf, cap - step]
    less_or_equal     (-inf, cap]
    between           [floor, cap]
    greater           [floor + step, +inf)
    greater_or_equal  [floor, +inf)
"""
import json
import os
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, Iterable, List, Optional, Tuple

VERIFIED = "verified"
GAP = "gap"
OVERLAP = "overlap"
UNVERIFIED = "unverified"
STATUSES = (VERIFIED, GAP, OVERLAP, UNVERIFIED)

NUMERIC_STRIKE_TYPES = frozenset({"less", "less_or_equal", "between", "greater", "greater_or_equal"})

# Settlement step per series. Never inferred from the strikes: a series missing here is
# unverified. Each entry must be confirmed from the series' contract rules.
STRIKE_STEPS: Dict[str, Decimal] = {
    # $INX contract terms (assets.kalshi.com/contract_terms/INX.pdf): <value> levels lie
    # "at consecutive increments of 0.0001", and "between" is inclusive of both values.
    # Confirmed against a live event, KXINX-26DEC23H1600 (checked 2026-12-23): its
    # market rules read "between 6975-6999.9999", "6,974.9999 or below" (less, cap 6975)
    # and "7,675 or above" (greater, floor 7674.9999), i.e. brackets that meet on 0.0001.
    "KXINX": Decimal("0.0001"),
    # KXHIGHNY is deliberately absent: its GLOBALTEMPERATURE rules say resolution "is
    # based on the full precision reported by the Source Agency" and that units "may be
    # defined or rounded to one decimal place"; they do not confirm whole degrees.
}

DEFAULT_ALLOWLIST_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "coverage_allowlist.json")


@dataclass(frozen=True)
class Coverage:
    status: str
    reason: str

    @property
    def verified(self) -> bool:
        return self.status == VERIFIED


def strike_step_for_series(series_ticker: Optional[str]) -> Optional[Decimal]:
    """The known settlement step for a series, or None if unknown."""
    if not series_ticker:
        return None
    return STRIKE_STEPS.get(series_ticker)


def _dec(value: Any) -> Optional[Decimal]:
    """Converts a JSON number (or numeric string) to Decimal via its shortest repr."""
    if value is None or isinstance(value, bool):
        return None
    try:
        d = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    return d if d.is_finite() else None


# ------------------------------------------------------------------------------
# Allowlist
# ------------------------------------------------------------------------------
def load_allowlist(path: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """
    Loads data/coverage_allowlist.json: {"entries": [{"event_ticker", "market_tickers",
    "reason", "rules_url"}, ...]}. Returns {event_ticker: entry}. A missing file is an
    empty allowlist; a malformed entry raises ValueError.
    """
    path = path or DEFAULT_ALLOWLIST_PATH
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    entries = data.get("entries", []) if isinstance(data, dict) else None
    if not isinstance(entries, list):
        raise ValueError(f"{path}: expected an object with an 'entries' list")
    allowlist: Dict[str, Dict[str, Any]] = {}
    for i, entry in enumerate(entries):
        missing = [k for k in ("event_ticker", "market_tickers", "reason", "rules_url") if not entry.get(k)]
        if missing:
            raise ValueError(f"{path}: entry {i} is missing {', '.join(missing)}")
        if not isinstance(entry["market_tickers"], list):
            raise ValueError(f"{path}: entry {i} market_tickers must be a list")
        allowlist[entry["event_ticker"]] = entry
    return allowlist


# ------------------------------------------------------------------------------
# Coverage check
# ------------------------------------------------------------------------------
def _interval(market: Dict[str, Any], step: Decimal) -> Tuple[Optional[Tuple], Optional[str]]:
    """Returns ((lo, hi, ticker), None) with None for an open end, or (None, reason)."""
    ticker = market.get("ticker") or "?"
    strike_type = market.get("strike_type")
    floor = _dec(market.get("floor_strike"))
    cap = _dec(market.get("cap_strike"))

    needs_floor = strike_type in ("between", "greater", "greater_or_equal")
    needs_cap = strike_type in ("between", "less", "less_or_equal")
    if needs_floor and floor is None:
        return None, f"{ticker}: {strike_type} market has no numeric floor_strike"
    if needs_cap and cap is None:
        return None, f"{ticker}: {strike_type} market has no numeric cap_strike"
    for name, value in (("floor_strike", floor if needs_floor else None), ("cap_strike", cap if needs_cap else None)):
        if value is not None and value % step != 0:
            return None, f"{ticker}: {name} {value} is not on the {step} step grid"

    if strike_type == "less":
        return (None, cap - step, ticker), None
    if strike_type == "less_or_equal":
        return (None, cap, ticker), None
    if strike_type == "between":
        if floor > cap:
            return None, f"{ticker}: between market has floor {floor} above cap {cap}"
        return (floor, cap, ticker), None
    if strike_type == "greater":
        return (floor + step, None, ticker), None
    return (floor, None, ticker), None  # greater_or_equal


def check_coverage(
    event_ticker: Optional[str],
    mutually_exclusive: Any,
    markets: Iterable[Dict[str, Any]],
    strike_step: Any = None,
    allowlist: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Coverage:
    """
    Decides whether the markets of one event provably cover every result.

    markets: dicts with ticker, strike_type, floor_strike and cap_strike.
    strike_step: the series' settlement step (Decimal, number or numeric string); None if
    unknown. allowlist: from load_allowlist() (None means empty).
    """
    markets = list(markets)
    if mutually_exclusive is not True:
        state = "missing" if mutually_exclusive is None else f"{mutually_exclusive!r}, not true"
        return Coverage(UNVERIFIED, f"mutually_exclusive is {state}")
    if not markets:
        return Coverage(UNVERIFIED, "event has no markets")

    entry = (allowlist or {}).get(event_ticker or "")
    if entry is not None:
        listed = set(entry["market_tickers"])
        actual = {m.get("ticker") for m in markets}
        if listed == actual:
            return Coverage(VERIFIED, f"allowlisted: {entry['reason']} ({entry['rules_url']})")
        extra, missing = sorted(actual - listed, key=str), sorted(listed - actual, key=str)
        return Coverage(
            UNVERIFIED,
            f"allowlist entry's markets differ from the event's (not listed: {extra or 'none'}; "
            f"listed but absent: {missing or 'none'})",
        )

    non_numeric = [m for m in markets if m.get("strike_type") not in NUMERIC_STRIKE_TYPES]
    if non_numeric:
        kinds = sorted({str(m.get("strike_type")) for m in non_numeric})
        return Coverage(
            UNVERIFIED,
            f"{len(non_numeric)} of {len(markets)} markets have non-numeric strike type(s) {', '.join(kinds)} "
            "and the event is not allowlisted",
        )

    step = _dec(strike_step)
    if step is None or step <= 0:
        return Coverage(UNVERIFIED, "unknown strike step for this series (not in the step table)")

    intervals: List[Tuple] = []
    for m in markets:
        interval, problem = _interval(m, step)
        if problem:
            return Coverage(UNVERIFIED, problem)
        intervals.append(interval)

    open_low = [iv for iv in intervals if iv[0] is None]
    open_high = [iv for iv in intervals if iv[1] is None]
    if not open_low:
        lowest = min(intervals, key=lambda iv: iv[0])
        return Coverage(GAP, f"no market covers values below {lowest[0]} ({lowest[2]} is the lowest)")
    if len(open_low) > 1:
        return Coverage(OVERLAP, f"{len(open_low)} markets are open below: {', '.join(iv[2] for iv in open_low)}")
    if not open_high:
        highest = max(intervals, key=lambda iv: iv[1])
        return Coverage(GAP, f"no market covers values above {highest[1]} ({highest[2]} is the highest)")
    if len(open_high) > 1:
        return Coverage(OVERLAP, f"{len(open_high)} markets are open above: {', '.join(iv[2] for iv in open_high)}")

    ordered = sorted(intervals, key=lambda iv: (iv[0] is not None, iv[0] if iv[0] is not None else 0))
    for prev, nxt in zip(ordered, ordered[1:]):
        if prev[1] is None:
            return Coverage(OVERLAP, f"{prev[2]} is open above but {nxt[2]} starts at {nxt[0]}")
        expected = prev[1] + step
        if nxt[0] > expected:
            return Coverage(GAP, f"values {expected} to {nxt[0] - step} are not covered (between {prev[2]} and {nxt[2]})")
        if nxt[0] < expected:
            return Coverage(OVERLAP, f"{nxt[2]} starts at {nxt[0]}, overlapping {prev[2]} which ends at {prev[1]}")

    return Coverage(VERIFIED, f"{len(intervals)} brackets tile the whole line on step {step}")

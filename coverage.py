"""
coverage.py: Decides whether an event's markets provably cover every possible result.

Kalshi's mutually_exclusive flag means AT MOST one market resolves YES. It does not
mean that one always does: a "Who will be the next Pope?" event with 7 candidate
markets is mutually exclusive but not exhaustive. Buying one YES in every market pays
$1 per set only when the markets are also exhaustive, so the YES basket is only
evaluated when coverage is "verified" (or "assumed", labelled CONDITIONAL). Even then
it is not risk-free: legs may not all fill (legrisk.py), and exceptional settlement
can break the payout.

Statuses
--------
verified    mutually_exclusive is true, and either
              (a) numeric strikes tile the whole line on the series' step, and that
                  step's basis is "rules" (stated in the contract rules), or
              (b) the event is in data/coverage_allowlist.json with exactly the same
                  set of market tickers.
assumed     as (a), but the step's basis is "history": the rules don't state it, and
            it was inferred from past settlements. Evidence, not a rule, so any
            result is conditional on the step holding.
gap         numeric strikes on a known step leave some values uncovered.
overlap     numeric strikes on a known step cover some value twice.
unverified  anything else: mutually_exclusive false or missing, unknown step,
            unknown step basis, non-numeric strike types (custom, functional,
            structured, missing), strikes off the step grid, or an allowlist entry
            whose markets differ.

Step basis: "rules" (the contract rules state it), "history" (inferred from past
settlements), or unknown (None, or a series not in the step table: unverified).
Even verified coverage excludes exceptional settlement (e.g. no source data, where
the rules let Kalshi settle every market at a last fair price), so a basket is not
guaranteed to pay exactly $1 in every case.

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
ASSUMED = "assumed"
GAP = "gap"
OVERLAP = "overlap"
UNVERIFIED = "unverified"
STATUSES = (VERIFIED, ASSUMED, GAP, OVERLAP, UNVERIFIED)
SOLVABLE_STATUSES = (VERIFIED, ASSUMED)

BASIS_RULES = "rules"
BASIS_HISTORY = "history"
STEP_BASES = (BASIS_RULES, BASIS_HISTORY)

NUMERIC_STRIKE_TYPES = frozenset({"less", "less_or_equal", "between", "greater", "greater_or_equal"})

@dataclass(frozen=True)
class StepEntry:
    step: Decimal
    basis: str              # "rules" or "history"
    assumption: str = ""    # for basis "history": what is assumed, for labels


# Settlement step per series. Never inferred from the strikes: a series missing here is
# unverified. basis "rules" entries are confirmed from the series' contract rules;
# basis "history" entries only from past settlements, and give status "assumed".
STRIKE_STEPS: Dict[str, StepEntry] = {
    # $INX contract terms (assets.kalshi.com/contract_terms/INX.pdf): <value> levels lie
    # "at consecutive increments of 0.0001", and "between" is inclusive of both values.
    # Confirmed against a live event, KXINX-26DEC23H1600 (checked 2026-12-23): its
    # market rules read "between 6975-6999.9999", "6,974.9999 or below" (less, cap 6975)
    # and "7,675 or above" (greater, floor 7674.9999), i.e. brackets that meet on 0.0001.
    "KXINX": StepEntry(Decimal("0.0001"), BASIS_RULES),
    # KXHIGHNY: basis history, NOT rules. Its GLOBALTEMPERATURE rules say resolution "is
    # based on the full precision reported by the Source Agency" and that units "may be
    # defined or rounded to one decimal place"; they do not state whole degrees.
    # Evidence: all 130 settled KXHIGHNY events dated 2026-08-14 to 2026-12-21 (every
    # day, none missing), each settled on The Weather Company (event settlement_sources
    # and every market's rules), had a whole-number expiration_value (41 to 86), exactly
    # one market resolved YES, and 6 brackets tiling on step 1. No exceptions. Checked
    # 2026-12-22 via the public API (/events?series_ticker=KXHIGHNY&status=settled, plus
    # /historical/markets for the 70 events settled before its 2026-11-02 cutoff).
    "KXHIGHNY": StepEntry(Decimal("1"), BASIS_HISTORY, "whole-degree settlement"),
}

DEFAULT_ALLOWLIST_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "coverage_allowlist.json")


@dataclass(frozen=True)
class Coverage:
    status: str
    reason: str

    assumption: str = ""

    @property
    def verified(self) -> bool:
        return self.status == VERIFIED

    @property
    def assumed(self) -> bool:
        return self.status == ASSUMED

    @property
    def solvable(self) -> bool:
        """True for verified and assumed: the brackets tile the whole line."""
        return self.status in SOLVABLE_STATUSES

    @property
    def conditional_label(self) -> str:
        """The label any assumed result must carry."""
        return f"CONDITIONAL: {self.assumption or 'strike step'} assumed from history"


def step_entry_for_series(series_ticker: Optional[str]) -> Optional[StepEntry]:
    """The step-table entry for a series, or None if unknown."""
    if not series_ticker:
        return None
    return STRIKE_STEPS.get(series_ticker)


def strike_step_for_series(series_ticker: Optional[str]) -> Optional[Decimal]:
    """The known settlement step for a series, or None if unknown."""
    entry = step_entry_for_series(series_ticker)
    return entry.step if entry else None


def strike_step_basis_for_series(series_ticker: Optional[str]) -> Optional[str]:
    """The basis ("rules" or "history") of a series' step, or None if unknown."""
    entry = step_entry_for_series(series_ticker)
    return entry.basis if entry else None


def resolve_snapshot_step(snapshot: Dict[str, Any]) -> Tuple[Any, Optional[str], str]:
    """
    The (step, basis, assumption) to check a saved snapshot with:
      - no saved strike_step: the step table's step and basis for its series_ticker;
      - a saved step and strike_step_basis: both as saved;
      - a saved step with no basis: the table's basis if the table's step for the
        series equals the saved step, otherwise basis None (unverified).
    """
    entry = step_entry_for_series(snapshot.get("series_ticker"))
    step = snapshot.get("strike_step")
    if step is None:
        if entry is None:
            return None, None, ""
        return entry.step, entry.basis, entry.assumption
    basis = snapshot.get("strike_step_basis")
    if basis is None and entry is not None and _dec(step) == entry.step:
        basis = entry.basis
    assumption = entry.assumption if entry is not None and _dec(step) == entry.step else ""
    return step, basis, assumption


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
    step_basis: Optional[str] = None,
    assumption: str = "",
) -> Coverage:
    """
    Decides whether the markets of one event provably cover every result.

    markets: dicts with ticker, strike_type, floor_strike and cap_strike.
    strike_step: the series' settlement step (Decimal, number or numeric string); None if
    unknown. step_basis: "rules" (tiling gives verified) or "history" (tiling gives
    assumed); anything else is unverified. assumption: what a history basis assumes,
    for labels. allowlist: from load_allowlist() (None means empty).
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
    if step_basis not in STEP_BASES:
        return Coverage(UNVERIFIED, f"strike step {step} has no known basis (got {step_basis!r})")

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

    if step_basis == BASIS_HISTORY:
        return Coverage(
            ASSUMED,
            f"{len(intervals)} brackets tile the whole line on step {step}, "
            "but the step's basis is history, not the rules",
            assumption or "strike step",
        )
    return Coverage(VERIFIED, f"{len(intervals)} brackets tile the whole line on step {step} (basis: rules)")

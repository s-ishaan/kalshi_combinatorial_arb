"""
fees.py: Kalshi's price-dependent taker fee, order-level rounding, and fee-setting resolution.

Sources
-------
* Formula: Kalshi fee schedule (effective July 7, 2026), General Trading Fees:
      fee = round up(M * 0.07 * C * P * (1 - P))
  where C is the number of contracts, P the contract price in dollars and M the
  series (or event-override) fee multiplier. The PDF
  (https://kalshi.com/docs/kalshi-fee-schedule.pdf) was read through a fetch tool,
  not directly in this session; automated requests to it were blocked.
* Rounding: https://docs.kalshi.com/getting_started/fee_rounding
  Trade fees are six-decimal dollar amounts, rounded up to $0.000001 per fill. Balances
  are aligned to a balance precision ($0.0001 for direct members, $0.01 for non-direct
  members) after every fill; the rounding overpayment is accumulated per order and
  rebated, so an order's total converges to what a single equivalent fill would cost.

P is the canonical YES price. P * (1 - P) is symmetric, so a NO fill at 1 - P pays the
same fee as a YES fill at P.
"""
from datetime import datetime, timezone
from decimal import Decimal, ROUND_CEILING
from typing import Any, Dict, Iterable, List, Optional, Tuple

TAKER_FEE_COEFFICIENT = 0.07
FEE_PRECISION = 0.000001          # trade fees are six-decimal dollar amounts
DEFAULT_BALANCE_PRECISION = 0.01  # non-direct members; direct members use 0.0001

# We only take liquidity, so every quadratic variant charges us the taker formula.
SUPPORTED_FEE_TYPES = frozenset({
    "quadratic",
    "quadratic_with_maker_fees",
    "quadratic_with_combo_maker_fees",
})
DEFAULT_FEE_TYPE = "quadratic"
DEFAULT_FEE_MULTIPLIER = 1.0


class UnsupportedFeeTypeError(ValueError):
    """Raised when asked to price a fee type this engine cannot model (e.g. 'flat')."""


def taker_fee_per_contract(price: float, fee_multiplier: float = DEFAULT_FEE_MULTIPLIER) -> float:
    """
    Unrounded taker fee for one contract: M * 0.07 * P * (1 - P).

    P is the canonical YES price; the fee for a NO fill at 1 - P is identical.
    """
    if not (0.0 <= price <= 1.0):
        raise ValueError(f"price must be in [0, 1], got {price}")
    if fee_multiplier < 0:
        raise ValueError(f"fee_multiplier cannot be negative, got {fee_multiplier}")
    return fee_multiplier * TAKER_FEE_COEFFICIENT * price * (1.0 - price)


def ceil_to(amount: float, step: float) -> float:
    """
    Rounds amount UP to a multiple of step, guarding against float error.

    The amount is first rounded to 10 decimal places (far below the $0.000001 fee
    granularity), so float noise such as 1.7500000000000002 does not round 1.75 up
    to the next step. Decimal arithmetic then does an exact ceiling.
    """
    if step <= 0:
        raise ValueError(f"step must be positive, got {step}")
    cleaned = Decimal(repr(round(amount, 10)))
    quantum = Decimal(repr(step))
    steps = (cleaned / quantum).to_integral_value(rounding=ROUND_CEILING)
    return float(steps * quantum)


def fill_fee(contracts: float, price: float, fee_multiplier: float = DEFAULT_FEE_MULTIPLIER) -> float:
    """Fee for one fill: M * 0.07 * C * P * (1 - P), rounded up to $0.000001."""
    return ceil_to(contracts * taker_fee_per_contract(price, fee_multiplier), FEE_PRECISION)


def order_outlay(
    fills: Iterable[Tuple[float, float]],
    fee_multiplier: float = DEFAULT_FEE_MULTIPLIER,
    balance_precision: float = DEFAULT_BALANCE_PRECISION,
) -> Tuple[float, float]:
    """
    Total cash out for one order made of fills [(contracts, price), ...].

        fill fee     = M * 0.07 * C * P * (1 - P), rounded up to $0.000001
        order outlay = sum(C * P + fill fee), rounded UP to balance_precision

    This approximates Kalshi's per-fill balance rounding with per-order rebates: the
    rounding overpayment is rebated within the order, so the order costs its exact
    total rounded up once. Returns (outlay, total fill fees).
    """
    gross = 0.0
    fees = 0.0
    for contracts, price in fills:
        if contracts <= 0:
            continue
        f = fill_fee(contracts, price, fee_multiplier)
        gross += contracts * price + f
        fees += f
    if gross == 0.0:
        return 0.0, 0.0
    return ceil_to(gross, balance_precision), fees


# ------------------------------------------------------------------------------
# Fee type / multiplier resolution
# ------------------------------------------------------------------------------
def is_supported_fee_type(fee_type: Optional[str]) -> bool:
    """None counts as supported: a missing fee type is assumed quadratic."""
    return fee_type is None or fee_type in SUPPORTED_FEE_TYPES


def effective_fee_settings(
    fee_type: Optional[str], fee_multiplier: Optional[float]
) -> Tuple[str, float, List[str]]:
    """
    Fills in defaults for missing values. Returns (fee_type, fee_multiplier, notes),
    where notes lists the assumptions made, e.g. "fee multiplier: assumed 1.0".
    Does not validate the type; call is_supported_fee_type first.
    """
    notes: List[str] = []
    if fee_multiplier is None:
        fee_multiplier = DEFAULT_FEE_MULTIPLIER
        notes.append("fee multiplier: assumed 1.0")
    if fee_type is None:
        fee_type = DEFAULT_FEE_TYPE
        notes.append("fee type: assumed quadratic")
    return fee_type, float(fee_multiplier), notes


def _parse_ts(value: Any) -> Optional[float]:
    """Parses an ISO 8601 date-time (or epoch number) to epoch seconds; None if unparseable."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        text = str(value).replace("Z", "+00:00")
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return None


def resolve_fee_settings(
    series: Optional[Dict[str, Any]],
    fee_changes: Optional[List[Dict[str, Any]]],
    now: float,
    series_error: Optional[str] = None,
    fee_changes_error: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Decides the fee type and multiplier actually in force for an event.

    - series: the /series/<ticker> object (None if the call failed).
    - fee_changes: event fee changes from /events/fee_changes (None if the call failed).
    - The latest change with scheduled_ts <= now applies. A null override field falls
      back to the series value for that field; if both are null the override is cleared
      and the series values apply.

    Returns {"fee_type", "fee_multiplier", "fee_source", "fee_error"} where fee_source is
    "event_override", "series" or "unavailable".
    """
    series_type = (series or {}).get("fee_type")
    series_mult = (series or {}).get("fee_multiplier")
    errors = [e for e in (series_error, fee_changes_error) if e]

    latest = None
    latest_ts = None
    for change in fee_changes or []:
        ts = _parse_ts(change.get("scheduled_ts"))
        if ts is None or ts > now:
            continue
        if latest_ts is None or ts > latest_ts:
            latest, latest_ts = change, ts

    type_override = (latest or {}).get("fee_type_override")
    mult_override = (latest or {}).get("fee_multiplier_override")

    if latest is not None and (type_override is not None or mult_override is not None):
        return {
            "fee_type": type_override if type_override is not None else series_type,
            "fee_multiplier": mult_override if mult_override is not None else series_mult,
            "fee_source": "event_override",
            "fee_error": "; ".join(errors) or None,
        }

    return {
        "fee_type": series_type,
        "fee_multiplier": series_mult,
        "fee_source": "series" if series is not None else "unavailable",
        "fee_error": "; ".join(errors) or None,
    }

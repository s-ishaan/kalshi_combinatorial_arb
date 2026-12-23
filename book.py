"""
book.py: Canonical Limit Order Book (L2) and synthetic contract mapping.
"""
from dataclasses import dataclass
from enum import Enum
from typing import List, Dict, Tuple


class Side(Enum):
    BID = "BID"
    ASK = "ASK"


class ContractType(Enum):
    YES = "YES"
    NO = "NO"


@dataclass
class OrderLevel:
    price: float      # in dollars, e.g., 0.35
    quantity: float   # available contracts


@dataclass
class BookLevel:
    outcome_idx: int  # outcome index 0, 1, ..., M-1
    price: float      # ask price in dollars (a YES ask, or a NO ask in get_no_asks())
    quantity: float   # available depth


class OrderBook:
    """
    Maintains raw L2 order book depth as two separate sets of ask liquidity.
    Canonical identity: 1 YES + 1 NO == $1.00

    YES asks (what a YES-basket buyer takes), from get_canonical_asks():
    - A direct YES Ask at p is a YES Ask at p.
    - A NO Bid at p is synthetically equivalent to a YES Ask at (1.0 - p).

    NO asks (what a NO-basket buyer takes), from get_no_asks():
    - A YES Bid at p with quantity q is synthetically a NO Ask at (1.0 - p), quantity q.
    - A direct NO Ask at p is a NO Ask at p.

    The two sets never mix: a resting YES bid adds no YES ask, and a NO bid no NO ask.
    """
    def __init__(self, num_outcomes: int):
        if num_outcomes <= 0:
            raise ValueError(f"num_outcomes must be positive, got {num_outcomes}")
        self.num_outcomes = num_outcomes
        # Internal aggregation mapping: (outcome_idx, price) -> cumulative_quantity
        self._canonical_asks: Dict[Tuple[int, float], float] = {}
        # NO ask liquidity, kept separately: (outcome_idx, no_price) -> cumulative_quantity
        self._no_asks: Dict[Tuple[int, float], float] = {}
        # Raw resting bids, kept for unwinding filled legs:
        # contract_type -> {(outcome_idx, bid_price): cumulative_quantity}
        self._bids: Dict[ContractType, Dict[Tuple[int, float], float]] = {
            ContractType.YES: {}, ContractType.NO: {},
        }

    def add_order(
        self,
        outcome_idx: int,
        contract_type: ContractType,
        side: Side,
        price: float,
        quantity: float,
    ) -> None:
        """
        Ingests a raw order, validates inputs, maps it to a YES ask (YES ASK, NO BID) or a
        NO ask (YES BID, NO ASK), and aggregates quantity at identical price levels.
        """
        if not (0 <= outcome_idx < self.num_outcomes):
            raise ValueError(
                f"outcome_idx {outcome_idx} out of valid range [0, {self.num_outcomes - 1}]"
            )
        if not (0.0 < price < 1.0):
            raise ValueError(f"Price {price} must be strictly between 0.0 and 1.0 dollars")
        if quantity <= 0:
            raise ValueError(f"Quantity {quantity} must be strictly positive")

        if contract_type == ContractType.YES and side == Side.ASK:
            target, ask_price = self._canonical_asks, round(price, 4)
        elif contract_type == ContractType.NO and side == Side.BID:
            target, ask_price = self._canonical_asks, round(1.0 - price, 4)
        elif contract_type == ContractType.YES and side == Side.BID:
            target, ask_price = self._no_asks, round(1.0 - price, 4)
        elif contract_type == ContractType.NO and side == Side.ASK:
            target, ask_price = self._no_asks, round(price, 4)
        else:
            raise ValueError(f"Unsupported contract side: {contract_type!r} {side!r}")

        key = (outcome_idx, ask_price)
        target[key] = target.get(key, 0.0) + quantity
        if side == Side.BID:
            bids = self._bids[contract_type]
            bid_key = (outcome_idx, round(price, 4))
            bids[bid_key] = bids.get(bid_key, 0.0) + quantity

    def add_direct_yes_ask(self, outcome_idx: int, price: float, quantity: float) -> None:
        """Convenience method for direct YES ask liquidity."""
        self.add_order(outcome_idx, ContractType.YES, Side.ASK, price, quantity)

    def add_synthetic_no_bid(self, outcome_idx: int, no_bid_price: float, quantity: float) -> None:
        """Convenience method for direct NO bid (synthetic YES ask) liquidity."""
        self.add_order(outcome_idx, ContractType.NO, Side.BID, no_bid_price, quantity)

    def add_yes_bid(self, outcome_idx: int, yes_bid_price: float, quantity: float) -> None:
        """Convenience method for resting YES bid (synthetic NO ask) liquidity."""
        self.add_order(outcome_idx, ContractType.YES, Side.BID, yes_bid_price, quantity)

    def get_no_asks(self) -> List[BookLevel]:
        """
        Returns all NO asks (price = NO price) sorted by (outcome_idx, price), aggregated
        per price level. Empty unless YES bids or direct NO asks were added.
        """
        return [
            BookLevel(outcome_idx=outcome_idx, price=price, quantity=round(qty, 6))
            for (outcome_idx, price), qty in sorted(self._no_asks.items())
        ]

    def get_bids(self, contract_type: ContractType) -> Dict[int, List[Tuple[float, float]]]:
        """
        Resting bids for YES or NO contracts, per outcome, best (highest) first:
        {outcome_idx: [(bid_price, quantity), ...]}. A filled YES leg is sold into the
        YES bids, a NO leg into the NO bids.
        """
        out: Dict[int, List[Tuple[float, float]]] = {}
        for (outcome_idx, price), qty in sorted(self._bids[contract_type].items(), key=lambda kv: (kv[0][0], -kv[0][1])):
            out.setdefault(outcome_idx, []).append((price, round(qty, 6)))
        return out

    def get_canonical_asks(self) -> List[BookLevel]:
        """
        Returns all canonical YES asks sorted deterministically by (outcome_idx, price).
        Liquidity at the same price level for the same outcome is aggregated.
        """
        return [
            BookLevel(outcome_idx=outcome_idx, price=price, quantity=round(qty, 6))
            for (outcome_idx, price), qty in sorted(self._canonical_asks.items())
        ]
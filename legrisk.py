"""
legrisk.py: Leg risk. A basket is planned as one order (leg) per outcome, all sent
together, but there is no guarantee every leg fills. This module turns a planned
basket into a P&L distribution instead of assuming every leg fills.

Model (all parameters are assumptions, not measurements):

Sizing
    The basket is solved on displayed depth * queue_haircut only. Latency no longer
    shrinks size; it sets the chance that a leg fills:
        p = 0.5 ** (latency_ms / half_life_ms)

Fills
    One leg = one order per outcome. Each leg fills completely or not at all (no partial
    fills, no chasing the price). With probability rho (leg_correlation, in [0, 1]) one
    draw decides all legs together; otherwise each leg draws independently. Either way
    each leg's own chance of filling is p.

P&L of a fill pattern
    every planned leg fills: the planned profit (payout - cost of the planned basket)
    no leg fills:            0
    otherwise:               the better of
        hold:   worst-case payout of the filled legs - their outlays
        unwind: sale value of all filled legs - their outlays

Unwind (sold into the same snapshot's bids: YES legs into YES bids, NO into NO bids)
    usable depth per bid level = displayed * queue_haircut, best bid first
    sale price = bid - unwind_slippage, floored at 0
    taker fee per level at the sale price, rounded up to $0.000001
    proceeds per leg rounded DOWN to $0.01
    contracts beyond that depth are "unsold, marked" at the best bid - slippage, less
    the fee, rounded down to $0.01 per leg (0 if the leg has no bid at all). The model
    also reports the worst loss if those unsold contracts end up worth 0.

Distribution
    Up to MAX_EXACT_LEGS legs, every fill pattern is enumerated exactly. Above that,
    Monte Carlo with a fixed seed. Results: expected P&L, chance of loss, chance all
    legs fill, 5th/50th/95th percentiles, worst case, and break-even p (the lowest p
    above which expected P&L at rho = 0 stays >= 0, or None).
"""
import itertools
import math
from dataclasses import dataclass
from decimal import Decimal, ROUND_FLOOR
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from book import BookLevel
from fees import DEFAULT_BALANCE_PRECISION, fill_fee
from solver import NO_BASKET, YES_BASKET, _payout, solve_basket

MAX_EXACT_LEGS = 12
DEFAULT_MC_PATHS = 10_000
DEFAULT_SEED = 20261223
DEFAULT_UNWIND_SLIPPAGE = 0.01
PERCENTILES = (0.05, 0.50, 0.95)
_EPS = 1e-9


def leg_fill_probability(latency_ms: float, half_life_ms: float) -> float:
    """p = 0.5 ** (latency_ms / half_life_ms): the chance one leg fills."""
    if half_life_ms <= 0:
        raise ValueError(f"half_life_ms must be positive, got {half_life_ms}")
    if latency_ms < 0:
        raise ValueError(f"latency_ms cannot be negative, got {latency_ms}")
    return 0.5 ** (latency_ms / half_life_ms)


def floor_to(amount: float, step: float = 0.01) -> float:
    """Rounds DOWN to a multiple of step, guarding against float error (2.0399999 -> 2.04)."""
    quantum = Decimal(repr(step))
    value = Decimal(repr(round(amount, 10)))
    return float((value / quantum).to_integral_value(rounding=ROUND_FLOOR) * quantum)


# ------------------------------------------------------------------------------
# Planning
# ------------------------------------------------------------------------------
@dataclass
class Leg:
    outcome_idx: int
    contracts: float
    outlay: float                          # the leg's order outlay (rounded, as solved)
    bids: List[Tuple[float, float]]        # displayed bids to unwind into, best first


def plan_basket(
    levels: List[BookLevel],
    num_outcomes: int,
    basket: str,
    queue_haircut: float,
    fee_multiplier: float = 1.0,
    days_to_expiry: float = 1.0,
    annual_hurdle_rate: float = 0.15,
    max_capital: Optional[float] = None,
    balance_precision: float = DEFAULT_BALANCE_PRECISION,
    fee_type: Optional[str] = "quadratic",
) -> Dict[str, Any]:
    """
    Solves the basket on displayed depth * queue_haircut (latency does not shrink size).
    Returns the solver result plus "sized_levels" (the haircut levels the allocations
    refer to) and "contracts_per_outcome".
    """
    sized = [
        BookLevel(outcome_idx=lvl.outcome_idx, price=lvl.price, quantity=round(lvl.quantity * queue_haircut, 6))
        for lvl in levels
    ]
    res = solve_basket(
        basket,
        num_outcomes=num_outcomes,
        levels=sized,
        fee_multiplier=fee_multiplier,
        days_to_expiry=days_to_expiry,
        annual_hurdle_rate=annual_hurdle_rate,
        max_capital=max_capital,
        balance_precision=balance_precision,
        fee_type=fee_type,
    )
    per_outcome = [0.0] * num_outcomes
    for lvl, q in zip(sized, res["allocations"]):
        if 0 <= lvl.outcome_idx < num_outcomes:
            per_outcome[lvl.outcome_idx] += q
    res["sized_levels"] = sized
    res["contracts_per_outcome"] = [round(c, 6) for c in per_outcome]
    return res


def legs_from_plan(plan: Dict[str, Any], bids_by_outcome: Dict[int, List[Tuple[float, float]]]) -> List[Leg]:
    """One leg per outcome with planned contracts."""
    legs = []
    for m, contracts in enumerate(plan["contracts_per_outcome"]):
        if contracts > _EPS:
            legs.append(Leg(m, contracts, plan["order_outlays"][m], list(bids_by_outcome.get(m, []))))
    return legs


# ------------------------------------------------------------------------------
# Unwinding
# ------------------------------------------------------------------------------
def unwind_leg(
    contracts: float,
    bids: Sequence[Tuple[float, float]],
    queue_haircut: float,
    unwind_slippage: float = DEFAULT_UNWIND_SLIPPAGE,
    fee_multiplier: float = 1.0,
) -> Dict[str, float]:
    """
    Sells `contracts` into `bids` (best first). Returns sold contracts and proceeds, and
    the unsold remainder with its marked value (best bid - slippage, less fee).
    """
    remaining = contracts
    gross = 0.0
    sold = 0.0
    for bid, qty in sorted(bids, key=lambda b: -b[0]):
        if remaining <= _EPS:
            break
        usable = qty * queue_haircut
        take = min(remaining, usable)
        if take <= _EPS:
            continue
        price = max(0.0, bid - unwind_slippage)
        gross += take * price - fill_fee(take, price, fee_multiplier)
        sold += take
        remaining -= take
    proceeds = floor_to(max(0.0, gross)) if sold > 0 else 0.0
    unsold = max(0.0, remaining) if remaining > _EPS else 0.0
    marked = 0.0
    if unsold > 0 and bids:
        best = max(0.0, max(b[0] for b in bids) - unwind_slippage)
        marked = floor_to(max(0.0, unsold * best - fill_fee(unsold, best, fee_multiplier)))
    return {"sold": round(sold, 6), "proceeds": proceeds, "unsold": round(unsold, 6), "marked": marked}


# ------------------------------------------------------------------------------
# Fill patterns
# ------------------------------------------------------------------------------
def _pattern_outcomes(
    legs: List[Leg],
    basket: str,
    num_outcomes: int,
    planned_profit: float,
    unwinds: List[Dict[str, float]],
    mask: Tuple[bool, ...],
) -> Dict[str, float]:
    """P&L of one fill pattern (mask[i] = leg i filled)."""
    if all(mask):
        return {"pnl": planned_profit, "pnl_unsold_zero": planned_profit, "unsold": 0.0, "choice": "all"}
    if not any(mask):
        return {"pnl": 0.0, "pnl_unsold_zero": 0.0, "unsold": 0.0, "choice": "none"}
    outlays = sum(leg.outlay for leg, f in zip(legs, mask) if f)
    contracts = [0.0] * num_outcomes
    for leg, f in zip(legs, mask):
        if f:
            contracts[leg.outcome_idx] += leg.contracts
    hold = _payout(basket, contracts) - outlays
    filled = [u for u, f in zip(unwinds, mask) if f]
    unwind = sum(u["proceeds"] + u["marked"] for u in filled) - outlays
    if hold >= unwind:
        return {"pnl": hold, "pnl_unsold_zero": hold, "unsold": 0.0, "choice": "hold"}
    return {
        "pnl": unwind,
        "pnl_unsold_zero": sum(u["proceeds"] for u in filled) - outlays,
        "unsold": sum(u["unsold"] for u in filled),
        "choice": "unwind",
    }


def _pattern_probability(mask: Tuple[bool, ...], p: float, rho: float) -> float:
    k = sum(mask)
    n = len(mask)
    independent = (p ** k) * ((1.0 - p) ** (n - k))
    together = p if k == n else (1.0 - p) if k == 0 else 0.0
    return (1.0 - rho) * independent + rho * together


def _percentile_discrete(values: np.ndarray, probs: np.ndarray, q: float) -> float:
    """Smallest value v with P(X <= v) >= q."""
    order = np.argsort(values, kind="stable")
    cdf = np.cumsum(probs[order])
    idx = int(np.searchsorted(cdf, q - 1e-12, side="left"))
    return float(values[order][min(idx, len(values) - 1)])


def _percentile_samples(samples: np.ndarray, q: float) -> float:
    s = np.sort(samples)
    idx = max(0, math.ceil(q * len(s)) - 1)
    return float(s[idx])


class LegRiskModel:
    """The fill patterns of one planned basket, and their P&L."""

    def __init__(
        self,
        legs: List[Leg],
        basket: str,
        num_outcomes: int,
        planned_profit: float,
        planned_cost: float,
        queue_haircut: float,
        unwind_slippage: float = DEFAULT_UNWIND_SLIPPAGE,
        fee_multiplier: float = 1.0,
        max_exact_legs: int = MAX_EXACT_LEGS,
        mc_paths: int = DEFAULT_MC_PATHS,
        seed: int = DEFAULT_SEED,
    ):
        if basket not in (YES_BASKET, NO_BASKET):
            raise ValueError(f"unknown basket {basket!r}")
        self.legs = legs
        self.basket = basket
        self.num_outcomes = num_outcomes
        self.planned_profit = planned_profit
        self.planned_cost = planned_cost
        self.max_exact_legs = max_exact_legs
        self.mc_paths = mc_paths
        self.seed = seed
        self.unwinds = [
            unwind_leg(leg.contracts, leg.bids, queue_haircut, unwind_slippage, fee_multiplier) for leg in legs
        ]
        self._cache: Dict[Tuple[bool, ...], Dict[str, float]] = {}

    @property
    def exact(self) -> bool:
        return len(self.legs) <= self.max_exact_legs

    def outcome(self, mask: Tuple[bool, ...]) -> Dict[str, float]:
        if mask not in self._cache:
            self._cache[mask] = _pattern_outcomes(
                self.legs, self.basket, self.num_outcomes, self.planned_profit, self.unwinds, mask
            )
        return self._cache[mask]

    # --- distributions -----------------------------------------------------------
    def _exact_distribution(self, p: float, rho: float) -> Tuple[np.ndarray, np.ndarray, List[Tuple[bool, ...]]]:
        masks = list(itertools.product((False, True), repeat=len(self.legs)))
        values = np.array([self.outcome(m)["pnl"] for m in masks])
        probs = np.array([_pattern_probability(m, p, rho) for m in masks])
        return values, probs, masks

    def _mc_masks(self, p: float, rho: float, paths: int, rng: np.random.Generator) -> np.ndarray:
        n = len(self.legs)
        together = rng.random(paths) < rho
        common = rng.random(paths)[:, None] < p
        independent = rng.random((paths, n)) < p
        return np.where(together[:, None], np.repeat(common, n, axis=1), independent)

    def _mc_values(self, masks: np.ndarray) -> np.ndarray:
        return np.array([self.outcome(tuple(bool(x) for x in row))["pnl"] for row in masks])

    def expected_pnl(self, p: float, rho: float = 0.0) -> float:
        if self.exact:
            values, probs, _ = self._exact_distribution(p, rho)
            return float(values @ probs)
        rng = np.random.default_rng(self.seed)
        return float(self._mc_values(self._mc_masks(p, rho, self.mc_paths, rng)).mean())

    def break_even_p(self, grid_step: Optional[float] = None) -> Optional[float]:
        """
        Lowest p above which expected P&L at rho = 0 stays >= 0; None if never.
        Scans a grid of p (0.0005 when exact, 0.01 under Monte Carlo, where each
        evaluation simulates every path), then bisects the last sign change.
        """
        if self.expected_pnl(1.0) < -_EPS:
            return None
        if grid_step is None:
            grid_step = 0.0005 if self.exact else 0.01
        grid = np.round(np.arange(0.0, 1.0 + grid_step / 2, grid_step), 10)
        evs = [self.expected_pnl(float(x)) for x in grid]
        negative = [i for i, ev in enumerate(evs) if ev < -_EPS]
        if not negative:
            return 0.0
        lo, hi = float(grid[negative[-1]]), float(grid[negative[-1] + 1])
        for _ in range(50):
            mid = (lo + hi) / 2
            if self.expected_pnl(mid) < -_EPS:
                lo = mid
            else:
                hi = mid
        return hi

    def distribution(self, p: float, rho: float = 0.0) -> Dict[str, Any]:
        """Summary statistics of the P&L at leg fill probability p and correlation rho."""
        if not (0.0 <= rho <= 1.0):
            raise ValueError(f"leg_correlation must be in [0, 1], got {rho}")
        if self.exact:
            values, probs, masks = self._exact_distribution(p, rho)
            ev = float(values @ probs)
            p_loss = float(probs[values < -_EPS].sum())
            p_all = float(sum(pr for m, pr in zip(masks, probs) if all(m)))
            pct = [_percentile_discrete(values, probs, q) for q in PERCENTILES]
            possible = [m for m, pr in zip(masks, probs) if pr > 0]
            worst = min(self.outcome(m)["pnl"] for m in possible)
            worst_zero = min(self.outcome(m)["pnl_unsold_zero"] for m in possible)
            unsold = max(self.outcome(m)["unsold"] for m in possible)
            method = "exact"
            support = (values, probs)
        else:
            rng = np.random.default_rng(self.seed)
            masks_arr = self._mc_masks(p, rho, self.mc_paths, rng)
            samples = self._mc_values(masks_arr)
            ev = float(samples.mean())
            p_loss = float((samples < -_EPS).mean())
            p_all = float(masks_arr.all(axis=1).mean())
            pct = [_percentile_samples(samples, q) for q in PERCENTILES]
            seen = {tuple(bool(x) for x in row) for row in masks_arr}
            worst = min(self.outcome(m)["pnl"] for m in seen)
            worst_zero = min(self.outcome(m)["pnl_unsold_zero"] for m in seen)
            unsold = max(self.outcome(m)["unsold"] for m in seen)
            method = f"monte_carlo ({self.mc_paths} paths, seed {self.seed})"
            support = (samples, np.full(len(samples), 1.0 / len(samples)))
        return {
            "method": method,
            "leg_fill_probability": p,
            "leg_correlation": rho,
            "legs": len(self.legs),
            "planned_profit": self.planned_profit,
            "planned_cost": self.planned_cost,
            "expected_pnl": ev,
            "p_loss": p_loss,
            "p_all_fill": p_all,
            "p5": pct[0],
            "p50": pct[1],
            "p95": pct[2],
            "worst_case": worst,
            "worst_case_unsold_zero": worst_zero,
            "max_unsold_contracts": unsold,
            "support": support,
        }


def summarize(dist: Dict[str, Any]) -> Dict[str, Any]:
    """A distribution without its raw support, rounded for reports."""
    out = {k: v for k, v in dist.items() if k != "support"}
    for k in ("expected_pnl", "p5", "p50", "p95", "worst_case", "worst_case_unsold_zero", "planned_profit", "planned_cost"):
        out[k] = round(out[k], 6)
    for k in ("p_loss", "p_all_fill"):
        out[k] = round(out[k], 6)
    return out


def session_distribution(
    trade_dists: List[Dict[str, Any]], paths: int = DEFAULT_MC_PATHS, seed: int = DEFAULT_SEED
) -> Dict[str, Any]:
    """
    Session P&L when trades are independent of each other: expected P&L is the exact sum;
    the chance of loss and percentiles come from a simulation with a fixed seed.
    """
    rng = np.random.default_rng(seed)
    total = np.zeros(paths)
    for d in trade_dists:
        values, probs = d["support"]
        probs = probs / probs.sum()
        total += rng.choice(values, size=paths, p=probs)
    return {
        "trades": len(trade_dists),
        "planned_profit": round(sum(d["planned_profit"] for d in trade_dists), 6),
        "planned_cost": round(sum(d["planned_cost"] for d in trade_dists), 6),
        "expected_pnl": round(sum(d["expected_pnl"] for d in trade_dists), 6),
        "p_loss": round(float((total < -_EPS).mean()), 6) if trade_dists else 0.0,
        "p5": round(_percentile_samples(total, 0.05), 6) if trade_dists else 0.0,
        "p50": round(_percentile_samples(total, 0.50), 6) if trade_dists else 0.0,
        "p95": round(_percentile_samples(total, 0.95), 6) if trade_dists else 0.0,
        "worst_case": round(sum(d["worst_case"] for d in trade_dists), 6),
        "worst_case_unsold_zero": round(sum(d["worst_case_unsold_zero"] for d in trade_dists), 6),
        "simulation": f"{paths} paths, seed {seed}",
    }

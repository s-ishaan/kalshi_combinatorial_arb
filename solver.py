"""
solver.py: Convex optimization (LP) engine using SciPy HiGHS.
Incorporates Kalshi's price-dependent taker fee (see fees.py), AROC hurdle
constraints and capital budget capping, and reports each outcome's marginal value.

Marginal values are the absolute duals of the payout-floor constraints: the LP's
marginal value of one more dollar of payout in each outcome (for the NO basket, each
"s resolves YES" case, then "none"). Stationarity on t gives
sum(marginal values) = 1 + (hurdle dual), so they sum to 1 by construction when the
hurdle isn't binding. They aren't unique at a degenerate solution, and they aren't
probabilities.

The LP is a convenient general form, not a necessity: either basket can also be
solved by taking the cheapest effective-price depth first.
"""
from typing import List, Dict, Any, Optional
import numpy as np
from scipy.optimize import linprog
from book import BookLevel
from fees import (
    DEFAULT_BALANCE_PRECISION,
    DEFAULT_FEE_TYPE,
    UnsupportedFeeTypeError,
    is_supported_fee_type,
    order_outlay,
    taker_fee_per_contract,
)

# LP allocations below this are numerical noise and treated as zero.
_ALLOCATION_EPS = 1e-9


YES_BASKET = "yes"
NO_BASKET = "no"
BASKETS = (YES_BASKET, NO_BASKET)


def _no_arbitrage(K: int, shadow_prices=None, marginal_values=None, basket: str = YES_BASKET) -> Dict[str, Any]:
    return {
        "basket": basket,
        "arbitrage_found": False,
        "net_profit": 0.0,
        "guaranteed_payout": 0.0,
        "total_cost": 0.0,
        "total_fees": 0.0,
        "order_outlays": [],
        "allocations": [0.0] * K,
        "shadow_prices": shadow_prices or [],
        "marginal_values": marginal_values or [],
    }


def solve_combinatorial_arbitrage(
    num_outcomes: int,
    levels: List[BookLevel],
    fee_multiplier: float = 1.0,
    days_to_expiry: float = 1.0,
    annual_hurdle_rate: float = 0.15,
    max_capital: Optional[float] = None,
    balance_precision: float = DEFAULT_BALANCE_PRECISION,
    fee_type: Optional[str] = DEFAULT_FEE_TYPE,
) -> Dict[str, Any]:
    """
    YES basket: finds the profit-maximizing allocation of YES contracts across book depth
    using an LP epigraph formulation. levels are YES asks (OrderBook.get_canonical_asks()).
    Pays only if the outcomes are collectively exhaustive (see coverage.py).

    Fees:
        Each level's effective price is P + fee(P), with the unrounded Kalshi taker fee
        fee(P) = fee_multiplier * 0.07 * P * (1 - P). It is used in the objective, the
        hurdle and the budget constraint.

        After solving, each outcome is treated as one order across its price levels:
            fill fee     = M * 0.07 * C * P * (1 - P), rounded up to $0.000001
            order outlay = sum(C * P + fill fee), rounded UP to balance_precision
        Total cost is the sum of order outlays. This approximates Kalshi's per-fill
        balance rounding with per-order rebates (see fees.py). Profit is recomputed and
        the hurdle rechecked; if profit <= 0 or the hurdle fails, no arbitrage is
        returned. Rounding means cost may exceed max_capital by at most one
        balance_precision per outcome.

        fee_type must be a quadratic variant (None is assumed quadratic); other types
        such as "flat" raise UnsupportedFeeTypeError.

    Formulation:
        Decision vector z = [x_0, x_1, ..., x_{K-1}, t]^T
        where:
            x_k = contract allocation for order book level k (0 <= x_k <= quantity_k)
            t   = guaranteed minimum payout across all M outcomes (t >= 0)

        Objective:
            min  sum_k (price_k + fee(price_k)) * x_k - t   (equivalently: max t - Cost)

        Subject to:
            1. Payout floor (M constraints, one per outcome m in 0..M-1):
               t <= sum_{k: outcome_k = m} x_k  ==>  t - sum_{k: outcome_k = m} x_k <= 0
            2. Hurdle rate constraint:
               (1 + r * tau) * Cost <= t         ==>  (1 + r * tau) * Cost - t <= 0
            3. Budget constraint (optional, when max_capital is specified):
               Cost <= max_capital               ==>  sum_k (price_k + fee(price_k)) * x_k <= max_capital

        After rounding, payout = min_m N_m (N_m = YES contracts bought on outcome m).
    """
    return _solve_basket(
        YES_BASKET, num_outcomes, levels, fee_multiplier, days_to_expiry,
        annual_hurdle_rate, max_capital, balance_precision, fee_type,
    )


def solve_no_basket(
    num_outcomes: int,
    levels: List[BookLevel],
    fee_multiplier: float = 1.0,
    days_to_expiry: float = 1.0,
    annual_hurdle_rate: float = 0.15,
    max_capital: Optional[float] = None,
    balance_precision: float = DEFAULT_BALANCE_PRECISION,
    fee_type: Optional[str] = DEFAULT_FEE_TYPE,
) -> Dict[str, Any]:
    """
    NO basket: buys NO contracts on two or more outcomes of a mutually exclusive event.
    levels are NO asks (OrderBook.get_no_asks(), i.e. 1 - resting YES bid).

    It relies only on AT MOST one outcome resolving YES (Kalshi's mutually_exclusive
    flag), not on the outcomes covering every result. With N_m = NO contracts on
    outcome m and T = sum_m N_m:
        if outcome s resolves YES, every NO except those on s pays:  T - N_s
        if no outcome resolves YES, every NO pays:                    T
    Outcomes with no NO asks simply have N_m = 0.

    Formulation (same fees, hurdle, budget and depth bounds as the YES basket):
        max  t - Cost
        s.t. t <= T - N_s   for every outcome s       (M constraints)
             t <= T                                   (none resolves YES)
             (1 + r * tau) * Cost <= t,  Cost <= max_capital,  0 <= x_k <= quantity_k

    After the same per-outcome order rounding, payout = T - max_m N_m (the none-YES
    case pays T, which is never less), and profit and the hurdle are rechecked.

    Marginal values: the first M + 1 duals, for "s resolves YES" (s = 0..M-1) and "none".
    """
    return _solve_basket(
        NO_BASKET, num_outcomes, levels, fee_multiplier, days_to_expiry,
        annual_hurdle_rate, max_capital, balance_precision, fee_type,
    )


def solve_basket(basket: str, *args, **kwargs) -> Dict[str, Any]:
    """Dispatches to the YES basket ("yes") or the NO basket ("no")."""
    if basket == YES_BASKET:
        return solve_combinatorial_arbitrage(*args, **kwargs)
    if basket == NO_BASKET:
        return solve_no_basket(*args, **kwargs)
    raise ValueError(f"unknown basket {basket!r}; expected one of {BASKETS}")


def _payout(basket: str, per_outcome_contracts: List[float]) -> float:
    """Guaranteed payout of a basket from its contracts per outcome."""
    if basket == YES_BASKET:
        return min(per_outcome_contracts)
    total = sum(per_outcome_contracts)
    # min over "s resolves YES" (T - N_s) and "none resolves YES" (T)
    return min(total - max(per_outcome_contracts), total)


def _solve_basket(
    basket: str,
    num_outcomes: int,
    levels: List[BookLevel],
    fee_multiplier: float,
    days_to_expiry: float,
    annual_hurdle_rate: float,
    max_capital: Optional[float],
    balance_precision: float,
    fee_type: Optional[str],
) -> Dict[str, Any]:
    """Shared LP, order rounding and post-rounding checks for both baskets."""
    if not is_supported_fee_type(fee_type):
        raise UnsupportedFeeTypeError(f"unsupported fee type: {fee_type!r}")

    K = len(levels)
    M = num_outcomes

    # Fast path: zero levels, zero outcomes, or non-positive budget
    if K == 0 or M == 0 or (max_capital is not None and max_capital <= 0):
        return _no_arbitrage(K, basket=basket)

    outcomes_present = {lvl.outcome_idx for lvl in levels if 0 <= lvl.outcome_idx < M}
    if basket == YES_BASKET:
        # A YES basket needs liquidity in all M outcomes, or the guaranteed payout is 0.
        if len(outcomes_present) < M:
            return _no_arbitrage(K, basket=basket)
        # One payout row per outcome m: the YES contracts on m.
        payout_rows = [[k for k, lvl in enumerate(levels) if lvl.outcome_idx == m] for m in range(M)]
    else:
        # A NO basket needs NO asks on at least two outcomes: NO on one outcome pays 0
        # when that outcome resolves YES.
        if len(outcomes_present) < 2:
            return _no_arbitrage(K, basket=basket)
        in_range = [k for k, lvl in enumerate(levels) if 0 <= lvl.outcome_idx < M]
        # One row per outcome s resolving YES (every NO not on s), then one for none.
        payout_rows = [[k for k in in_range if levels[k].outcome_idx != s] for s in range(M)]
        payout_rows.append(in_range)
    R = len(payout_rows)

    tau = max(days_to_expiry, 1e-4) / 365.0
    effective_prices = [lvl.price + taker_fee_per_contract(lvl.price, fee_multiplier) for lvl in levels]

    # Objective: Minimize cost - payout ==> Minimize sum(eff_p * x) - t
    f = effective_prices + [-1.0]

    # Constraints: R payout floors + 1 hurdle rate + (optional) 1 budget constraint
    num_constraints = R + 1 + (1 if max_capital is not None else 0)
    A_ub = np.zeros((num_constraints, K + 1))
    b_ub = np.zeros(num_constraints)

    # 1. Payout floors: t - sum_{k in row r} x_k <= 0
    for r, row in enumerate(payout_rows):
        for k in row:
            A_ub[r, k] = -1.0
    A_ub[:R, -1] = 1.0

    # 2. Hurdle rate constraint: (1 + r * tau) * sum(eff_p * x) - t <= 0
    hurdle_mult = 1.0 + (annual_hurdle_rate * tau)
    for k in range(K):
        A_ub[R, k] = hurdle_mult * effective_prices[k]
    A_ub[R, -1] = -1.0

    # 3. Capital budget constraint: sum(eff_p * x) <= max_capital
    if max_capital is not None:
        for k in range(K):
            A_ub[R + 1, k] = effective_prices[k]
        A_ub[R + 1, -1] = 0.0
        b_ub[R + 1] = float(max_capital)

    bounds = [(0.0, lvl.quantity) for lvl in levels] + [(0.0, None)]

    res = linprog(c=f, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")

    if not res.success:
        return _no_arbitrage(K, basket=basket)

    allocations = [
        round(float(q), 6) if float(q) > _ALLOCATION_EPS else 0.0 for q in res.x[:K]
    ]

    # Extract dual variables (marginals)
    shadow_prices = (
        res.ineqlin.marginals.tolist()
        if hasattr(res, "ineqlin") and res.ineqlin is not None
        else []
    )
    # Marginal values: the payout-floor duals, M for the YES basket and M + 1 (each
    # outcome resolving YES, then none) for the NO basket. Not probabilities (see top).
    marginal_values = [abs(float(p)) for p in shadow_prices[:R]] if shadow_prices else []

    # Guaranteed payout from the (rounded) allocations.
    per_outcome_contracts = [0.0] * M
    for lvl, q in zip(levels, allocations):
        if 0 <= lvl.outcome_idx < M:
            per_outcome_contracts[lvl.outcome_idx] += q
    guaranteed_payout = _payout(basket, per_outcome_contracts)

    # Order-level fee rounding: one order per outcome across its price levels.
    order_outlays: List[float] = []
    total_fees = 0.0
    for m in range(M):
        fills = [(q, lvl.price) for lvl, q in zip(levels, allocations) if lvl.outcome_idx == m and q > 0]
        outlay, fees = order_outlay(fills, fee_multiplier, balance_precision)
        order_outlays.append(outlay)
        total_fees += fees
    total_cost = sum(order_outlays)
    net_profit = guaranteed_payout - total_cost

    # Recheck after rounding: profit must be positive and the hurdle must still hold.
    hurdle_ok = hurdle_mult * total_cost <= guaranteed_payout + 1e-9
    if net_profit <= 1e-9 or guaranteed_payout <= 1e-9 or not hurdle_ok:
        return _no_arbitrage(K, shadow_prices, marginal_values, basket=basket)

    return {
        "basket": basket,
        "arbitrage_found": True,
        "net_profit": round(net_profit, 6),
        "guaranteed_payout": round(guaranteed_payout, 6),
        "total_cost": round(total_cost, 6),
        "total_fees": round(total_fees, 6),
        "order_outlays": [round(o, 6) for o in order_outlays],
        "allocations": allocations,
        "contracts_per_outcome": [round(c, 6) for c in per_outcome_contracts],
        "shadow_prices": shadow_prices,
        "marginal_values": marginal_values,
    }

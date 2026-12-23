"""
solver.py: Convex optimization (LP) engine using SciPy HiGHS.
Incorporates Kalshi's price-dependent taker fee (see fees.py), AROC hurdle
constraints, capital budget capping, and Arrow-Debreu state price extraction.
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


def _no_arbitrage(K: int, shadow_prices=None, state_prices=None) -> Dict[str, Any]:
    return {
        "arbitrage_found": False,
        "net_profit": 0.0,
        "guaranteed_payout": 0.0,
        "total_cost": 0.0,
        "total_fees": 0.0,
        "order_outlays": [],
        "allocations": [0.0] * K,
        "shadow_prices": shadow_prices or [],
        "state_prices": state_prices or [],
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
    Finds the profit-maximizing arbitrage allocation across book depth using an LP epigraph formulation.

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
    """
    if not is_supported_fee_type(fee_type):
        raise UnsupportedFeeTypeError(f"unsupported fee type: {fee_type!r}")

    K = len(levels)
    M = num_outcomes

    # Fast path: zero levels, zero outcomes, or non-positive budget
    if K == 0 or M == 0 or (max_capital is not None and max_capital <= 0):
        return _no_arbitrage(K)

    # An arbitrage across M mutually exclusive outcomes requires liquidity in all M outcomes.
    # If any outcome has 0 available orders, guaranteed payout t cannot exceed 0.
    outcomes_present = {lvl.outcome_idx for lvl in levels if 0 <= lvl.outcome_idx < M}
    if len(outcomes_present) < M:
        return _no_arbitrage(K)

    tau = max(days_to_expiry, 1e-4) / 365.0
    effective_prices = [lvl.price + taker_fee_per_contract(lvl.price, fee_multiplier) for lvl in levels]

    # Objective: Minimize cost - payout ==> Minimize sum(eff_p * x) - t
    f = effective_prices + [-1.0]

    # Constraints: M payout floors + 1 hurdle rate + (optional) 1 budget constraint
    num_constraints = M + 1 + (1 if max_capital is not None else 0)
    A_ub = np.zeros((num_constraints, K + 1))
    b_ub = np.zeros(num_constraints)

    # 1. Outcome payout constraints: t - sum_{k in outcome m} x_k <= 0
    for k, lvl in enumerate(levels):
        if 0 <= lvl.outcome_idx < M:
            A_ub[lvl.outcome_idx, k] = -1.0
    A_ub[:M, -1] = 1.0

    # 2. Hurdle rate constraint: (1 + r * tau) * sum(eff_p * x) - t <= 0
    hurdle_mult = 1.0 + (annual_hurdle_rate * tau)
    for k in range(K):
        A_ub[M, k] = hurdle_mult * effective_prices[k]
    A_ub[M, -1] = -1.0

    # 3. Capital budget constraint: sum(eff_p * x) <= max_capital
    if max_capital is not None:
        for k in range(K):
            A_ub[M + 1, k] = effective_prices[k]
        A_ub[M + 1, -1] = 0.0
        b_ub[M + 1] = float(max_capital)

    bounds = [(0.0, lvl.quantity) for lvl in levels] + [(0.0, None)]

    res = linprog(c=f, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")

    if not res.success:
        return _no_arbitrage(K)

    allocations = [
        round(float(q), 6) if float(q) > _ALLOCATION_EPS else 0.0 for q in res.x[:K]
    ]

    # Extract dual variables (marginals)
    shadow_prices = (
        res.ineqlin.marginals.tolist()
        if hasattr(res, "ineqlin") and res.ineqlin is not None
        else []
    )
    # The first M shadow prices correspond to Arrow-Debreu state prices
    state_prices = [abs(float(p)) for p in shadow_prices[:M]] if shadow_prices else []

    # Guaranteed payout from the (rounded) allocations: the worst-case outcome's contracts.
    per_outcome_contracts = [0.0] * M
    for lvl, q in zip(levels, allocations):
        if 0 <= lvl.outcome_idx < M:
            per_outcome_contracts[lvl.outcome_idx] += q
    guaranteed_payout = min(per_outcome_contracts)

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
        return _no_arbitrage(K, shadow_prices, state_prices)

    return {
        "arbitrage_found": True,
        "net_profit": round(net_profit, 6),
        "guaranteed_payout": round(guaranteed_payout, 6),
        "total_cost": round(total_cost, 6),
        "total_fees": round(total_fees, 6),
        "order_outlays": [round(o, 6) for o in order_outlays],
        "allocations": allocations,
        "shadow_prices": shadow_prices,
        "state_prices": state_prices,
    }
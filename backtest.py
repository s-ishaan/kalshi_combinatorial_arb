"""
backtest.py: Basket sizing on queue-haircut depth, and capacity curves.

Sizing uses displayed depth * queue_haircut only. Latency does not shrink size: it sets
the chance that each leg fills (see legrisk.py), and every figure here is the plan if
all legs fill. All parameters are assumptions, not measurements.
"""
from dataclasses import dataclass
from typing import List, Dict, Any, Optional
from book import BookLevel
from solver import NO_BASKET, YES_BASKET, solve_basket
from fees import DEFAULT_BALANCE_PRECISION, DEFAULT_FEE_TYPE, taker_fee_per_contract


@dataclass
class BacktestConfig:
    latency_ms: float = 30.0         # Assumed one-way wire + order processing delay
    half_life_ms: float = 45.0       # Assumed half-life of a displayed opportunity
    queue_haircut: float = 0.70      # Assumed share of displayed depth we can take (rest goes to competitors)
    fee_multiplier: float = 1.0      # Kalshi series/event fee multiplier M in M * 0.07 * P * (1 - P)
    days_to_expiry: float = 2.0      # Horizon to contract settlement
    annual_hurdle_rate: float = 0.15 # Minimum required annualized return (15%)
    balance_precision: float = DEFAULT_BALANCE_PRECISION  # $0.01 non-direct, $0.0001 direct members
    fee_type: Optional[str] = DEFAULT_FEE_TYPE            # quadratic variants only
    leg_correlation: float = 0.0     # Assumed rho: chance one draw decides every leg's fill
    unwind_slippage: float = 0.01    # Assumed $ below the bid when unwinding a filled leg

    def __post_init__(self):
        if self.latency_ms < 0:
            raise ValueError(f"latency_ms cannot be negative, got {self.latency_ms}")
        if self.half_life_ms <= 0:
            raise ValueError(f"half_life_ms must be strictly positive, got {self.half_life_ms}")
        if not (0.0 <= self.queue_haircut <= 1.0):
            raise ValueError(f"queue_haircut must be in [0.0, 1.0], got {self.queue_haircut}")
        if self.fee_multiplier < 0:
            raise ValueError(f"fee_multiplier cannot be negative, got {self.fee_multiplier}")
        if self.balance_precision <= 0:
            raise ValueError(f"balance_precision must be positive, got {self.balance_precision}")
        if self.days_to_expiry <= 0:
            raise ValueError(f"days_to_expiry must be positive, got {self.days_to_expiry}")
        if not (0.0 <= self.leg_correlation <= 1.0):
            raise ValueError(f"leg_correlation must be in [0.0, 1.0], got {self.leg_correlation}")
        if self.unwind_slippage < 0:
            raise ValueError(f"unwind_slippage cannot be negative, got {self.unwind_slippage}")

    @property
    def leg_fill_probability(self) -> float:
        """Assumed chance one leg fills: p = 0.5 ** (latency_ms / half_life_ms)."""
        return 0.5 ** (self.latency_ms / self.half_life_ms)


def sizing_factor(config: BacktestConfig) -> float:
    """Share of displayed depth a basket is sized on: queue_haircut (latency doesn't shrink size)."""
    return config.queue_haircut


def simulate_execution(
    levels: List[BookLevel],
    num_outcomes: int,
    config: BacktestConfig,
    capital_cap: Optional[float] = None,
    basket: str = YES_BASKET,
) -> Dict[str, Any]:
    """
    Plans a basket on queue-haircut depth: the result assumes every leg fills.

    basket: "yes" (levels are YES asks) or "no" (levels are NO asks); both get the same
    depth haircut and go to the same solver core.

    1. Sizing: quantity = displayed quantity * queue_haircut (assumed).
    2. Plan: capital_cap goes into the LP solver, which takes the most profitable depth
       first, so returns diminish across book levels.
    3. Leg fill probability p = 0.5 ** (latency_ms / half_life_ms) is reported but not
       applied: net_pnl is the planned profit if all legs fill. legrisk.py turns a plan
       into a P&L distribution.
    """
    fill_probability = config.leg_fill_probability
    effective_factor = sizing_factor(config)

    # Haircut applied strictly to volume depth, never price coordinates
    haircut_levels = [
        BookLevel(
            outcome_idx=lvl.outcome_idx,
            price=lvl.price,
            quantity=round(lvl.quantity * effective_factor, 6),
        )
        for lvl in levels
    ]

    result = solve_basket(
        basket,
        num_outcomes=num_outcomes,
        levels=haircut_levels,
        fee_multiplier=config.fee_multiplier,
        days_to_expiry=config.days_to_expiry,
        annual_hurdle_rate=config.annual_hurdle_rate,
        max_capital=capital_cap,
        balance_precision=config.balance_precision,
        fee_type=config.fee_type,
    )

    if not result["arbitrage_found"]:
        return {
            "basket": basket,
            "executed": False,
            "net_pnl": 0.0,
            "capital_deployed": 0.0,
            "guaranteed_payout": 0.0,
            "aroc": 0.0,
            "allocations": [0.0] * len(levels),
            "marginal_values": result.get("marginal_values", []),
            "leg_fill_probability": round(float(fill_probability), 6),
            "sizing_factor": round(float(effective_factor), 6),
        }

    capital_deployed = result["total_cost"]
    net_pnl = result["net_profit"]
    tau_years = max(config.days_to_expiry, 1e-4) / 365.0

    # Annualized Return on Capital (AROC)
    aroc = (net_pnl / capital_deployed) / tau_years if capital_deployed > 0 else 0.0

    return {
        "basket": basket,
        "executed": True,
        "net_pnl": round(float(net_pnl), 4),
        "capital_deployed": round(float(capital_deployed), 4),
        "guaranteed_payout": round(float(result["guaranteed_payout"]), 4),
        "aroc": round(float(aroc), 4),
        "allocations": result["allocations"],
        "marginal_values": result.get("marginal_values", []),
        "leg_fill_probability": round(float(fill_probability), 6),
        "sizing_factor": round(float(effective_factor), 6),
    }


def top_of_book_edge(
    basket: str,
    levels: List[BookLevel],
    num_outcomes: int,
    fee_multiplier: float = 1.0,
) -> Optional[float]:
    """
    Best top-of-book edge per $1 set, after unrounded taker fees (fee(P) = M*0.07*P*(1-P)).

    YES: 1 - sum_m (ask_m + fee(ask_m)) over every outcome's best YES ask; None unless
         every outcome has an ask. (Coverage gating is the caller's job.)
    NO:  sum (bid_m - fee(bid_m)) - 1 over outcomes whose best YES bid bid_m = 1 - best
         NO ask exceeds its fee; None unless at least two outcomes qualify. Buying one NO
         on each such outcome costs sum (1 - bid_m + fee) and pays |S| - 1 at worst; the
         fee on a NO at 1 - bid equals the fee at bid.
    """
    best: Dict[int, float] = {}
    for lvl in levels:
        if 0 <= lvl.outcome_idx < num_outcomes and lvl.quantity > 0:
            if lvl.outcome_idx not in best or lvl.price < best[lvl.outcome_idx]:
                best[lvl.outcome_idx] = lvl.price
    if basket == YES_BASKET:
        if len(best) < num_outcomes:
            return None
        return 1.0 - sum(p + taker_fee_per_contract(p, fee_multiplier) for p in best.values())
    if basket == NO_BASKET:
        terms = []
        for no_ask in best.values():
            bid = 1.0 - no_ask
            fee = taker_fee_per_contract(bid, fee_multiplier)
            if bid > fee:
                terms.append(bid - fee)
        if len(terms) < 2:
            return None
        return sum(terms) - 1.0
    raise ValueError(f"unknown basket {basket!r}")


def generate_capacity_curve(
    levels: List[BookLevel],
    num_outcomes: int,
    config: BacktestConfig,
    capital_steps: List[float],
) -> List[Dict[str, Any]]:
    """
    Computes capital capacity and market impact curve across discrete capital limits.
    Assumes all legs fill (planned figures).
    Demonstrates marginal return decay as capital sweeps through deeper order book levels.
    """
    curve = []
    prev_deployed = 0.0
    prev_pnl = 0.0
    tau_years = max(config.days_to_expiry, 1e-4) / 365.0

    for cap in sorted(capital_steps):
        sim = simulate_execution(levels, num_outcomes, config, capital_cap=cap)

        delta_cap = sim["capital_deployed"] - prev_deployed
        delta_pnl = sim["net_pnl"] - prev_pnl

        # Marginal AROC on incremental capital deployed
        marginal_aroc = (delta_pnl / delta_cap) / tau_years if delta_cap > 1e-4 else 0.0

        curve.append({
            "capital_cap": cap,
            "capital_deployed": sim["capital_deployed"],
            "net_pnl": sim["net_pnl"],
            "aroc": sim["aroc"],
            "marginal_aroc": round(marginal_aroc, 4),
            "executed": sim["executed"],
        })

        if sim["executed"]:
            prev_deployed = sim["capital_deployed"]
            prev_pnl = sim["net_pnl"]

    return curve
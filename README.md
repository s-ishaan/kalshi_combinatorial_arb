# Prediction Market Mutually Exclusive Basket Arbitrage Engine

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![tests](https://github.com/s-ishaan/kalshi_combinatorial_arb/actions/workflows/tests.yml/badge.svg)](https://github.com/s-ishaan/kalshi_combinatorial_arb/actions/workflows/tests.yml)

A quantitative trading engine and replay harness for **mutually exclusive basket arbitrage**: buying one YES contract on every outcome of a mutually exclusive, collectively exhaustive event (e.g., on Kalshi or Polymarket) when the basket costs less than the $1.00 it is guaranteed to pay. It also evaluates the **NO basket**: buying NO on two or more outcomes of a mutually exclusive event, which needs only "at most one YES", not exhaustiveness.

Features a **canonical L2 Limit Order Book normalizer**, a **convex linear programming (HiGHS) allocation solver** with capital hurdle constraints and per-outcome marginal values, and a **leg-risk model** that drops the assumption that every leg fills: each planned basket becomes a P&L distribution (expected P&L, chance of loss, percentiles, worst case) under assumed latency, half-life, queue haircut, leg correlation and unwind slippage. Capacity curves show diminishing marginal AROC across book depth, planned as if every leg fills.

---

## Architecture Overview

```
                      ┌──────────────────────────────────────────────┐
                      │             Kalshi Public REST Feed          │
                      │   (api.elections.kalshi.com/trade-api/v2)    │
                      └──────────────────────┬───────────────────────┘
                                             │
                       ┌─────────────────────┴─────────────────────┐
                       ▼                                           ▼
             [Mode: --mode live]                        [Mode: --mode replay]
          Live Event Poller & Scanner           Synthetic Fixture (1-min snapshots)
                       │                                           │
                       └─────────────────────┬─────────────────────┘
                                             ▼
                      ┌──────────────────────────────────────────────┐
                      │              feed.py (Parser)                │
                      │  Maps resting NO bids (no_dollars) into      │
                      │  synthetic YES asks @ (1.00 - p_no)          │
                      └──────────────────────┬───────────────────────┘
                                             ▼
                      ┌──────────────────────────────────────────────┐
                      │              book.py (OrderBook)             │
                      │  - L2 order book aggregation                 │
                      │  - Same-price depth consolidation            │
                      └──────────────────────┬───────────────────────┘
                                             ▼
                      ┌──────────────────────────────────────────────┐
                      │             solver.py (HiGHS LP)             │
                      │  - Payout floor epigraph constraints         │
                      │  - Cost-of-capital hurdle rate (r * tau)     │
                      │  - Budget capacity constraint                │
                      │  - Marginal value per outcome (LP duals)     │
                      └──────────────────────┬───────────────────────┘
                                             ▼
                      ┌──────────────────────────────────────────────┐
                      │      backtest.py (Sizing & Capacity)         │
                      │  - Size on displayed depth * queue haircut   │
                      │  - Concave Capacity Curve & Marginal AROC    │
                      │    (planned: assumes all legs fill)          │
                      └──────────────────────┬───────────────────────┘
                                             ▼
                      ┌──────────────────────────────────────────────┐
                      │          legrisk.py (Leg Risk)               │
                      │  - Leg fill p = 0.5^(latency / half-life)    │
                      │  - Correlated / independent leg fills        │
                      │  - Hold vs unwind partial fills              │
                      │  - P&L distribution, break-even p            │
                      └──────────────────────────────────────────────┘
```

---

## Quantitative Foundations

### 1. Market Microstructure & Contract Duality
In binary prediction markets, complementary contracts satisfy:
$$\text{Payoff}(\text{YES}) + \text{Payoff}(\text{NO}) \equiv \$1.00$$

On Kalshi, resting limit orders are held entirely as bids. A resting bid to buy NO at price $p_{\text{no}}$ with quantity $q$ is equivalent to an offer to sell YES at:
$$p_{\text{yes}}^{\text{synthetic}} = 1.00 - p_{\text{no}}$$

**Mutually exclusive is not exhaustive.** Kalshi's `mutually_exclusive` flag means *at most* one of an event's markets resolves YES. It does not promise that one of them *will*: "Who will the next Pope be?" with 7 candidate markets is mutually exclusive, but if anyone else is chosen every market resolves NO and a basket of all 7 YES contracts pays $0. A YES basket is only an arbitrage when the markets are also **collectively exhaustive**. `coverage.py` checks this and gives each event one of five statuses:

| Status | Meaning |
|---|---|
| `verified` | `mutually_exclusive` is true **and** either the numeric strikes tile the whole line on the series' settlement step and that step's basis is `rules`, or the event is allowlisted in `data/coverage_allowlist.json` with exactly its current market tickers. |
| `assumed` | As `verified`, but the step's basis is `history`: the brackets tile the line only if settlement really falls on that step, which past settlements suggest but the rules don't state. Any result is conditional. |
| `gap` | Numeric strikes on a known step leave some values uncovered (including a missing open lower or upper end). |
| `overlap` | Numeric strikes on a known step cover some value twice. |
| `unverified` | Anything else: `mutually_exclusive` false or missing, a series whose step is not in the table or has no known basis, custom/functional/structured/missing strike types, strikes off the step grid, or an allowlist entry whose markets differ. |

Strike semantics, all inclusive on a grid of `step`: `less` covers up to cap − step, `less_or_equal` up to cap, `between` floor to cap, `greater` from floor + step, `greater_or_equal` from floor. The step comes from a per-series table that is never inferred from the strikes. Each entry has a **basis**, one of three levels of evidence:

| Basis | Meaning | Status when the brackets tile |
|---|---|---|
| `rules` | The series' contract rules state the step. `KXINX`: step 0.0001 ("consecutive increments of 0.0001", "between" inclusive). | `verified` |
| `history` | The rules don't state it; it is inferred from past settlements. Evidence, not a rule. `KXHIGHNY`: step 1. Its rules say resolution uses "the full precision reported by the Source Agency" (The Weather Company), but all 130 settled events from 2026-08-14 to 2026-12-21 settled on a whole degree with exactly one YES market (checked 2026-12-22). | `assumed` |
| unknown | Not in the table, or a saved step whose basis can't be established. | `unverified` |

The allowlist ships empty.

Replay and the live scanner solve the YES basket for `verified` and `assumed` events only. Replay reports their snapshots, trades and P&L separately, and the live scanner labels any assumed result `CONDITIONAL: whole-degree settlement assumed from history`, never "arbitrage" or "risk-free". **"Risk-free" in this README and in the program's output applies only to verified events.** (The FOMC benchmark's in-code book is the one exception, because its three outcomes are exhaustive by construction: a cut of 50 bps or more, a 25 bps cut, or a pause/hike.)

**Even verified coverage excludes exceptional settlement.** Coverage proves that every *reported value* lands in exactly one market. It does not cover settlement outside the normal path: for example, `KXHIGHNY`'s rules say that if no data is available, all markets resolve to the last fair price set by Kalshi, so the basket may not pay exactly $1.

For an event with $M$ mutually exclusive and collectively exhaustive (coverage-verified) outcomes $m \in \{0, 1, \dots, M-1\}$, a risk-free arbitrage exists if a basket of 1 YES contract across all $M$ outcomes can be acquired for less than $\$1.00$ net of taker fees:
$$\sum_{m=0}^{M-1} \min \left( p_{m, \text{ask}} + \text{fee}(p_{m, \text{ask}}) \right) < 1.00$$

**Kalshi taker fee.** Kalshi's fee schedule (effective July 7, 2026) prices the general trading fee by contract price, not as a flat amount:
$$\text{fee}(P) = M \cdot 0.07 \cdot P \, (1 - P) \quad \text{per contract}$$
where $P$ is the canonical YES price and $M$ is the series fee multiplier (or an event override; `fee_multiplier` on `GET /series/<ticker>`, overrides via `fee_type_override` / `fee_multiplier_override` on `GET /events/<ticker>`, where a null field uses the series value). The fee peaks at $0.0175 per contract at $P = 0.50$ and falls to $0.000693 at $0.01 or $0.99; a NO fill at $1 - P$ pays the same fee as a YES fill at $P$. All quadratic fee types (`quadratic`, `quadratic_with_maker_fees`, `quadratic_with_combo_maker_fees`) charge a liquidity taker this formula; `flat` and unknown types are not modelled and are skipped.

**Rounding** ([docs.kalshi.com/getting_started/fee_rounding](https://docs.kalshi.com/getting_started/fee_rounding)). The LP uses the unrounded fee. After solving, each outcome is treated as one order across its price levels:
$$\text{fill fee} = \lceil M \cdot 0.07 \cdot C \cdot P (1-P) \rceil_{\$0.000001}, \qquad \text{order outlay} = \Big\lceil \textstyle\sum (C \cdot P + \text{fill fee}) \Big\rceil_{\text{balance precision}}$$
Total cost is the sum of order outlays (balance precision $0.01 for non-direct members, $0.0001 for direct members). This approximates Kalshi's per-fill rounding with per-order rebates. Profit and the hurdle are rechecked after rounding, and a trade that no longer clears either is rejected; cost may exceed the budget by at most one balance-precision step per outcome. Implemented in `fees.py`.

### The NO basket

A NO contract on outcome $m$ pays $1 unless $m$ resolves YES. Buy $N_m \ge 0$ NO contracts on each outcome and let $T = \sum_m N_m$. Because the event is mutually exclusive, at most one outcome resolves YES, so the basket pays

$$\text{payout} = \begin{cases} T - N_s & \text{if outcome } s \text{ resolves YES} \\ T & \text{if none does} \end{cases} \qquad \Longrightarrow \qquad \text{guaranteed payout} = T - \max_m N_m$$

Buying one NO on each of $k \ge 2$ outcomes costs $\sum (1 - b_m + \text{fee})$, where $b_m$ is the resting YES bid the NO ask comes from, and pays at least $k - 1$. Outcomes without bids just hold $N_m = 0$.

**Why it doesn't need coverage.** The YES basket pays only if *some* outcome resolves YES, which is what exhaustiveness guarantees. The NO basket's worst case is the opposite: exactly one outcome resolving YES. If none does, it pays more ($T$), so a gap in the brackets can only help it. What it does need is *at most one* YES: `mutually_exclusive` must be true, and the coverage check must not have found an **overlap** (two markets covering the same value could both resolve YES). So the NO basket is evaluated for `verified`, `assumed`, `gap` and `unverified` events, and refused when `mutually_exclusive` is false or missing or coverage is `overlap`. Results are labelled `NO basket: relies on at most one YES`.

**Caveats.**
- **Capital is counted in full.** The model counts the whole cost of every NO contract as capital deployed. Kalshi's optional collateral return can release collateral on mutually exclusive positions and lower it, but it is off by default for new users and isn't modelled.
- **Exceptional settlement can break the payout.** If markets settle outside the normal path, for example all at a last fair price set by Kalshi when no data is available, the basket may not pay $T - \max_m N_m$.

### 2. Convex Optimization Formulation (Linear Program)
When order books have multi-tiered depth and non-uniform volume, the optimal contract allocations are solved via an epigraph LP.

**Decision Vector:**
$$z = \begin{bmatrix} x_0 & x_1 & \dots & x_{K-1} & t \end{bmatrix}^T$$
where $x_k$ is the allocation for order book tier $k$, and $t$ is the guaranteed minimum gross payout across all outcomes.

**Objective:**
$$\min_{z} \quad \sum_{k=0}^{K-1} (p_k + \text{fee}(p_k)) x_k - t \quad \iff \quad \max_{z} \quad \left( t - \text{Total Cost} \right)$$

**Subject to:**
1. **Payout Floors ($M$ outcome constraints):**
   $$t - \sum_{k \in \text{outcome } m} x_k \le 0 \quad \forall m \in \{0, \dots, M-1\}$$
2. **Annualized Return on Capital (AROC) Hurdle Constraint:**
   $$(1 + r \cdot \tau) \sum_{k=0}^{K-1} (p_k + \text{fee}(p_k)) x_k - t \le 0$$
   where $r$ is the minimum required annual hurdle rate (e.g. 15%) and $\tau = \frac{\text{days to expiry}}{365}$.
3. **Capital Budget Constraint:**
   $$\sum_{k=0}^{K-1} (p_k + \text{fee}(p_k)) x_k \le \text{Capital Cap}$$
4. **Volume Bounds:**
   $$0 \le x_k \le q_k, \quad t \ge 0$$

**NO basket.** The same LP, with $x_k$ allocating NO asks (from YES bids at $1 - b$) and the payout floors replaced by one per outcome resolving YES plus one for none:
$$t \le T - N_s \quad \forall s \in \{0, \dots, M-1\}, \qquad t \le T, \qquad \text{where } N_m = \sum_{k \in \text{outcome } m} x_k,\; T = \sum_m N_m$$
The hurdle, budget and volume constraints, the fee, the per-outcome order rounding and the post-rounding checks are shared (`solver.py`); after rounding the payout is recomputed as $T - \max_m N_m$. Its first $M + 1$ duals are the marginal values of "outcome $s$ resolves YES" and "none does".

### 3. Marginal Values
`marginal_values` are the absolute duals $|\lambda_m|$ of the payout constraints: the LP's marginal value of one more dollar of payout in each outcome. Stationarity on $t$ gives $\sum_m |\lambda_m| = 1 + |\mu|$, where $\mu$ is the hurdle dual, so they sum to 1 by construction when the hurdle isn't binding. They aren't unique at a degenerate solution, and they aren't probabilities.

### 4. Leg Risk: Not Every Leg Fills

A basket is one order (leg) per outcome, all sent together. The planned profit is only earned if **every** leg fills; a partial fill leaves an unhedged position. `legrisk.py` turns each planned basket into a P&L distribution. **Every parameter below is an assumption, not a measurement**; each has a CLI option (defaults in brackets).

- **Sizing.** The basket is solved on displayed depth $\times$ queue haircut $\kappa$ (`--queue-haircut`, 0.75). Latency does not shrink size.
- **Leg fill probability.** Each leg fills with $p = 0.5^{\,\text{latency} / t_{1/2}}$ (`--latency-ms` 25, `--half-life-ms` 45, so $p = 0.680395$). Each leg fills completely or not at all.
- **Correlation.** With probability $\rho$ (`--leg-correlation`, 0) one draw decides all legs together; otherwise each leg draws independently. Each leg's own chance stays $p$.
- **P&L of a fill pattern.** All legs fill: the planned profit. None: 0. Otherwise the better of **holding** the filled legs (their worst-case payout minus their outlays) and **unwinding** them into the same snapshot's bids (YES legs into YES bids, NO legs into NO bids): usable depth per bid level is displayed $\times\ \kappa$, the sale price is bid $-$ slippage (`--unwind-slippage`, $0.01) floored at 0, the taker fee at the sale price is rounded up to $0.000001 per level, and proceeds per leg are rounded down to $0.01. Contracts beyond that depth are **unsold, marked** at best bid $-$ slippage less fee (0 with no bid); the model also reports the worst case if they end up worth 0.
- **Distribution.** Up to 12 legs every fill pattern is enumerated exactly; above that, Monte Carlo with a fixed seed (10,000 paths). Reported: expected P&L, chance of loss, chance all legs fill, 5th/50th/95th percentiles, worst case, and **break-even $p$**: the lowest $p$ above which expected P&L at $\rho = 0$ stays $\ge 0$ (or "none").

**What it shows.** At the default assumptions the edges in this repo's examples do not survive leg risk:

| Basket | Planned (all legs fill) | Expected, $\rho$ = 0 | $\rho$ = 0.5 | $\rho$ = 1 | P(loss), $\rho$ = 0 | Break-even $p$ |
|---|---|---|---|---|---|---|
| Synthetic 15:05 ($180.06) | $7.44 | -$6.65 | -$0.79 | $5.06 | 0.652 | 0.876 |
| Synthetic 15:15 ($132.70) | $2.30 | -$6.87 | -$2.65 | $1.56 | 0.652 | 0.949 |
| FOMC benchmark, no cap ($179.50) | $8.00 | -$10.17 | -$2.37 | $5.44 | 0.652 | 0.902 |
| Synthetic replay session | $9.74 | -$13.52 | -$3.45 | $6.63 | 0.816 (simulated) | – |

With independent legs ($\rho = 0$) a three-leg basket fills completely only $p^3 = 31.5\%$ of the time, and every partial fill of these YES baskets loses money (unwinding costs the spread, slippage and fees twice), so expected P&L is negative unless $p$ is near 0.9. At $\rho = 1$ (all legs fill or none) expected P&L is simply $p \times$ planned. A NO basket can do better on partial fills, because holding two filled NO legs can still pay out.

**Limits.** Exit prices come from the same snapshot's bids (no book move between entry and exit); legs fill fully or not at all (no partial fills); a missed leg is never chased at a worse price; trades are independent of each other; and all of latency, half-life, queue haircut, correlation and slippage are assumed. Replay state does not depend on random fills: used depth grows by planned contracts / $\kappa$, and the full planned cost stays locked whether or not legs fill.

---

## Project Structure

```
kalshi/
├── book.py             # Canonical L2 Limit Order Book with synthetic contract mapping
├── fees.py             # Kalshi taker fee M*0.07*P*(1-P), order rounding, fee-setting resolution
├── coverage.py         # Exhaustiveness check: verified / assumed / gap / overlap / unverified
├── solver.py           # SciPy HiGHS LP solver (epigraph form) and marginal values
├── backtest.py         # Sizing on queue-haircut depth & capacity curves (all legs fill)
├── legrisk.py          # Leg risk: fill patterns, hold vs unwind, P&L distribution
├── feed.py             # Kalshi unauthenticated REST client, parser & ReplayHarness
├── main.py             # Unified CLI runner (replay, live, benchmark, and record modes)
├── run.sh              # One-command all-in-one demo runner (tests + replay + benchmark + live)
├── Makefile            # Quick command targets (make demo, make test, make replay, etc.)
├── data/
│   ├── synthetic_replay_sp500.jsonl  # Synthetic fixture: 25 1-minute snapshots (not Kalshi data)
│   ├── coverage_allowlist.json       # Hand-checked exhaustive events with non-numeric strikes (empty)
│   └── recorded/                     # Live recordings from --mode record (gitignored)
├── scripts/
│   └── make_synthetic_replay.py   # Regenerates the synthetic fixture
├── tests/
│   ├── test_book.py    # Order book mapping and aggregation tests
│   ├── test_solver.py  # LP constraints, budget capping, marginal values
│   ├── test_backtest.py# Sizing and capacity curve monotonicity tests
│   ├── test_legrisk.py # Leg-risk model: targets, unwinding, Monte Carlo vs exact
│   ├── test_feed.py    # Kalshi JSON parsing and replay harness tests
│   ├── test_fees.py    # Fee formula, rounding, fee types and event overrides
│   ├── test_coverage.py# Coverage statuses, allowlist, replay and live gating
│   ├── test_no_basket.py# NO-basket solver targets, payout brute force, gating and edges
│   └── test_recorder.py# Recorder (mocked client) and replay heading tests
├── requirements.txt    # Project dependencies
└── README.md
```

---

## Quickstart

### 1. Prerequisites & Installation
* Python 3.10+
* NumPy & SciPy

```bash
# Clone the repository
git clone https://github.com/your-username/kalshi-combinatorial-arb.git
cd kalshi-combinatorial-arb

# Create and activate a virtual environment (.venv is gitignored)
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies into it
pip install -r requirements.txt
```

Optional: `export KALSHI_API_BASE_URL=...` to point the client at another API base URL (default `https://api.elections.kalshi.com/trade-api/v2`). Every other setting is a CLI option.

---

### 2. One-Command Full Showcase (Recommended)
To run the **entire suite in sequence** (unit tests $\to$ synthetic fixture replay $\to$ capacity curve benchmark $\to$ live Kalshi scan):

```bash
./run.sh
# or using Make:
make demo
```

Execution finishes in **~3 seconds** with all-green verification and formatted tables.

---

### 3. Individual Execution Modes

You can also run any component independently:

#### A. Run Synthetic Fixture Replay (Default)
Replays a synthetic fixture of 25 1-minute snapshots of a 3-outcome S&P 500 bracket order book, in Kalshi's JSON format:
```bash
python3 main.py --mode replay
# or: make replay
```

> **Note:** The fixture is hand-built; it was not captured from Kalshi. Its three markets (below 5800, 5800–5850, above 5850 on a 0.01 step) are marked mutually exclusive and tile the whole line, so they pass the coverage check. It has two built-in arbitrage windows (snapshots 5–8, where the basket of YES asks sums to $0.91, and 15–18, where it sums to $0.94; every other snapshot sums to $1.04). Its P&L therefore tests the code and is not evidence of a tradable edge. Regenerate it with `python3 scripts/make_synthetic_replay.py data/synthetic_replay_sp500.jsonl`.

**Sample Output:**
```text
============================================================================
  SYNTHETIC FIXTURE REPLAY - EXECUTION REPORT
============================================================================
  Dataset:                 data/synthetic_replay_sp500.jsonl
  Snapshots Processed:     25
  Malformed Lines Skipped: 0
  Incomplete Skipped:      0
  Unsupported Fee Type:    0 skipped
  At or After Close:       0 skipped
  YES Coverage Skipped:    gap 0, overlap 0, unverified 0 (YES-basket eligibility only)
  YES Solved Snapshots:    verified 25, assumed 0
  NO Basket Snapshots:     evaluated 25; refused: overlap 0, not mutually exclusive 0
  Fee Multiplier(s) Used:  1
  Fee Assumptions:         fee multiplier: assumed 1.0; fee type: assumed quadratic
  Expiry Assumptions:      days to expiry: assumed 1
  Leg Fill Probability (assumed): 68.04% per leg (latency 25 ms, half-life 45 ms)
  Other Assumptions:       queue haircut 0.75, leg correlation 0, unwind slippage $0.01, session capital $500.00
  Opportunity Snapshots:   8 (YES 8, NO 0; full displayed book, ignoring used depth and cap)
  Opportunity Episodes:    YES 2, NO 0
  Trades Planned:          2 (2 with negative expected P&L, flagged)
  Capital Locked:          $312.76 (full planned cost, whether or not legs fill)
  YES verified: 2 trades, $312.76 locked, planned profit (all legs fill) $9.74, expected P&L -$13.52 (rho 0)
  YES assumed:  0 trades, $0.00 locked, planned profit (all legs fill) $0.00, expected P&L $0.00 (rho 0)
  NO basket:    0 trades, $0.00 locked, planned profit (all legs fill) $0.00, expected P&L $0.00 (rho 0)
    (NO basket: relies on at most one YES)
  Best Top-of-Book Edge (per $1 set, after unrounded fees):
    YES verified: +$0.0480 at 2024-10-30 15:05:00; positive in 8 of 25 snapshots
    YES assumed:  n/a (no snapshot qualified)
    NO basket:    -$0.1416 at 2024-10-30 15:00:00; positive in 0 of 25 snapshots
  Session Return:          planned 3.11% (all legs fill), expected -4.32% (rho 0); not annualised
  Session Leg Risk (trades independent; percentiles simulated, fixed seed):
     rho |   Planned |  Expected | P(loss) |   5th pct |    Median |  95th pct |     Worst
       0 |     $9.74 |   -$13.52 |   0.816 |   -$32.00 |   -$13.93 |     $9.74 |   -$33.14
     0.5 |     $9.74 |    -$3.45 |   0.497 |   -$26.00 |     $0.00 |     $9.74 |   -$33.14
       1 |     $9.74 |     $6.63 |   0.000 |     $0.00 |     $7.44 |     $9.74 |     $0.00
    Worst case if unsold, marked contracts end up worth 0: -$144.35
----------------------------------------------------------------------------
  Trades (planned = all legs fill; expected and risk at rho 0):
  Timestamp           |   Locked |  Planned | Plan Ret | Expected | P(loss) |    Worst | If unsold=0 | Break-even p | Basket
  -------------------------------------------------------------------------------------------------------------------------------
  2024-10-30 15:05:00 | $ 180.06 |    $7.44 |    4.13% |   -$6.65 |   0.652 |  -$18.61 |     -$91.72 |        0.876 | YES verified  NEGATIVE EXPECTED P&L
  2024-10-30 15:15:00 | $ 132.70 |    $2.30 |    1.73% |   -$6.87 |   0.652 |  -$14.53 |     -$52.63 |        0.949 | YES verified  NEGATIVE EXPECTED P&L
  'Plan Ret' = planned profit / locked capital, all legs fill, not annualised.
  'Worst' marks unsold contracts at best bid - slippage; 'If unsold=0' values them at 0.
============================================================================
```

#### B. Run Live Kalshi Scanner
Pulls live mutually exclusive events directly from Kalshi's public exchange API, prints each event's coverage status and reason, and evaluates the YES basket only for `verified` and `assumed` events. Assumed results are labelled `CONDITIONAL: whole-degree settlement assumed from history`; it never prints a YES profit for the other statuses. It also evaluates the NO basket wherever it is allowed (mutually exclusive, no overlap), labelling any result `NO basket: relies on at most one YES`, and prints each basket's top-of-book edge after fees. If any book fetch fails (after 2 retries), it prints the failure and skips the event. The hurdle uses each event's real time to settlement: the latest `expected_expiration_time` (else `close_time`) among its markets, minus now. If no market has either, it prints `days to expiry: assumed 7`; events at or after close are skipped. `--limit` sets how many events to scan (default 5):
```bash
python3 main.py --mode live --limit 50
# or: make live
```

#### C. Record Live Kalshi Order Books
Appends snapshots of one event's order books to `data/recorded/<event_ticker>_<UTC date>.jsonl` (or `--output`), every `--interval` seconds measured start to start:
```bash
python3 main.py --mode record --event KXHIGHNY-26DEC22 --interval 60 --count 120
# omit --count to record until Ctrl-C
```
The books in a snapshot are fetched one after another, not atomically; each market saves its own `fetched_at`, and the summary prints the widest first-to-last fetch gap. A book that still fails after 3 retries (with backoff, including on HTTP 429) is saved as `orderbook: null` with its error, and the snapshot is marked `complete: false`. If a recording's last line was cut off (for example by a crash mid-write), the recorder adds a newline before appending, so new snapshots start on their own line. Replaying a recording skips and counts incomplete snapshots and malformed lines:
```bash
python3 main.py --mode replay --dataset data/recorded/KXHIGHNY-26DEC22_2026-12-23.jsonl
```
Each market also saves `close_time` and `expected_expiration_time` (null if the API has no such field). Each snapshot also saves `strike_step` and `strike_step_basis` (from the step table; null if unknown) and each market's Kalshi `status`. In replay, a saved step and basis are used as saved; a saved step with no basis takes the table's basis if the table's step for that series matches, and is otherwise `unverified`; with no saved step, the table supplies both. Snapshots skipped for gap, overlap or unverified are counted per status; these counters describe YES-basket eligibility only. `KXHIGHNY` recordings replay as `assumed`.

Replay evaluates both baskets on every usable snapshot: the YES basket where coverage is verified or assumed, and the NO basket where `mutually_exclusive` is true and coverage is not `overlap`. The two take different liquidity (YES asks come from NO bids, NO asks from YES bids), so both can trade on one snapshot. Trades record their basket, and the report shows YES-verified, YES-assumed and NO trades and P&L separately, plus each set's best top-of-book edge per $1 set after unrounded fees, its timestamp, and the number of snapshots where it was positive. The YES edge is $1 - \sum (\text{ask} + \text{fee})$, defined only when every outcome has an ask. The NO edge is $\sum (b - \text{fee}) - 1$ over outcomes whose best YES bid $b$ exceeds its fee, defined only when at least two do.

**Time to close.** Each snapshot's `days_to_expiry`, used by the hurdle, is (latest `expected_expiration_time`, else `close_time`, among its markets − snapshot timestamp) / 86400. `expected_expiration_time` is preferred because capital is locked until settlement, not just until trading closes; recordings made before it was saved fall back to `close_time`. If no market has either (as in the synthetic fixture), the config value is used and the report says `days to expiry: assumed X`. Snapshots at or after close are skipped and counted.

**Session accounting.** Replay never buys the same liquidity twice. It tracks used depth per (market ticker, basket, price): before each solve, `used = min(used, displayed)`, a level that is no longer displayed resets to 0, and only `displayed - used` is offered. So an unchanged book offers nothing new, and only quantity added since the last trade is available. After a trade, the planned contracts divided by the queue haircut are marked used: the haircut treats the rest of that depth as lost to competitors. This state follows the plan, not random fills. A snapshot skipped for a basket leaves its state alone. The capital cap (`--capital`, default `$500`) is one limit for the whole session, shared by both baskets, YES first, then NO. The full planned cost is locked until the replay ends, whether or not the legs fill, so each solve gets `max(0, cap - deployed so far)`; order rounding can exceed it by at most $0.01 per outcome.

**Reporting.** The report separates three counts. *Opportunity snapshots* are snapshots where a basket solves profitably on the full displayed book, with the haircut, ignoring used depth and the session cap. *Episodes* are runs of consecutive snapshots with an opportunity, counted per basket; a snapshot skipped for that basket (incomplete, unsupported fee type, refused coverage) doesn't end one. *Trades* are what the session planned to buy. On the synthetic fixture: 8 opportunity snapshots, 2 episodes, 2 trades. Each trade shows its **planned profit (all legs fill)** and planned return (planned profit / locked capital) next to its **expected P&L**, chance of loss, worst case (marked, and with unsold contracts worth 0) and break-even leg fill probability, at the chosen leg correlation. Trades with negative expected P&L are flagged, not skipped. The summary adds the session distribution at $\rho$ = 0, 0.5 and 1, treating trades as independent; its percentiles and chance of loss are simulated with a fixed seed. The leg fill probability is shown as **Leg Fill Probability (assumed)**. Planned profit is never called realized. Replay results are not annualised; the AROC hurdle and the benchmark's AROC table are unchanged.

Replay headings come from each snapshot's `source` key: `SYNTHETIC FIXTURE` (`"synthetic"`), `KALSHI RECORDING` (`"kalshi_live"`), or `UNKNOWN SOURCE` (missing, mixed or other).

Fees: the recorder fetches the series fee settings once, at the start, and re-reads the event's fee overrides (`fee_type_override`, `fee_multiplier_override`) from every snapshot's event fetch, so an event override that changes during a recording is picked up from the next snapshot. A change to the series' own fee settings during a recording is not. It saves the values used in every snapshot as `fee_type`, `fee_multiplier` and `fee_source` (`"event_override"`, `"series"` or `"unavailable"`, with any error in `fee_error`). Replay uses the saved values and never calls the network; if they are missing (as in the synthetic fixture and older recordings) it prints `fee multiplier: assumed 1.0; fee type: assumed quadratic`, and it skips and counts snapshots with an unsupported fee type. The live scanner fetches the series settings once per series and each event's overrides from `GET /events/<ticker>`.

#### D. Run Benchmark Simulation (Leg Risk & Capacity Curve)
Simulates an FOMC rate decision market (with resting YES bids of 0.16, 0.46 and 0.22, 300 contracts each, to unwind into), prints the leg-risk distribution of the basket planned on haircut depth, and the diminishing marginal returns curve, which assumes all legs fill:
```bash
python3 main.py --mode benchmark
# or: make benchmark
```

**Sample Output (sections 4 and 5):**
```text
[4] Leg Risk: Planned on Queue-Haircut Depth, Legs May Not All Fill (no capital cap):
    Assumed: latency 25 ms, half-life 45 ms (leg fill probability p = 0.680395), queue haircut 0.75, leg correlation 0, unwind slippage $0.01
    Planned Cost:              $179.50 (3 legs: 187.5, 187.5, 187.5 contracts)
    Planned Profit (all legs fill): $8.00
    Break-even Leg Fill p (rho 0): 0.902
     rho |  Expected | P(loss) | P(all fill) |   5th pct |    Median |  95th pct |     Worst
       0 |   -$10.17 |   0.652 |       0.315 |   -$24.53 |   -$12.37 |     $8.00 |   -$24.53
     0.5 |    -$2.37 |   0.326 |       0.498 |   -$24.53 |     $0.00 |     $8.00 |   -$24.53
       1 |     $5.44 |   0.000 |       0.680 |     $0.00 |     $8.00 |     $8.00 |     $0.00
    Worst case if unsold, marked contracts end up worth 0: -$24.53

[5] Capital Capacity Curve & Market Impact Analysis (assumes all legs fill):
    Budget Cap |   Deployed |    Net PnL |      AROC |  Marginal AROC
    --------------------------------------------------------------
    $    25.00 | $    25.01 | $     1.57 |    11.45x |         11.45x
    $    50.00 | $    50.01 | $     3.15 |    11.49x |         11.53x
    $    75.00 | $    75.01 | $     4.73 |    11.51x |         11.53x
    $   100.00 | $   100.02 | $     6.30 |    11.49x |         11.45x
    $   150.00 | $   150.01 | $     7.47 |     9.09x |          4.29x
    $   250.00 | $   179.50 | $     8.00 |     8.13x |          3.26x
    (Net PnL here is planned: it assumes every leg fills. See [4] for the distribution.)
```
Deployed can exceed the budget cap by up to $0.01 per outcome because each order's outlay is rounded up to the cent after solving; the same rounding adds small wiggles to the marginal AROC column.

---

## Running Automated Tests

Run the full suite using Python's built-in `unittest` runner, `pytest`, or `make test`:

```bash
python3 -m unittest discover -s tests -p "test_*.py" -v
# or: make test
```

The unit tests verify:
* Direct vs. synthetic contract mapping ($1.00 - p$).
* Price-level depth aggregation.
* LP optimization, budget capping, and missing-outcome rejection.
* Kalshi taker fee at 0.01 / 0.50 / 0.99, YES/NO symmetry, multipliers, order-level rounding and the post-rounding profit and hurdle recheck.
* Fee types (flat refused, missing assumed quadratic) and event fee overrides read from the event object (set, partly null, absent, unavailable, changed mid-recording).
* Sizing on queue-haircut depth (latency sets the leg fill probability, not size).
* Leg risk: the synthetic, FOMC and NO-basket targets; unwinding best bid first with slippage, fees and rounding down; unsold contracts marked or worth 0; hold chosen over unwind when better; rho = 1 as all-or-nothing; latency 0 giving expected = planned; Monte Carlo agreeing with exact enumeration; same seed, same output; break-even p.
* Kalshi JSON order book parsing and replay harness execution.
* Recorder append, retry/backoff, permanent-failure handling and start-to-start timing (mocked client).
* Cut-off last lines repaired before appending; replay and source labelling skip malformed lines.
* Replay skipping of incomplete snapshots and source-based replay headings.
* Replay accounting: an unchanged book, quantity added, quantity reduced and a level that disappears and returns; haircut depth used up; YES and NO depth tracked apart; a skipped snapshot leaving state alone; YES and NO sharing one session cap; repeated `run()` calls giving identical results; opportunity snapshots, episodes (per basket, not ended by an incomplete snapshot) and trades counted separately; planned and expected session returns.
* Time to close: `close_time` present, missing (config value assumed) and passed (skipped); `expected_expiration_time` preferred; a long horizon failing the hurdle; the same in the live scanner.
* NO basket: the four hand-worked targets (full depth; a thin outcome limiting the sets; an outcome with no bids; no trade), order rounding rejecting a thin edge, a brute-force check of the payout against every result including none resolving YES, gating (`mutually_exclusive` false or missing, overlap refused, unverified and gap allowed for NO but refused for YES), YES and NO on one snapshot reported separately, top-of-book edges, the depth haircut, and `--limit`.
* Coverage: full tilings, `assumed` for a history-basis step (gaps and overlaps still reported as such), a missing or unknown basis, gaps, overlaps, missing lower/upper ends, unknown step, off-grid and custom strikes, `mutually_exclusive` false or missing, allowlist match and mismatch; replay counts per status and reports verified and assumed snapshots, trades and P&L separately; the live scanner labels assumed results CONDITIONAL; the live scanner refuses unverified events for the YES basket (a 7-candidate event shows no YES profit) and skips events with a failed book fetch.

---

## License
MIT License. Free for academic research, educational use, and portfolio inspection.


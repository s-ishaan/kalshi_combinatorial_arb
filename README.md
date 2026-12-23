# Prediction Market Mutually Exclusive Basket Arbitrage Engine

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Tests: passing](https://img.shields.io/badge/tests-95%2F95%20passing-brightgreen.svg)]()

A quantitative trading engine and replay harness for **mutually exclusive basket arbitrage**: buying one YES contract on every outcome of a mutually exclusive, collectively exhaustive event (e.g., on Kalshi or Polymarket) when the basket costs less than the $1.00 it is guaranteed to pay.

Features a **canonical L2 Limit Order Book normalizer**, a **convex linear programming (HiGHS) allocation solver** with capital hurdle constraints and Arrow-Debreu state price recovery, and an **execution realism simulator** modeling latency decay ($0.5^{\Delta t / t_{1/2}}$), queue priority haircuts, and diminishing marginal AROC across book depth.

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
                      │  - Arrow-Debreu state price extraction       │
                      └──────────────────────┬───────────────────────┘
                                             ▼
                      ┌──────────────────────────────────────────────┐
                      │           backtest.py (Simulator)            │
                      │  - Latency half-life decay: 0.5^(dt / t_half)│
                      │  - Queue position fill haircut               │
                      │  - Concave Capacity Curve & Marginal AROC    │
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

### 3. Arrow-Debreu State Prices
The dual variables (shadow prices) of the $M$ payout constraints, $\lambda_0, \dots, \lambda_{M-1}$, satisfy:
$$\lambda_m = \frac{\partial (\text{Profit})}{\partial (\text{Payout in state } m)}$$
In the absence of fee distortions, $|\lambda_m|$ recovers the **implied risk-neutral probability distribution** over the mutually exclusive outcome space ($\sum_{m=0}^{M-1} |\lambda_m| \approx 1.00$).

### 4. Execution Realism: Latency Decay & Queue Haircuts
Real arbitrage flow faces competing algorithmic latency. We model book fill probability using an exponential half-life decay function:
$$P(\text{survival}) = 0.5^{\frac{\Delta t_{\text{latency}}}{t_{1/2}}}$$
Combined with an adverse queue competition haircut $\kappa_{\text{queue}} \in (0, 1]$, effective executable depth is scaled:
$$q_k^{\text{effective}} = q_k \cdot P(\text{survival}) \cdot \kappa_{\text{queue}}$$

---

## Project Structure

```
kalshi/
├── book.py             # Canonical L2 Limit Order Book with synthetic contract mapping
├── fees.py             # Kalshi taker fee M*0.07*P*(1-P), order rounding, fee-setting resolution
├── coverage.py         # Exhaustiveness check: verified / assumed / gap / overlap / unverified
├── solver.py           # SciPy HiGHS LP solver with epigraph & state price extraction
├── backtest.py         # Latency decay, queue haircut simulator & capacity curves
├── feed.py             # Kalshi unauthenticated REST client, parser & ReplayHarness
├── main.py             # Unified CLI runner (replay, live, benchmark, and record modes)
├── run.sh              # One-command all-in-one demo runner (tests + replay + benchmark + live)
├── Makefile            # Quick command targets (make demo, make test, make replay, etc.)
├── .env.example        # Environment configuration template (API URLs, fees, latencies)
├── data/
│   ├── synthetic_replay_sp500.jsonl  # Synthetic fixture: 25 1-minute snapshots (not Kalshi data)
│   ├── coverage_allowlist.json       # Hand-checked exhaustive events with non-numeric strikes (empty)
│   └── recorded/                     # Live recordings from --mode record (gitignored)
├── scripts/
│   └── make_synthetic_replay.py   # Regenerates the synthetic fixture
├── tests/
│   ├── test_book.py    # Order book mapping and aggregation tests
│   ├── test_solver.py  # LP constraints, budget capping, state price tests
│   ├── test_backtest.py# Latency decay and capacity curve monotonicity tests
│   ├── test_feed.py    # Kalshi JSON parsing and replay harness tests
│   ├── test_fees.py    # Fee formula, rounding, fee types and event overrides
│   ├── test_coverage.py# Coverage statuses, allowlist, replay and live gating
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

# (Optional) Copy configuration template
cp .env.example .env
```

---

### 2. One-Command Full Showcase (Recommended)
To run the **entire suite in sequence** (95 unit tests $\to$ synthetic fixture replay $\to$ capacity curve benchmark $\to$ live Kalshi scan):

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
  Coverage Skipped:        gap 0, overlap 0, unverified 0
  Solved Snapshots:        verified 25, assumed 0
  Fee Multiplier(s) Used:  1
  Fee Assumptions:         fee multiplier: assumed 1.0; fee type: assumed quadratic
  Opportunities Detected:  8
  Trades Executed:         8
  Execution Fill Rate:     68.04% (Avg Latency Survival)
  Total Capital Deployed:  $851.20
  Verified: 8 trades, $851.20 deployed, net PnL $26.51
  Assumed:  0 trades, $0.00 deployed, net PnL $0.00
  Average Realized AROC:   10.70x (Annualized)
----------------------------------------------------------------------------
  Timestamp            |   Deployed |     Payout |    Net PnL |     AROC | Coverage
  -------------------------------------------------------------------------------
  2024-10-30 15:05:00  | $   122.51 | $   127.57 | $     5.06 |   15.09x | verified
  2024-10-30 15:06:00  | $   122.51 | $   127.57 | $     5.06 |   15.09x | verified
  2024-10-30 15:07:00  | $   122.51 | $   127.57 | $     5.06 |   15.09x | verified
  ...
============================================================================
```

#### B. Run Live Kalshi Scanner
Pulls live mutually exclusive events directly from Kalshi's public exchange API, prints each event's coverage status and reason, and evaluates the YES basket only for `verified` and `assumed` events. Assumed results are labelled `CONDITIONAL: whole-degree settlement assumed from history`; it never prints a profit for the other statuses. If any book fetch fails (after 2 retries), it prints the failure and skips the event:
```bash
python3 main.py --mode live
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
Each snapshot also saves `strike_step` and `strike_step_basis` (from the step table; null if unknown) and each market's Kalshi `status`. In replay, a saved step and basis are used as saved; a saved step with no basis takes the table's basis if the table's step for that series matches, and is otherwise `unverified`; with no saved step, the table supplies both. Snapshots skipped for gap, overlap or unverified are counted per status. `KXHIGHNY` recordings replay as `assumed`.

Replay headings come from each snapshot's `source` key: `SYNTHETIC FIXTURE` (`"synthetic"`), `KALSHI RECORDING` (`"kalshi_live"`), or `UNKNOWN SOURCE` (missing, mixed or other).

Fees: the recorder fetches the series fee settings once, at the start, and re-reads the event's fee overrides (`fee_type_override`, `fee_multiplier_override`) from every snapshot's event fetch, so an event override that changes during a recording is picked up from the next snapshot. A change to the series' own fee settings during a recording is not. It saves the values used in every snapshot as `fee_type`, `fee_multiplier` and `fee_source` (`"event_override"`, `"series"` or `"unavailable"`, with any error in `fee_error`). Replay uses the saved values and never calls the network; if they are missing (as in the synthetic fixture and older recordings) it prints `fee multiplier: assumed 1.0; fee type: assumed quadratic`, and it skips and counts snapshots with an unsupported fee type. The live scanner fetches the series settings once per series and each event's overrides from `GET /events/<ticker>`.

#### D. Run Benchmark Simulation (Capacity Curve Analysis)
Simulates an FOMC rate decision market and prints the diminishing marginal returns curve:
```bash
python3 main.py --mode benchmark
# or: make benchmark
```

**Capacity Curve Sample:**
```text
    Budget Cap |   Deployed |    Net PnL |      AROC |  Marginal AROC
    --------------------------------------------------------------
    $    25.00 | $    25.01 | $     1.57 |    11.45x |         11.45x
    $    50.00 | $    50.01 | $     3.15 |    11.49x |         11.53x
    $    75.00 | $    75.02 | $     4.58 |    11.15x |         10.46x
    $   100.00 | $   100.02 | $     5.03 |     9.19x |          3.30x
    $   150.00 | $   122.13 | $     5.44 |     8.14x |          3.38x
    $   250.00 | $   122.13 | $     5.44 |     8.14x |          0.00x
```
Deployed can exceed the budget cap by up to $0.01 per outcome because each order's outlay is rounded up to the cent after solving; the same rounding adds small wiggles to the marginal AROC column.

---

## Running Automated Tests

Run the full suite using Python's built-in `unittest` runner, `pytest`, or `make test`:

```bash
python3 -m unittest discover -s tests -p "test_*.py" -v
# or: make test
```

All 95 unit tests verify:
* Direct vs. synthetic contract mapping ($1.00 - p$).
* Price-level depth aggregation.
* LP optimization, budget capping, and missing-outcome rejection.
* Kalshi taker fee at 0.01 / 0.50 / 0.99, YES/NO symmetry, multipliers, order-level rounding and the post-rounding profit and hurdle recheck.
* Fee types (flat refused, missing assumed quadratic) and event fee overrides read from the event object (set, partly null, absent, unavailable, changed mid-recording).
* Latency decay mathematical properties.
* Kalshi JSON order book parsing and replay harness execution.
* Recorder append, retry/backoff, permanent-failure handling and start-to-start timing (mocked client).
* Cut-off last lines repaired before appending; replay and source labelling skip malformed lines.
* Replay skipping of incomplete snapshots and source-based replay headings.
* Coverage: full tilings, `assumed` for a history-basis step (gaps and overlaps still reported as such), a missing or unknown basis, gaps, overlaps, missing lower/upper ends, unknown step, off-grid and custom strikes, `mutually_exclusive` false or missing, allowlist match and mismatch; replay counts per status and reports verified and assumed snapshots, trades and P&L separately; the live scanner labels assumed results CONDITIONAL; the live scanner refuses unverified events (a 7-candidate event shows no profit) and skips events with a failed book fetch.

---

## License
MIT License. Free for academic research, educational use, and portfolio inspection.


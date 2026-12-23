# Prediction Market Mutually Exclusive Basket Arbitrage Engine

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Tests: passing](https://img.shields.io/badge/tests-27%2F27%20passing-brightgreen.svg)]()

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

For an event with $M$ mutually exclusive and collectively exhaustive outcomes $m \in \{0, 1, \dots, M-1\}$, a risk-free arbitrage exists if a basket of 1 YES contract across all $M$ outcomes can be acquired for less than $\$1.00$ net of taker fees:
$$\sum_{m=0}^{M-1} \min \left( p_{m, \text{ask}} + \text{fee} \right) < 1.00$$

### 2. Convex Optimization Formulation (Linear Program)
When order books have multi-tiered depth and non-uniform volume, the optimal contract allocations are solved via an epigraph LP.

**Decision Vector:**
$$z = \begin{bmatrix} x_0 & x_1 & \dots & x_{K-1} & t \end{bmatrix}^T$$
where $x_k$ is the allocation for order book tier $k$, and $t$ is the guaranteed minimum gross payout across all outcomes.

**Objective:**
$$\min_{z} \quad \sum_{k=0}^{K-1} (p_k + \text{fee}) x_k - t \quad \iff \quad \max_{z} \quad \left( t - \text{Total Cost} \right)$$

**Subject to:**
1. **Payout Floors ($M$ outcome constraints):**
   $$t - \sum_{k \in \text{outcome } m} x_k \le 0 \quad \forall m \in \{0, \dots, M-1\}$$
2. **Annualized Return on Capital (AROC) Hurdle Constraint:**
   $$(1 + r \cdot \tau) \sum_{k=0}^{K-1} (p_k + \text{fee}) x_k - t \le 0$$
   where $r$ is the minimum required annual hurdle rate (e.g. 15%) and $\tau = \frac{\text{days to expiry}}{365}$.
3. **Capital Budget Constraint:**
   $$\sum_{k=0}^{K-1} (p_k + \text{fee}) x_k \le \text{Capital Cap}$$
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
├── solver.py           # SciPy HiGHS LP solver with epigraph & state price extraction
├── backtest.py         # Latency decay, queue haircut simulator & capacity curves
├── feed.py             # Kalshi unauthenticated REST client, parser & ReplayHarness
├── main.py             # Unified CLI runner (replay, live, benchmark, and record modes)
├── run.sh              # One-command all-in-one demo runner (tests + replay + benchmark + live)
├── Makefile            # Quick command targets (make demo, make test, make replay, etc.)
├── .env.example        # Environment configuration template (API URLs, fees, latencies)
├── data/
│   ├── synthetic_replay_sp500.jsonl  # Synthetic fixture: 25 1-minute snapshots (not Kalshi data)
│   └── recorded/                     # Live recordings from --mode record (gitignored)
├── scripts/
│   └── make_synthetic_replay.py   # Regenerates the synthetic fixture
├── tests/
│   ├── test_book.py    # Order book mapping and aggregation tests
│   ├── test_solver.py  # LP constraints, budget capping, state price tests
│   ├── test_backtest.py# Latency decay and capacity curve monotonicity tests
│   ├── test_feed.py    # Kalshi JSON parsing and replay harness tests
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
To run the **entire suite in sequence** (27 unit tests $\to$ synthetic fixture replay $\to$ capacity curve benchmark $\to$ live Kalshi scan):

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

> **Note:** The fixture is hand-built; it was not captured from Kalshi. It has two built-in arbitrage windows (snapshots 5–8, where the basket of YES asks sums to $0.91, and 15–18, where it sums to $0.94; every other snapshot sums to $1.04). Its P&L therefore tests the code and is not evidence of a tradable edge. Regenerate it with `python3 scripts/make_synthetic_replay.py data/synthetic_replay_sp500.jsonl`.

**Sample Output:**
```text
============================================================================
  SYNTHETIC FIXTURE REPLAY - EXECUTION REPORT
============================================================================
  Dataset:                 data/synthetic_replay_sp500.jsonl
  Snapshots Processed:     25
  Incomplete Skipped:      0
  Opportunities Detected:  8
  Trades Executed:         8
  Execution Fill Rate:     68.04% (Avg Latency Survival)
  Total Capital Deployed:  $867.20
  Cumulative Net PnL:      $51.34
  Average Realized AROC:   21.11x (Annualized)
----------------------------------------------------------------------------
  Timestamp            |   Deployed |     Payout |    Net PnL |     AROC
  --------------------------------------------------------------------
  2024-10-30 15:05:00  | $   119.03 | $   127.57 | $     8.55 |   26.21x
  2024-10-30 15:06:00  | $   119.03 | $   127.57 | $     8.55 |   26.21x
  2024-10-30 15:07:00  | $   119.03 | $   127.57 | $     8.55 |   26.21x
  ...
============================================================================
```

#### B. Run Live Kalshi Scanner
Pulls live mutually exclusive events directly from Kalshi's public exchange API:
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
The books in a snapshot are fetched one after another, not atomically; each market saves its own `fetched_at`, and the summary prints the widest first-to-last fetch gap. A book that still fails after 3 retries (with backoff, including on HTTP 429) is saved as `orderbook: null` with its error, and the snapshot is marked `complete: false`. Replaying a recording skips and counts incomplete snapshots:
```bash
python3 main.py --mode replay --dataset data/recorded/KXHIGHNY-26DEC22_2026-12-23.jsonl
```
Replay headings come from each snapshot's `source` key: `SYNTHETIC FIXTURE` (`"synthetic"`), `KALSHI RECORDING` (`"kalshi_live"`), or `UNKNOWN SOURCE` (missing, mixed or other).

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
    $    25.00 | $    25.00 | $     2.32 |    16.95x |         16.95x
    $    50.00 | $    50.00 | $     4.64 |    16.95x |         16.95x
    $    75.00 | $    75.00 | $     6.74 |    16.40x |         15.30x
    $   100.00 | $   100.00 | $     7.92 |    14.45x |          8.60x
    $   150.00 | $   144.16 | $     8.93 |    11.31x |          4.18x
    $   250.00 | $   144.16 | $     8.93 |    11.31x |          0.00x
```

---

## Running Automated Tests

Run the full suite using Python's built-in `unittest` runner, `pytest`, or `make test`:

```bash
python3 -m unittest discover -s tests -p "test_*.py" -v
# or: make test
```

All 27 unit tests verify:
* Direct vs. synthetic contract mapping ($1.00 - p$).
* Price-level depth aggregation.
* LP optimization, budget capping, and missing-outcome rejection.
* Latency decay mathematical properties.
* Kalshi JSON order book parsing and replay harness execution.
* Recorder append, retry/backoff, permanent-failure handling and start-to-start timing (mocked client).
* Replay skipping of incomplete snapshots and source-based replay headings.

---

## License
MIT License. Free for academic research, educational use, and portfolio inspection.


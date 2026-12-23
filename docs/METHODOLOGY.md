# Methodology

How the engine decides what a basket is, what it costs, how big it is, what can go wrong
when it is executed, and how replay keeps score. The [README](../README.md) has the overview.

Contents: [1. Baskets](#1-baskets) · [2. Coverage](#2-coverage) · [3. Fees and rounding](#3-fees-and-rounding) ·
[4. Sizing: the LP](#4-sizing-the-lp) · [5. Leg risk](#5-leg-risk) · [6. Replay accounting](#6-replay-accounting) ·
[7. Live scanner](#7-live-scanner) · [8. Recording format](#8-recording-format)

---

## 1. Baskets

On Kalshi every resting order is a bid. A NO bid at $p$ is a YES ask at $1 - p$, and a YES bid
at $p$ is a NO ask at $1 - p$ (`book.py`, `feed.parse_kalshi_orderbook`). YES asks and NO asks
are kept apart, and resting bids are kept as well, for unwinding (section 5).

**YES basket.** Buy $N_m$ YES contracts on each of the $M$ outcomes. If exactly one outcome
resolves YES, it pays $\min_m N_m$. That needs the outcomes to be **exhaustive** as well as
mutually exclusive (section 2).

**NO basket.** Buy $N_m \ge 0$ NO contracts on each outcome, with $T = \sum_m N_m$. If at most
one outcome resolves YES, it pays

$$\text{payout} = \begin{cases} T - N_s & \text{if outcome } s \text{ resolves YES} \\ T & \text{if none does} \end{cases}
\qquad\Rightarrow\qquad \text{guaranteed payout} = T - \max_m N_m$$

One NO on each of $k \ge 2$ outcomes pays at least $k - 1$. Outcomes without bids hold $N_m = 0$.
The worst case is exactly one YES; a result with no YES pays more. So the NO basket doesn't need
exhaustiveness. It needs *at most one* YES: `mutually_exclusive` must be true, and coverage must
not have found an `overlap`. It is evaluated for `verified`, `assumed`, `gap` and `unverified`
events, and labelled `NO basket: relies on at most one YES`.

Caveats for both baskets:
- **Capital is counted in full.** Kalshi's optional collateral return can release collateral on
  mutually exclusive positions, but it is off by default for new users and isn't modelled.
- **Exceptional settlement can break the payout.** For example, `KXHIGHNY`'s rules say that if no
  data is available, every market resolves to the last fair price set by Kalshi. Then neither
  basket pays its formula, and even a `verified` event is not risk-free.

## 2. Coverage

Kalshi's `mutually_exclusive` flag means *at most* one market resolves YES, not that one will.
"Who will the next Pope be?" with 7 candidate markets is mutually exclusive, but if anyone else is
chosen every market resolves NO and a basket of all 7 YES contracts pays $0. `coverage.py` gives
each event a status:

| Status | Meaning |
|---|---|
| `verified` | `mutually_exclusive` is true, and either the numeric strikes tile the whole line on the series' step with basis `rules`, or the event is allowlisted with exactly its current market tickers. |
| `assumed` | As `verified`, but the step's basis is `history`. Results are labelled CONDITIONAL. |
| `gap` | Numeric strikes on a known step leave a value uncovered, including a missing open lower or upper end. |
| `overlap` | Numeric strikes on a known step cover a value twice. |
| `unverified` | Anything else: `mutually_exclusive` false or missing, an unknown step or basis, custom, functional, structured or missing strike types, strikes off the grid, or an allowlist entry whose markets differ. |

Strikes are inclusive on a grid of `step`, using `Decimal`: `less` covers up to cap − step,
`less_or_equal` up to cap, `between` floor to cap, `greater` from floor + step, `greater_or_equal`
from floor. There must be exactly one open lower end and one open upper end, and each bracket must
start one step after the previous one ends.

The step comes from a per-series table and is never inferred from the strikes. Each entry has a basis:

| Basis | Meaning | Status when the brackets tile |
|---|---|---|
| `rules` | The contract rules state the step. `KXINX`: 0.0001 ("consecutive increments of 0.0001", "between" inclusive). | `verified` |
| `history` | Inferred from past settlements: evidence, not a rule. `KXHIGHNY`: 1. Its rules use "the full precision reported by the Source Agency" (The Weather Company). All 130 settled events from 2026-08-14 to 2026-12-21 settled on a whole degree with exactly one YES market (checked 2026-12-22). | `assumed` |
| unknown | Not in the table, or a saved step whose basis can't be established. | `unverified` |

`data/coverage_allowlist.json` (shipped empty) holds hand-checked events: event ticker, the exact
set of market tickers, a reason and a rules URL. The YES basket is solved only for `verified` and
`assumed` events. The FOMC benchmark's in-code book is exhaustive by construction (a cut of
50 bps or more, a 25 bps cut, or a pause/hike).

## 3. Fees and rounding

Kalshi's fee schedule (effective July 7, 2026) charges a taker

$$\text{fee}(P) = M \cdot 0.07 \cdot P\,(1 - P) \quad \text{per contract}$$

where $P$ is the YES price and $M$ the fee multiplier. A NO fill at $1 - P$ pays the same fee. The
fee peaks at $0.0175 at $P = 0.50$. All quadratic fee types (`quadratic`,
`quadratic_with_maker_fees`, `quadratic_with_combo_maker_fees`) charge a taker this. `flat` and
unknown types are not modelled: live skips the event and replay skips and counts the snapshot.

**Fee settings.** `fee_type` and `fee_multiplier` come from `GET /series/<ticker>`. Event overrides
`fee_type_override` and `fee_multiplier_override` on `GET /events/<ticker>` replace them; a null
override uses the series value. A missing type is assumed quadratic and a missing multiplier 1.0,
and the output says so.

**Rounding** ([docs.kalshi.com/getting_started/fee_rounding](https://docs.kalshi.com/getting_started/fee_rounding)).
The LP uses the unrounded fee. After solving, each outcome is one order across its price levels:

$$\text{fill fee} = \lceil M \cdot 0.07 \cdot C \cdot P(1-P) \rceil_{\$0.000001}, \qquad
\text{order outlay} = \Big\lceil \textstyle\sum (C \cdot P + \text{fill fee}) \Big\rceil_{\text{balance precision}}$$

Total cost is the sum of order outlays. Balance precision is $0.01 (non-direct members) by default.
This approximates Kalshi's per-fill rounding with per-order rebates. Profit and the hurdle are then
rechecked, and a trade that fails either is rejected. Cost may exceed the budget by at most one
balance-precision step per outcome.

## 4. Sizing: the LP

`solver.py` solves both baskets with one linear program (SciPy HiGHS). With $x_k$ the contracts
taken at level $k$ (effective price $p_k + \text{fee}(p_k)$, depth $q_k$) and $t$ the guaranteed payout:

$$\max_{x,\,t}\; t - \text{Cost}, \qquad \text{Cost} = \sum_k (p_k + \text{fee}(p_k))\, x_k$$

subject to
1. **Payout floors.** YES: $t \le N_m$ for every outcome. NO: $t \le T - N_s$ for every $s$, and $t \le T$.
2. **Hurdle.** $(1 + r\tau)\,\text{Cost} \le t$, with $r$ = 15% a year (simple, not compounded) and
   $\tau$ = days to settlement / 365.
3. **Budget** (optional). $\text{Cost} \le$ capital cap.
4. **Depth.** $0 \le x_k \le q_k$, $t \ge 0$.

Here $N_m = \sum_{k \in m} x_k$ and $T = \sum_m N_m$.

**The LP is a convenient general form, not a necessity.** The YES basket can be solved by taking
the cheapest depth first: buy complete sets in order of their effective cost, and stop when the
next set costs $1 or more, or when the hurdle or budget binds. `test_cheapest_depth_first_matches_lp`
checks that this gives the LP's profit on 200 random books. The NO basket reduces the same way:
fix the largest position $n$, let each outcome buy its cheapest NO depth up to $n$ contracts while a
contract costs under $1, then search over $n$. The LP handles both baskets, the hurdle and the
budget in one place.

**Marginal values.** `marginal_values` are the absolute duals of the payout floors: the LP's
marginal value of one more dollar of payout in each outcome (for the NO basket, each "$s$ resolves
YES", then "none"). Stationarity on $t$ gives $\sum |\lambda| = 1 + |\mu|$, with $\mu$ the hurdle
dual, so they sum to 1 by construction when the hurdle isn't binding. They aren't unique at a
degenerate solution, and they aren't probabilities.

**Capacity curve** (`backtest.generate_capacity_curve`, benchmark section 5). Planned profit and
AROC at increasing budget caps, assuming every leg fills. Order rounding adds small wiggles to the
marginal AROC column, and deployed can exceed the cap by up to $0.01 per outcome.

## 5. Leg risk

A basket is one order (leg) per outcome, all sent together. Its planned profit is earned only if
every leg fills; a partial fill leaves an unhedged position. `legrisk.py` turns each planned basket
into a P&L distribution. **Every parameter is an assumption, not a measurement.** Each has a CLI
option (default in brackets).

- **Sizing.** Solve on displayed depth × queue haircut $\kappa$ (`--queue-haircut`, 0.75). Latency
  doesn't shrink size.
- **Fill probability.** Each leg fills with $p = 0.5^{\text{latency}/t_{1/2}}$ (`--latency-ms` 25,
  `--half-life-ms` 45, so $p = 0.680395$), completely or not at all.
- **Correlation.** With probability $\rho$ (`--leg-correlation`, 0) one draw decides every leg;
  otherwise each leg draws independently. Each leg's chance stays $p$.
- **A fill pattern's P&L.** All legs fill: planned profit. None: 0. Otherwise the better of:
  - **hold:** the filled legs' worst-case payout minus their outlays;
  - **unwind:** sell the filled legs into the same snapshot's bids (YES into YES bids, NO into NO
    bids), best first. Usable depth per level is displayed × $\kappa$. The sale price is
    bid − `--unwind-slippage` ($0.01), floored at 0. The fee per level at the sale price is rounded
    up to $0.000001, and proceeds per leg rounded down to $0.01.

  Contracts beyond that depth are **unsold, marked** at best bid − slippage less fee, or 0 with no
  bid. The worst case is also reported with them worth 0.
- **Distribution.** Up to 12 legs, every fill pattern is enumerated exactly. Above that, Monte Carlo
  runs with a fixed seed (10,000 paths). Reported: expected P&L, chance of loss, chance all legs
  fill, 5th/50th/95th percentiles, worst case, and **break-even $p$**, the lowest $p$ above which
  expected P&L at $\rho = 0$ stays ≥ 0 (or "none").

**Results at the defaults:**

| Basket | Planned (all legs fill) | Expected ρ = 0 | ρ = 0.5 | ρ = 1 | P(loss) ρ = 0 | Break-even p |
|---|---|---|---|---|---|---|
| Synthetic 15:05 ($180.06) | $7.44 | -$6.65 | -$0.79 | $5.06 | 0.652 | 0.876 |
| Synthetic 15:15 ($132.70) | $2.30 | -$6.87 | -$2.65 | $1.56 | 0.652 | 0.949 |
| FOMC benchmark, no cap ($179.50) | $8.00 | -$10.17 | -$2.37 | $5.44 | 0.652 | 0.902 |
| Synthetic replay session | $9.74 | -$13.52 | -$3.45 | $6.63 | 0.816 (simulated) | – |

With independent legs a three-leg basket fills completely only $p^3 = 31.5\%$ of the time. Every
partial fill of these YES baskets loses money, because unwinding pays the spread, slippage and fees
twice. So expected P&L is negative unless $p$ is near 0.9. At $\rho = 1$ expected P&L is just
$p \times$ planned. A NO basket can do better on partial fills, because two filled NO legs can still pay.

**Limits.**
- Exit prices come from the same snapshot, so the book can't move between entry and exit.
- There are no partial fills.
- A missed leg is never chased at a worse price.
- Trades are independent of each other.
- Latency, half-life, haircut, correlation and slippage are all assumed.

## 6. Replay accounting

`ReplayHarness` (`feed.py`) evaluates both baskets on every usable snapshot.
- **Basket rules.** The YES basket runs where coverage is `verified` or `assumed`; the NO basket
  where it's allowed (section 1).
- **Skipped snapshots.** Incomplete ones, unsupported fee types, malformed lines and snapshots at or
  after close are skipped and counted. The coverage counters describe YES-basket eligibility only.
- **Network.** Replay never calls the network.

**Time to close.** A snapshot's `days_to_expiry` = (the latest `expected_expiration_time`, else
`close_time`, among its markets − timestamp) / 86400. `expected_expiration_time` is preferred
because capital is locked until settlement. If no market has either (as in the synthetic fixture),
the config value is used and the report says `days to expiry: assumed X`.

**No liquidity is bought twice.** Used depth is tracked per (market ticker, basket, price).
- **Before each solve:** `used = min(used, displayed)`, a level no longer displayed resets to 0, and
  only `displayed − used` is offered. So an unchanged book offers nothing new.
- **After a trade:** planned contracts / $\kappa$ are marked used, because the haircut treats the
  rest of that depth as taken by others.
- State follows the plan, not random fills. A snapshot skipped for a basket leaves its state alone.

**One capital limit.** `--capital` (default $500) is shared by the whole session, YES first, then
NO. The full planned cost stays locked until the replay ends, whether or not the legs fill.

**Reporting.** Three counts are kept apart:
- *Opportunity snapshots:* a profitable solve on the full displayed book with the haircut, ignoring
  used depth and the cap.
- *Episodes:* runs of consecutive opportunity snapshots, per basket. A skipped snapshot doesn't end one.
- *Trades:* what the session planned to buy.

Each trade shows its planned profit (all legs fill) and planned return next to expected P&L,
P(loss), worst case and break-even $p$. Trades with negative expected P&L are flagged, not skipped.
- **Session distribution.** The summary gives it at $\rho$ = 0, 0.5 and 1, treating trades as
  independent, with simulated percentiles (fixed seed).
- **Separate sets.** YES-verified, YES-assumed and NO results are reported separately, each with
  its best top-of-book edge.
  - The YES edge is $1 - \sum(\text{ask} + \text{fee})$, defined when every outcome has an ask.
  - The NO edge is $\sum(b - \text{fee}) - 1$ over outcomes whose best YES bid $b$ exceeds its fee,
    defined when at least two do.
- **Not annualised.** Replay results are not annualised.

The heading comes from each snapshot's `source`: `SYNTHETIC FIXTURE` (`"synthetic"`),
`KALSHI RECORDING` (`"kalshi_live"`) or `UNKNOWN SOURCE` (missing, mixed or other).

## 7. Live scanner

`--mode live` reads up to `--limit` mutually exclusive events (following the API cursor for at most
20 pages), or one event with `--event`.
- **Per event:** it prints fee settings and coverage status, uses the real time to settlement, and
  plans each allowed basket on haircut depth with the same assumptions as replay.
- **Capital:** `--capital` applies per event, YES first, then NO.
- **Results:** labelled `PLANNED EDGE (if every leg fills)`, plus `CONDITIONAL` or the NO-basket
  label where they apply, with expected P&L at ρ = 0, 0.5 and 1, P(loss) and break-even $p$.
  Negative expected P&L is flagged.
- **Failures:** a failed book fetch (after 2 retries) skips the event.
- **Orders:** it never places any.

## 8. Recording format

`--mode record` appends one JSON line per snapshot to
`data/recorded/<event_ticker>_<UTC date>.jsonl` (or `--output`). Intervals are measured start to
start; a slow snapshot re-anchors the schedule instead of bursting to catch up.
- **Fetching.** Books are fetched one after another, not atomically. Each book is retried 3 times
  with backoff, including on HTTP 429 (Retry-After honoured, capped at 30 s).
- **Failures.** A book that still fails is saved as `orderbook: null` with its error, and the
  snapshot is marked `complete: false`. One failure never stops the recording.
- **Cut-off lines.** If the file doesn't end in a newline (a cut-off line), one is added before appending.
- **Fees.** The series fees are fetched once at the start. Event overrides are re-read on every
  snapshot, so a change to the series' own fees during a recording is not picked up.

Per snapshot: `timestamp`, `started_at`, `ended_at`, `source` (`"kalshi_live"`), `event_ticker`,
`series_ticker`, `event_title`, `mutually_exclusive`, `strike_step`, `strike_step_basis`,
`fee_type`, `fee_multiplier`, `fee_source` (`event_override`, `series` or `unavailable`),
`fee_error`, `complete`, `event_error`, `fetch_spread_sec` and `markets`.

Per market: `ticker`, `subtitle`, `fetched_at`, `close_time`, `expected_expiration_time`,
`strike_type`, `floor_strike`, `cap_strike`, `status`, the raw `orderbook`, `error` and `attempts`.
Missing API fields are saved as null.

In replay, a saved step and basis are used as saved. A saved step with no basis takes the table's
basis if the table's step matches, and is otherwise `unverified`. With no saved step, the table
supplies both. Files without `complete` are treated as complete.

The synthetic fixture (`data/synthetic_replay_sp500.jsonl`, regenerated by
`scripts/make_synthetic_replay.py`) uses the same format with `source: "synthetic"`: 25 1-minute
snapshots of three S&P 500 brackets (below 5800, 5800–5850, above 5850, step 0.01, basis `rules`).
The YES asks sum to $0.91 in snapshots 5–8, $0.94 in 15–18 and $1.04 otherwise.

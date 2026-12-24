# Mutually Exclusive Basket Arbitrage on Kalshi

[![tests](https://github.com/s-ishaan/kalshi_combinatorial_arb/actions/workflows/tests.yml/badge.svg)](https://github.com/s-ishaan/kalshi_combinatorial_arb/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

This is a research tool. It looks for baskets of Kalshi contracts on one mutually exclusive event
whose combined price, after taker fees, is below what the basket is guaranteed to pay. It sizes
each basket against order book depth, models what happens when only some legs fill, and replays
recorded or synthetic order books. It reads Kalshi's public API only and **never places orders**.

## Key finding

On the synthetic fixture, the replay plans two YES-basket trades worth **$9.74 if every leg
fills**. With independent legs it **expects −$13.52**, and loses money 82% of the time. Each leg
fills with an assumed probability of 0.68, so all three fill together only 31% of the time, and
unwinding a partial fill costs more than the edge. The data is synthetic (two arbitrage windows
built in by hand), and every execution input (latency, half-life, queue haircut, leg correlation,
slippage) is assumed, not measured. So this shows the method, not a tradable edge.

| Synthetic replay session | Planned (all legs fill) | Expected ρ = 0 | ρ = 0.5 | ρ = 1 |
|---|---|---|---|---|
| 2 trades, $312.76 locked | $9.74 | −$13.52 | −$3.45 | $6.63 |

ρ is the chance that one draw decides every leg's fill (ρ = 1: all legs fill or none do).

## Live results

One recording of `KXHIGHNY-26DEC23` (New York's high on Dec 23, 2026): 6,166 snapshots over 17.15
hours. **Gaps existed before fees, but never after them.** Edges are top of book, per $1 set:

| Basket | Fees | Best | Median | Positive snapshots | Runs | Longest run |
|---|---|---|---|---|---|---|
| YES | before | +$0.0100 | −$0.0400 | 3 | 1 | 20 s |
| YES | after | −$0.0283 | −$0.0837 | 0 | 0 | – |
| NO | before | +$0.0300 | −$0.0200 | 613 | 15 | 2,500 s |
| NO | after | −$0.0067 | −$0.0604 | 0 | 0 | – |

Limits: this is one event on one day, with a snapshot every 10 seconds (longest gap 98 s) and books
fetched one after another. Whole-degree coverage is assumed from settlement history. The recording
has no fee settings, so the standard taker fee is assumed. It stopped at 3:45 PM ET, before the
market closed. The raw recording isn't in the repo; `scripts/edge_summary.py` made the table from it.

## The two baskets

**YES basket.** Buy one YES on every outcome. If exactly one outcome resolves YES, the basket pays
$1 per set. **Mutually exclusive isn't exhaustive:** Kalshi's `mutually_exclusive` flag means *at
most* one market resolves YES, not that one will. "Who will the next Pope be?" lists 7 candidates;
if anyone else is chosen, all 7 resolve NO and the basket pays $0. So the YES basket is solved only
when `coverage.py` proves the outcomes cover every result:
- **`verified`:** numeric brackets tile the whole line on a step stated in the series rules (e.g.
  `KXINX`), or the event is allowlisted.
- **`assumed`:** the step comes only from settlement history (`KXHIGHNY`, whole degrees). Results
  are labelled CONDITIONAL.
- **Not solved:** `gap`, `overlap` and `unverified` events.

**NO basket.** Buy NO on two or more outcomes. With $N_m$ NO contracts on outcome $m$ and
$T = \sum N_m$, it pays $T - N_s$ if outcome $s$ resolves YES, and $T$ if none does. So it is
guaranteed $T - \max_m N_m$. It needs only *at most one* YES, not exhaustiveness. It is evaluated
whenever `mutually_exclusive` is true and coverage found no overlap.

Neither basket is risk-free. The legs may not all fill (see the key finding). And settlement
outside the normal path can break the payout: for example, all markets resolving at a last fair
price set by Kalshi when no data is available.

The sizing problem is a small linear program (SciPy HiGHS). It's a convenient general form, not a
necessity. The YES basket can be solved by taking the cheapest depth first: buy complete sets in
order of cost until a set costs $1 or the hurdle or budget binds. A test checks that this matches
the LP. The details are in [docs/METHODOLOGY.md](docs/METHODOLOGY.md): coverage, fees, rounding,
the LP, leg risk, replay accounting and the recording format.

## Install

Python 3.10 or newer.

```bash
git clone https://github.com/s-ishaan/kalshi_combinatorial_arb.git
cd kalshi_combinatorial_arb
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests
```

Optionally, `export KALSHI_API_BASE_URL=...` points the client at another API base URL (default
`https://api.elections.kalshi.com/trade-api/v2`). Every other setting is a CLI option.

## Run

```bash
python main.py --mode replay                          # synthetic fixture (offline)
python main.py --mode benchmark                       # synthetic FOMC book and capacity curve (offline)
python main.py --mode live --limit 10                 # scan 10 open mutually exclusive events
python main.py --mode live --event KXINX-26DEC23H1600 # scan one event
python main.py --mode record --event KXHIGHNY-26DEC23 --interval 60   # record until Ctrl-C
python main.py --mode replay --dataset data/recorded/<file>.jsonl     # replay a recording
```

- **Assumptions:** `--latency-ms`, `--half-life-ms`, `--queue-haircut`, `--leg-correlation` and
  `--unwind-slippage` set them for replay, benchmark and live.
- **Capital:** `--capital` is the session limit in replay and the per-event limit in live
  (default 500; 0 means no limit).
- **Shortcuts:** `make test`, `make replay`, `make benchmark` and `make live` do the same, and
  `./run.sh` runs the tests, replay, benchmark and a live scan in turn. Both use `.venv` if it exists.

## Sample output

The end of `python main.py --mode replay`:

```text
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
```

Break-even p is the leg fill probability each trade would need for expected P&L to reach zero
with independent legs.

## Known limitations

- **No evidence of an edge.** The replay fixture is synthetic. The live scans run so far and the
  one [live recording](#live-results) found no positive edge after fees.
- **Assumed execution.** Latency, half-life, queue haircut, leg correlation and unwind slippage are
  not measured.
- **Simple fill model.** Legs fill completely or not at all, missed legs are never chased, and
  unwinding uses the same snapshot's bids (the book can't move in between).
- **Rounding can reject a trade outright.** A trade is rechecked after its cost is rounded up to
  the cent. If the hurdle was binding, the recheck fails and the trade is rejected entirely rather
  than shrunk.
- **Simple hurdle.** It is 15% a year, not compounded, so baskets that settle years out almost
  never clear it.
- **Capital counted in full.** Kalshi's optional collateral return isn't modelled.
- **Coverage gaps.** It is proven only for numeric brackets on a known step, or for allowlisted
  events (the allowlist ships empty). `KXHIGHNY` rests on settlement history, not its rules.
- **Fee changes.** Only the fee settings read at the start of a recording, plus event overrides,
  are used. A series fee change during a recording isn't picked up, and `flat` fee types aren't
  modelled.
- **Sequential book fetches.** Books in a snapshot are fetched one after another, not atomically.
  Large events take one request per market.

## Files

```
main.py            CLI: replay, benchmark, live and record modes
book.py            Order book: YES asks, NO asks (from YES bids) and resting bids
coverage.py        Exhaustiveness check and per-series strike-step table
fees.py            Kalshi taker fee, order rounding, fee-setting resolution
solver.py          LP for the YES and NO baskets, with marginal values
backtest.py        Execution config, sizing on haircut depth, capacity curve
legrisk.py         Leg-risk model: fill patterns, hold vs unwind, P&L distribution
feed.py            Public API client, order book parser, recorder, replay harness
data/synthetic_replay_sp500.jsonl   Synthetic fixture: 25 1-minute snapshots
data/coverage_allowlist.json        Hand-checked exhaustive events (empty)
data/recorded/                      Your recordings (gitignored)
scripts/make_synthetic_replay.py    Regenerates the fixture
scripts/edge_summary.py             Edge before and after fees in a recording
docs/METHODOLOGY.md                 How everything above works
tests/             Unit tests (no network)
Makefile, run.sh   Shortcuts
```

MIT licensed. See [LICENSE](LICENSE).

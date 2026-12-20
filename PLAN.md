# Plan

How the system described in [ARCHITECTURE.md](ARCHITECTURE.md) gets built, in an order where each step is useful on its own.

Status as of 2026-12-20: nothing is built. Step 1 has not started. Revised the same day after a second design review.

## Goal

Grow registered retirement savings (RRSP and TFSA) to the point where retirement income is not a worry. Most of the money stays in long-term holdings that need little management. A smaller portion is traded short-term, and the split shifts with market regime according to a tested rule.

## Build order

The system is built in the opposite order from how the pipeline runs. The research engine and the evaluator come first, one strategy goes through all four roles by hand second, and the agents are automated third.

The reason: a signal finder is cheap to build and will produce hundreds of candidates. Whether the system makes or loses money depends on whether the evaluator can tell a real edge from an overfit one. If the data handling or the simulator is wrong, capable agents only produce convincing false results faster.

Steps 1 to 3 are the first working prototype.

## Scope of the prototype

- 15 to 25 liquid US-listed ETFs across equities, sectors, bonds, gold, commodities and cash equivalents.
- Daily bars, long positions only, orders placed by hand.
- Data from Massive, plus macro series from FRED.

This scope is permitted in both account types, avoids most data-quality problems, and is enough to test the regime rule. Options, single stocks and ORATS data are listed under later extensions.

## Step 1: Foundations

Build:

- **Tool audit.** History depth, rate limits and local-storage terms for the Massive plans. A shorter check of ORATS, AI Edge and OQuants for whether a program can drive them.
- **ETF list.** Chosen from funds that were already liquid at the start of the sample.
- **Data stores.** One ingestion job writing two separate stores: the research store ending 2024-12-31, and the full store.
- **Research engine, first version.** The restricted runner for submitted code, `list_universe`, `test_signal` with the standard measurements, the automatic look-ahead test, and the trial log.
- **Scratch environment** with a synthetic dataset for debugging functions.
- **Constraints file.** Permitted instruments, cost and slippage assumptions, execution rules and the trades-per-week cap.
- **Benchmark.** Returns, drawdowns and costs of simple low-cost index allocations.

What it delivers: the return of the "do nothing clever" portfolio, which every strategy must beat after costs, and a way to test any single signal honestly.

Done when:

- A capped run cannot reach any row dated after 2024-12-31, shown by a test, and the research store contains none.
- The same call made twice returns identical results.
- The look-ahead test rejects planted examples: a signal that uses the next day's close, and one that standardizes using the whole sample.
- The benchmark report exists.
- The audit has answered how many years of daily ETF history are available.

## Step 2: Evaluator

Build:

- **Strategy spec format.** A structured file covering universe, signals, entry, exit, sizing, rebalancing and parameters.
- **Two simulators.** The fast one for the developer's walk-forward testing and the bar-by-bar one for the evaluator's audit, each checked against hand-worked examples and against the other.
- **The gates** in the order given in the architecture: account fit, audit, stress, trial adjustment, holdout.
- **Calibration.** Three kinds of test input:
  - strategies built on random signals, which should be rejected;
  - well-documented textbook effects, which should give results close to the published ones;
  - strategies with planted flaws (future data, over-tuned parameters, ignored costs), which should be caught.
- **Frozen thresholds** and the evaluation report format.

What it delivers: a judge that can be used on any strategy idea from any source, including ideas that never came from this system.

Done when:

- The two simulators agree on every hand-worked example and on the calibration strategies.
- The share of random-signal strategies that pass matches the false-positive rate the thresholds were set for.
- Every planted flaw is caught.
- The holdout gate cannot be called for a strategy that has not passed the earlier gates, shown by a test.
- Thresholds are written down and under version control.

## Step 3: One strategy by hand

Do:

- **First strategy: the regime rule.** A rule that shifts between the long-term holdings and a defensive position. It is the decision already being made informally, so testing it has immediate use.
- **Second strategy:** a trend or volatility-based signal on the ETF list, using the VIX series from FRED.
- Play each role in a separate session with only that role's tools.
- The owner reviews every handoff and acts as investment manager, deciding from the portfolio report.

What it delivers: a tested answer on the regime rule, proven formats for the signal card, strategy spec, evaluation report and portfolio report, and a first honest look at how hard it is to pass the evaluator.

Done when:

- At least one strategy has gone through all four roles and ended either in a paper-trading allocation or a documented rejection. A rejection is a valid result.
- The four formats are fixed as version 1.
- The tool-request path has been used at least once from request to approved tool.

## Step 4: Automate

Build:

- **Role definitions.** Each role as an agent with its own instructions and its own set of tools.
- **Assignment queue.** Issues one assignment per run, varying territory, starting material and method.
- **Index and coverage map.** Generated from the ledger so new runs avoid repeats and assignments go where coverage is thin.
- **Tool-request queue** with free-text requests and owner approval.
- **Web research tool** that records source and publication date.
- **Scheduled runs.** Start with two or three signal finder runs a day. Raise the number only when the evaluation and review queues stay empty.

What it delivers: the loop runs unattended, and the ledger grows with every run.

Done when:

- A week of unattended runs has completed with every output traceable to its assignment, instruction version and logged calls.
- The log shows no access beyond a role's date cap.
- The review queue is not growing.

## Step 5: Forward test

Build:

- **Paper trading tracker** that records what each passed strategy would have done from the day its spec was fixed.
- **Trade list** in the portfolio report, for the owner to place.
- **Pine Script export** for passed strategies that fit on one chart, so they can be inspected in TradingView and raise alerts.
- **Rules written before the first paper trade:** how long a strategy stays on paper, what moves it to small live size, what increases its size, what retires it.
- **Ceiling on the trading portion**, set before any live capital and before looking at an attractive backtest.

What it delivers: a real track record, which is the only clean test of any strategy.

Done when: criteria are written as part of this step, before paper trading begins.

## Later extensions

In rough order, each added only after the step before it is working:

1. ORATS volatility data as signal inputs for the ETF strategies.
2. Option strategies the accounts permit: covered calls, long puts, cash-secured puts.
3. Single stocks, with delisted names included and fundamentals as originally reported.
4. The investment manager as an agent, with regime-dependent weights and account placement.
5. AI Edge and OQuants as additional checks on parameter stability and options results.

## What builds value over time

- **The ledger.** Every signal and trial, including why each failure failed, so nothing is rediscovered and the pass bar stays honest.
- **The evaluator.** Reusable on any idea, and more trustworthy as its verdicts are compared with forward results.
- **Forward records.** They accumulate only with time, so starting them early matters.
- **The coverage map.** Shows which kinds of assignment produce survivors.

## Needed from the owner

Before step 1:

1. A Massive API key in a local `.env` file that is excluded from version control.
2. Confirmation that USD accounts are enabled for the RRSP and TFSA at Wealthsimple.

Before step 3:

3. Decisions on the open items in the architecture: signal finder date cap, scratch network access, source recording, trial counting for free-form results, submissions per signal.

Before step 5:

4. Confirmation from an accountant on frequent trading in a TFSA and on account placement.
5. The ceiling on the trading portion.

## Expectations

Most candidates will fail evaluation, and some that pass will fail in forward testing. Most of the retirement outcome will come from the long-term holdings and the savings rate. The trading portion is worth building only if it is held to a higher standard than those holdings, which is the purpose of this ordering.

# Plan

How the system described in [ARCHITECTURE.md](ARCHITECTURE.md) gets built, in an order where each step is useful on its own.

Status as of 2026-12-20: nothing is built. Step 1 has not started.

## Goal

Grow registered retirement savings (RRSP and TFSA) to the point where retirement income is not a worry. Most of the money stays in long-term holdings that need little management. A smaller portion is traded short-term, and the split shifts with market regime according to a tested rule.

## Build order

The system is built in the opposite order from how the pipeline runs. The data layer and the evaluator come first, one strategy goes through all four roles by hand second, and the agents are automated third.

The reason: a signal finder is cheap to build and will produce hundreds of candidates. Whether the system makes or loses money depends on whether the evaluator can tell a real edge from an overfit one. Automating idea generation before the evaluator is trusted produces a large supply of convincing false positives.

Steps 1 to 3 are the first working prototype.

## Step 1: Foundations

Build:

- **Tool audit.** For Massive, ORATS, Macrotrends, TradingView, AI Edge and OQuants: whether the current plan has an API, how much history it includes, rate limits, and whether data may be stored locally.
- **Data service, first version.** Local snapshot, the first set of data functions, a date cap per role, and a log of every call.
- **Sandbox.** A Python environment for agent runs that can reach the data service and nothing else.
- **Account constraints file.** What the accounts permit: instruments, option strategies, currency handling.
- **Benchmark.** Returns, drawdowns and costs of a simple low-cost index allocation.

What it delivers: the return of the "do nothing clever" portfolio, which every strategy must beat after costs.

Done when:

- A run with a capped role cannot retrieve any row dated after 2024-12-31, shown by a test.
- The same data call made twice returns identical results.
- The benchmark report exists.
- The audit has answered, for each tool, whether agents can use it directly or only through the owner.

## Step 2: Evaluator

Build:

- **The fixed checks** listed in the architecture: clean rebuild, holdout, costs, resampling, parameter stability, trial adjustment, benchmark comparison, account fit.
- **Calibration.** Three kinds of test input:
  - strategies built on random signals, which should be rejected;
  - well-documented textbook effects, which should give results close to the published ones;
  - strategies with planted flaws (future data, over-tuned parameters, ignored costs), which should be caught.
- **Frozen thresholds** and the evaluation report format.

What it delivers: a judge that can be used on any strategy idea from any source, including ideas that never came from this system.

Done when:

- The share of random-signal strategies that pass matches the false-positive rate the thresholds were set for.
- Every planted flaw is caught.
- Thresholds are written down and under version control.

## Step 3: One strategy by hand

Do:

- Take two well-known signal families through all four roles: trend following on index funds, and implied versus realized volatility.
- Play each role in a separate session with only that role's access.
- The owner reviews every handoff.

What it delivers: proven formats for the signal card, strategy spec, evaluation report and allocation memo, and a first honest look at how hard it is to pass the evaluator.

Done when:

- At least one strategy has gone through all four roles and ended either in a paper-trading allocation or a documented rejection. A rejection is a valid result.
- The four formats are fixed as version 1.
- The tool-request path has been used at least once from request to approved function.

## Step 4: Automate

Build:

- **Role definitions.** Each role as an agent with its own instructions, tools and data permissions.
- **Assignment queue.** Issues one assignment per run, varying territory, starting material and method.
- **Index and coverage map.** Generated from the ledger so new runs avoid repeats and assignments go where coverage is thin.
- **Tool-request queue** with free-text requests and owner approval.
- **Web research tool** that records source and publication date.
- **Scheduled runs.** Start with two or three signal finder runs a day. Raise the number only when the evaluation and review queues stay empty.

What it delivers: the loop runs unattended, and the ledger grows with every run.

Done when:

- A week of unattended runs has completed with every output traceable to its assignment, instruction version and data calls.
- The call log shows no request beyond a role's date cap.
- The review queue is not growing.

## Step 5: Forward test

Build:

- **Paper trading tracker** that records what each passed strategy would have done from the day its spec was fixed.
- **Trade list generation** by the investment manager, for the owner to place.
- **Rules written before the first paper trade:** how long a strategy stays on paper, what moves it to small live size, what increases its size, what retires it.
- **Ceiling on the trading portion**, set before any live capital and before looking at an attractive backtest.

What it delivers: a real track record, which is the only clean test of any strategy.

Done when: criteria are written as part of this step, before paper trading begins.

## What builds value over time

- **The ledger.** Every signal and trial, including failures, so nothing is rediscovered and the pass bar stays honest.
- **The evaluator.** Reusable on any idea, and more trustworthy as its verdicts are compared with forward results.
- **Forward records.** They accumulate only with time, so starting them early matters.
- **The coverage map.** Shows which kinds of assignment produce survivors.

## Needed from the owner

Before step 1:

1. Massive and ORATS API keys in a local `.env` file that is excluded from version control.
2. A check of the options settings in the Wealthsimple accounts, to see which strategies are actually permitted.

Before step 4:

3. Decisions on the open items in the architecture: signal finder date cap, sandbox network access, source recording, submissions per signal.

Before step 5:

4. Confirmation from an accountant on frequent trading in a TFSA.
5. The ceiling on the trading portion.

## Expectations

Most candidates will fail evaluation, and some that pass will fail in forward testing. Most of the retirement outcome will come from the long-term holdings and the savings rate. The trading portion is worth building only if it is held to a higher standard than those holdings, which is the purpose of this ordering.

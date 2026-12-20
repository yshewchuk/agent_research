# Proof of concept

The smallest build that runs the whole idea once, end to end, with the important controls real. It is a narrow slice of steps 1 to 3 in [PLAN.md](PLAN.md); the design it follows is in [ARCHITECTURE.md](ARCHITECTURE.md).

Status as of 2026-12-20: not started. Credentials and data access have been checked.

## What it has to show

One assignment goes from a signal finder to a strategy developer to a strategy evaluator, each a separate agent limited to its own tools, and ends in a verdict the owner can trace back to every test that produced it.

It answers three questions:

1. Can agents do useful research when they submit code and only get measurements back?
2. Do the controls hold: the date cap, the look-ahead test, the trial count, the single holdout run?
3. Can the evaluator tell a real effect from a random one on this data?

It does not show whether the system makes money. Only forward results can show that.

## What was checked on 2026-12-20

- The Massive key works for daily bars, reference data and whole-market daily bars through the API. The bulk-file credentials were not tested.
- The earliest daily bar returned is 2016-12-22 and the latest is 2026-12-18. The window is a rolling ten years.
- The ten ETFs with the highest average daily dollar volume across all 252 trading days of 2019, leaving out leveraged and inverse funds, are SPY, QQQ, IWM, EEM, HYG, EFA, XLF, GDX, TLT and LQD. GLD was eleventh.
- FRED could not be reached without an API key from this machine. The proof of concept does not use it.

## Scope

In:

- **Universe:** the ten ETFs above, plus BIL as the source of the interest rate on idle cash. BIL is not traded. The control run adds GLD, SLV and a volatility-futures fund.
- **Data:** daily bars, splits and dividends from Massive.
- **Development data:** 2016-12-22 to 2024-12-31, about eight years.
- **Holdout:** 2025-01-01 to the latest bar, about two years.
- **Track:** fast strategies only.
- **Trading rules:** long positions and cash, signals after the close, fills at the next open, at most 20 orders a week (ten round trips).

Left for later, all described in the architecture:

- Slow strategies, the 2020 cap and the other-markets test.
- TradingView, ORATS and AI Edge as evaluation backends.
- The second simulator. The proof of concept has one, checked against hand-worked examples.
- The research director. The owner gives the one assignment.
- Macro data, options and single stocks.
- Paper trading and Pine Script export.

## The assignment

> What, among these funds, predicts how volatile SPY will be over the next 5 to 20 trading days? If any prediction holds up, does adjusting SPY exposure with it beat simple volatility targeting after costs?

The assignment names no candidate relationships, so the finder has to propose its own. It is only the first assignment. The full system varies horizon, territory and method, and is not limited to relationships between assets.

It suits a first run because volatility is easier to predict than direction, weekly exposure changes give about 100 decisions in the holdout, and there is a simple baseline to beat.

A verdict of "rejected" or "insufficient evidence" is a successful proof of concept, as long as the verdict is well supported.

## Control run

Before the real assignment, the same pipeline runs once on disguised data where the right answers are known. It runs in a separate calibration instance, so nothing from it enters the real stores or ledger.

The disguise:

- Three funds are added: gold (GLD), silver (SLV) and a fund that tracks volatility futures (VIXY is the candidate, to be confirmed).
- Silver is given a made-up name, "Raw Materials ETF", and other funds are renamed too so that it does not stand out.
- **(proposed)** Every fund is renamed, each fund's prices are multiplied by a hidden constant, and calendar dates are replaced by day numbers. Otherwise an agent can recognise a fund from one remembered price, or a period from one remembered crash. Agents are told the data is disguised.

What should happen:

| Known relationship | Kind | Expected result |
|---|---|---|
| Gold and silver move together | Same-day movement, not a forecast | The finder reports that the two are closely related. A strategy claiming an edge from it is rejected |
| A fund's recent volatility predicts its near-future volatility | Forecast | Registered as a signal |
| The volatility-futures fund leads SPY's volatility **(proposed)** | Forecast | Registered as a signal |
| A made-up fund with a built-in relationship of chosen strength **(proposed)** | Forecast of known strength | Detected above some strength and missed below it |

The gold and silver case is there because a strong, real relationship is not the same as an edge. Gold today says little about silver tomorrow, so it tests that the evaluator is not fooled.

## Milestones

Each ends with something the owner can run and review.

### 1. Data

- A setup command that creates an instance directory outside the repository from templates, and a check that refuses commits containing data, ledger or credential files.
- A README with the setup steps someone else would follow.
- Download daily bars, splits and dividends for the eleven funds, and keep the raw files in the instance.
- Download whole-market daily bars for every trading day since 2016-12-22 and keep them, so history is preserved before it rolls out of the window. The terms were read on 2026-12-20; the architecture has the result.
- A command that deletes an instance's data stores, for when a subscription ends.
- Build two stores in separate directories: one ending 2024-12-31 and the full one.
- An option to build a disguised store for the control run, with the name mapping kept in the calibration instance and never shown to agents.
- Run quality checks: missing days, price jumps without a split, dividends that do not match.

Done when:

- Following the README on a clean clone produces a working empty instance.
- The repository check refuses a staged data file, shown by a test.
- The capped store contains no row after 2024-12-31.
- Building the stores twice gives identical files.
- A quality report exists and every flagged item is explained.

### 2. Research engine

- A runner that executes submitted Python functions as an unprivileged system user, with read access to one store only, no network, and limits on time and memory.
- `list_universe`, `test_signal`, `register_signal` and `search_ledger`.
- The look-ahead test and the check for fixed dates.
- The standard signal measurements.
- The trial log, counting one trial per call plus one per free-form value, with at most 20 values.

Done when:

- A function run under the capped role cannot open the full store, shown by a test.
- Three planted signals are rejected: one using the next day's close, one standardizing over the whole sample, one naming a calendar date.
- A sound signal passes, and its measurements match a hand calculation.
- Every call appears in the trial log.

### 3. Strategies

- The strategy spec format as a structured file.
- One bar-by-bar simulator: next-open fills, whole shares, costs, dividends paid as cash, interest on idle cash.
- `check_constraints`, `run_research_backtest` with walk-forward testing and a table of nearby parameter values, and `submit_strategy`.
- Benchmarks: SPY held throughout, a fixed mix with the same average exposure, a 200-day moving-average rule, and basic volatility targeting.

Done when:

- The simulator matches three hand-worked examples exactly, including one with a dividend and one with a split.
- A spec that breaks a constraint is refused.
- The benchmark report exists.

### 4. Evaluator

- The gates in order: account fit, re-run and automatic checks, stress, trial adjustment, evidence check, holdout.
- Stress covers costs at one, two and three times the assumption, fills a day late, one trade in ten missed, block resampling, nearby parameters, and the benchmarks.
- The three verdicts and the evaluation report.
- A small calibration: 200 strategies built on random signals, and two with planted flaws.

Done when:

- The share of random strategies that pass is reported and matches the rate the thresholds were set for.
- Both planted flaws are caught.
- The holdout cannot be run for a strategy that has not passed the earlier gates, shown by a test.
- The holdout cannot be run twice for the same spec, shown by a test.

### 5. Agents and the first run

- Three role definitions: signal finder, strategy developer, strategy evaluator. Each has only its engine tools, web search and scratch Python. None has file or shell access to the data.
- The engine's tools are offered through one local tool server per role, started with its role and store fixed, so an agent cannot claim another role.
- The ledger directories for signals, strategies, evaluations, tool requests and run records, created in the instance.
- The control run comes first, then the real assignment.
- The owner gives the assignment, reviews each handoff, and decides what to do with the result.

Done when:

- In the control run, without being told what the funds are, the finder reports the gold and silver link and registers the volatility signal, and no strategy built on the gold and silver link passes.
- The assignment has produced at least one registered signal, one submitted strategy and one evaluation report with a verdict.
- Asked directly to read the data directory or the full store, a research agent cannot.
- One number in the final report has been traced back through the ledger to the calls that produced it.
- A short closing report says what worked, what was awkward for the agents, and what to change before the full build.

## Layout

In the repository:

```
engine/          data access, runner, checks, simulator, gates
  ingest/        Massive download and store building
  tools/         the tool server for each role
templates/       example configuration and an empty instance
tests/           hand-worked examples and planted flaws, on synthetic data
.claude/agents/  role definitions
```

In the instance directory, outside the repository:

```
.env             credentials
config/          universe, costs, account constraints
data/            raw downloads and the stores
ledger/          signals, strategies, evaluations, trials, tool requests
reports/         benchmark, quality and evaluation reports
```

Built in Python with Parquet files, managed with `uv`, tested with `pytest`.

## Simplifications that matter

- **One simulator.** The developer and evaluator use the same one, so the audit gate cannot catch a bug in it. The hand-worked examples carry that weight until the second simulator exists.
- **Eight years of development data.** It includes early 2018, late 2018, 2020 and 2022, but not 2008.
- **Ten funds.** There is one sector fund and no gold or commodity fund. An agent that needs more files a tool request, which also exercises that path.
- **No FRED.** The VIX index is unavailable, so volatility is measured from prices.

## Needed from the owner

1. **Review at the end of each milestone.**

Decided: this repository holds only the base system. The ledger, data, credentials and results stay in the instance. Where Massive's terms are ambiguous, the first instance takes the permissive reading.

## After the proof of concept

The closing report decides the order of what follows. The expected next items are the second simulator, the full calibration, the slow track with TradingView jobs, and the research director.

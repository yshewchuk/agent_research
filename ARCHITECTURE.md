# Architecture

A multi-agent research system that finds, develops, evaluates and sizes trading strategies for registered Canadian accounts (RRSP and TFSA) held at Wealthsimple. The intended portfolio is mostly long-term holdings that need little management, plus a smaller short-term trading portion, with the split between them set by a tested regime rule.

Status as of 2026-12-20: design only, nothing is built. Revised the same day after a second design review. Items marked **(proposed)** have been suggested but not yet confirmed by the account owner. See [PLAN.md](PLAN.md) for the build order.

## Scope of the first version

- 15 to 25 liquid US-listed ETFs covering equities, sectors, bonds, gold, commodities and cash equivalents.
- Daily bars. Signals are computed after the close and acted on at the next open.
- Long positions only, placed by hand.

Options, single stocks and volatility-surface data come after the first version works end to end.

## Design principles

1. **The evaluator decides what the system is worth.** Generating ideas is cheap. Telling a real edge from an overfit one is the hard part, so the evaluator is built first and held to a fixed standard.
2. **Code goes to the data.** Agents never hold market data. They submit code, the research engine runs it, and measurements come back.
3. **Rules are enforced in code, not in instructions.** Date caps, account constraints and logging live in the research engine. An agent cannot talk its way past them.
4. **Everything tried is counted.** More attempts mean more results that look good by chance. Every test is a logged call, and the pass bar depends on the total across all agents.
5. **Agents are disposable; the ledger is the memory.** No conversation outlives its task. Everything the system learns is written to files under version control.
6. **Backtests filter; forward results decide.** No strategy gets capital on historical results alone.
7. **A person places every order.** The system produces a trade list. It never has access to the brokerage account.

## Overview

```mermaid
flowchart LR
    Q["Assignment queue"] --> F["Signal finder runs"]
    F -->|"signal card"| L[("Research ledger")]
    L -->|"signal card"| D["Strategy developer runs"]
    D -->|"strategy spec"| L
    L -->|"spec only"| E["Strategy evaluator runs"]
    E -->|"evaluation report"| L
    L -->|"passed strategies"| M["Investment manager"]
    M -->|"portfolio report, trade list"| H["Owner: decide, place orders"]
    F & D & E & M -->|"code in, measurements out"| S["Research engine"]
    F & D & E & M -->|"tool requests"| T["Tool request queue"]
    T --> B["Builder session, owner approval"]
    B --> S
    V["Massive, FRED, later ORATS"] --> S
```

## Roles

| Role | Job | Produces |
|---|---|---|
| Signal finder | Searches for predictors of future market states: price direction, volatility, volume, relationships between assets, reactions to events. Does not decide how to trade them. | Signal card |
| Strategy developer | Turns one or more registered signals into a tradeable strategy: which tickers, which vehicle, entry, exit and sizing rules. Works only on data up to the end of 2024. | Strategy spec |
| Strategy evaluator | Audits the strategy from the spec alone, stresses it, and runs it once on the 2025–2026 holdout if everything else passes. | Evaluation report |
| Investment manager | Sizes passed strategies, combines them with the long-term holdings, checks diversification and account constraints, applies the regime rule. | Portfolio report and trade list |

In the first version the investment manager is a fixed report, not an agent, and the owner makes the allocation decision from it. It becomes an agent once there are several passed strategies to combine.

Two supporting roles are not research agents:

- **Builder.** A separate session that implements tools requested by the agents. A research agent never builds its own tools, because that would let it rewrite the controls that apply to it.
- **Owner.** Reviews handoffs, approves new tools, runs the tools that have no API, decides allocations and places orders.

## Access model

| Role | Data its submitted code can reach | Web reading | Scratch Python |
|---|---|---|---|
| Signal finder | Research store, ending 2024-12-31 **(cap proposed)** | Yes | Yes |
| Strategy developer | Research store, ending 2024-12-31 | Yes | Yes |
| Strategy evaluator | Research store; the holdout only through one gated run | Yes | Yes |
| Investment manager | Evaluation reports, return series of passed strategies, current market data | Yes | Yes |

The finder cap is proposed because a signal selected using 2025–2026 data contaminates the holdout before the developer starts. A second, independent design review recommended the same cap.

## Research engine

The research engine is the fixed core of the system: the data stores, the runner for submitted code, two strategy simulators, the evaluation checks and the trial log. Agents interact with market data only through its tools.

### Data stores

- **Two physically separate stores.** The research store ends on 2024-12-31. The full store runs to the snapshot date. Runs for capped roles have only the research store available, so a bug in a date filter cannot expose later data.
- **Keys stay with ingestion.** Only the ingestion job holds vendor API keys. No agent does.
- **Corrections are made once.** Split and dividend adjustments, delisted tickers, and fundamentals as originally reported are handled at ingestion.
- **Snapshots are fixed.** The same call returns the same result every time.

### Submitting code

Agents submit Python functions. The engine runs them in a restricted runner with no network, read-only data, and limits on time and memory. Two things come back:

- **Standard measurements**, the same set for every signal or strategy.
- **A small free-form result** that the function defines, so an agent can ask a question the standard set does not cover without waiting for a new tool.

Data rows are never returned. A run that fails returns its error and is not counted as a trial.

### Counting trials

Every call is logged with the submitted code, the role, the run and the signal it relates to. The evaluator's pass bar uses the total.

A single function could test many variants internally and report them all through the free-form result. To keep the count honest, each value in a free-form result is counted as one trial, and the result has a size limit **(both proposed)**.

### Automatic look-ahead test

Every submitted signal function is re-run on history cut off at several random dates. The outputs up to each cut-off must be identical to the outputs from the full run. If they differ, the function used information from the future, and the submission is rejected. This catches the most common backtest error without relying on anyone noticing it.

### Tools by role

Names may change during the build.

| Role | Tool | What it does |
|---|---|---|
| Signal finder | `list_universe` | Tickers, asset classes, date coverage, available fields |
| | `search_ledger` | Past signals and strategies, including failures |
| | `test_signal` | Runs a signal function against a chosen outcome; applies the look-ahead test; returns the standard measurements and the free-form result |
| | `register_signal` | Records a signal card in the ledger |
| Strategy developer | `list_signals` | Registered signals and their measurements |
| | `check_constraints` | Confirms a spec is permitted in the accounts and can be executed by hand |
| | `run_research_backtest` | Runs a spec on data to the end of 2024 with walk-forward testing; returns results and a table of nearby parameter values |
| | `submit_strategy` | Fixes the spec and hands it to the evaluator |
| Strategy evaluator | `run_audit` | Runs the spec through the second simulator and compares with the developer's results |
| | `run_stress` | Cost, delay, resampling, parameter and benchmark checks |
| | `run_holdout` | One logged run on 2025–2026; available only after the other gates pass |
| Investment manager | `combine_portfolio` | Correlations, each strategy's effect on return and drawdown, account placement, trade list |
| All | `request_tool` | Free-text request for a new tool |

### Standard signal measurements

- Rank correlation between the signal and the later outcome.
- Difference in outcome between the highest and lowest signal groups.
- Turnover implied by trading the signal.
- Stability across sub-periods, as far back as the data goes.
- Correlation with signals already registered.
- Gaps and missing data.

The correlation with registered signals is how duplicates are recognized. Several agents reaching the same signal count as one finding.

### Strategy specs and the two simulators

A strategy spec is a structured file, not free-form code. It states the universe, the registered signals it uses, the entry, exit, sizing and rebalancing rules, and the parameter values.

Two separately written simulators run specs:

- **Fast simulator**, used by the developer for walk-forward testing.
- **Bar-by-bar simulator**, used by the evaluator. It keeps an explicit cash balance, sizes in whole shares, fills at the next open and applies the fee model.

A mismatch between the two on the same spec indicates a bug in one of them or an ambiguity in the spec. Both are also tested against hand-worked examples, because the same builder writes both.

A strategy the spec format cannot express is handled by requesting an extension to the format, not by falling back to free-form code.

### Scratch Python

Each run has its own Python environment for drafting functions and working with returned measurements. It has no market data. It includes a small synthetic dataset with the same layout as the real one, so functions can be debugged before they are submitted. It has no network access **(proposed)**: otherwise an agent could download prices from the web and run uncounted tests on any dates.

## Web research

Agents can search and read the web. Other people's published work is a main source of ideas, especially early on. Web reading returns text to the agent, not files to code.

Anything published in 2025–2026 was partly selected because it worked in those years. Each signal card therefore records its source and publication date **(proposed)**. A signal from a post-2024 source gets less credit for passing the 2025–2026 test and must prove itself in forward paper trading.

## Tool requests

Each agent can describe, in free text, a tool it needs. The system attaches the run, the role and the signal being worked on. Requests are prioritized, built by the builder and approved by the owner.

- The review question for every request is whether the new tool could leak future information. A function that returns today's index members when asked about 2015 is a typical example.
- An agent that lacks a tool files the request and moves to other work. It does not improvise the data from the web.
- Extensions to the strategy spec format, new outcome types and new datasets go through the same queue.
- Tools without an API are served through the queue too: the agent files a job and the owner runs it and returns the results.

## Data sources and tools

| Tool | Access | Use | When |
|---|---|---|---|
| Massive (Stocks Developer, Options Developer) | API and bulk files | Daily ETF bars and corporate actions; later single stocks and option chains | First version |
| FRED **(proposed addition, free)** | API | Macro series: rates, credit spreads, employment, the VIX index | First version |
| ORATS | API and backtester | Implied volatility, skew and term structure as signal inputs; options backtests | After the first version |
| TradingView Essential | No official data API known | Owner's visual checks; later, charts and alerts from exported Pine Script | Checks now; export in step 5 |
| AI Edge | Unknown | Mapping the range of parameter values over which a strategy holds up, not searching for the best single value | After the first version |
| OQuants | Unknown | Second opinion on options strategies | When options enter scope |
| Macrotrends | No official API known | Owner's manual checks only; not fed into automated tests, because the figures are restated | Manual |

To verify in step 1: history depth on the Massive plans, rate limits, and terms for local storage.

## Research ledger

The ledger is a directory under version control. It holds every signal, strategy, evaluation and decision, including the failures.

| Item | Written by | Contents |
|---|---|---|
| Assignment | Queue | Territory, starting material and method for one run; instruction version |
| Signal card | Signal finder | The signal function, what it predicts and over which horizon, the standard measurements, the proposed economic reason, source and publication date, working notes |
| Strategy spec | Strategy developer | Structured trading rules; fixed once submitted |
| Evaluation report | Strategy evaluator | Result of each gate, a verdict, and a failure category if rejected |
| Portfolio report | Investment manager | Sizes, reasons, trade list |
| Tool request | Any agent | Free-text request with attached context and its outcome |
| Trial log | Research engine | Append-only record of every signal test, backtest and holdout run |
| Index | Generated | One line per signal and strategy with its status |
| Coverage map | Generated | Attempts and survivors for each territory |

A strategy moves through these states: drafted, submitted, evaluated (rejected or passed), paper trading, small live size, full size, retired.

## Agent runs

- **One run, one assignment, fresh context.** A run ends by writing its output to the ledger. There are no long-lived conversations to drift toward one cluster of ideas.
- **Diversity comes from the assignment.** The base instructions for each role are fixed and versioned. Assignments vary the territory (asset class, data type, horizon, what is predicted), the starting material (a paper, a dataset, a past result) and the method (from the literature, from measurements, from an economic reason, from a past failure).
- **Avoiding repeats without narrowing.** Each run receives the one-line index of everything already tried, and full detail only for items related to its assignment.
- **Steering.** The coverage map directs most new assignments to under-explored territory and some to territory that has produced survivors.
- **Continuity attaches to the signal.** Notes live on the signal card, so any fresh run can continue the work.

| Role | Runs | What varies | What stays fixed |
|---|---|---|---|
| Signal finder | Several in parallel | Territory, starting material, method | Base instructions, card format |
| Strategy developer | One per signal, sometimes two or three | Trade vehicle | Date cap, spec format |
| Strategy evaluator | One per strategy | Nothing | The gates and the pass bar |
| Investment manager | One, on a schedule | Nothing | Reads portfolio state from files |

## Evaluation

### Before submission

The developer must show walk-forward results inside the data to the end of 2024: tune on one period, test on the next, then roll forward, with a gap between the two so that outcomes spanning the boundary cannot leak. The developer must also show that nearby parameter values give similar results. Strategies that fail here never reach the evaluator.

### Gates

The evaluator sees the strategy spec and nothing else from the developer. The gates are fixed code, applied in this order, and a strategy stops at the first one it fails.

1. **Account fit.** Every trade is permitted in the accounts and can be placed by hand within the trade limits.
2. **Audit.** The bar-by-bar simulator reproduces the developer's results on data to the end of 2024, and the look-ahead test is repeated.
3. **Stress.**
   - Costs at one, two and three times the assumed spread and slippage.
   - Fills one day late, since orders are placed by hand.
   - Resampling of returns in blocks to estimate the range of outcomes and drawdowns.
   - Results at nearby parameter values.
   - Comparison with the long-term holdings and simple index mixes, after costs.
4. **Trial adjustment.** The bar is raised according to the total number of trials in the log.
5. **Holdout.** One logged run on 2025–2026.

A strategy that passes all five goes to forward paper trading. Thresholds are set during calibration in step 2 and then frozen.

### Protecting the holdout

- The holdout run happens once per fixed spec, and only after every other gate has passed.
- The developer receives a verdict and a failure category, not holdout results.
- Each signal has a small, fixed number of strategy submissions.
- Every holdout run is logged, including any change the owner asks for after seeing a result.

## Portfolio and execution

Constraints as checked on 2026-12-20. They are stored in a constraints file that the developer's `check_constraints` tool and the evaluator's first gate both enforce.

- **Order placement is manual.** No official Wealthsimple trading API was found.
- **Execution rules.** Signals are computed after the close and orders are placed at the next open. There is a cap on trades per week so that execution takes minutes, not hours. The value is set in step 1.
- **No shorting or margin** in registered accounts.
- **Options.** The owner reports that the accounts support long calls, long puts, covered calls and cash-secured puts. Wealthsimple's options page also lists credit spreads for registered accounts; that is not confirmed for these accounts. The first version does not use options.
- **Currency.** Trading US securities from a CAD account costs 1.5% per conversion; from a USD account it costs nothing. The trading portion should be held in USD accounts, and whether these are enabled needs confirming.
- **Account placement.** Active strategies belong mainly in the RRSP and the low-turnover holdings in the TFSA. Frequent trading in a TFSA may be treated as business income. US-listed funds held in an RRSP are exempt from the 15% US withholding on dividends, and in a TFSA they are not. These points need confirming with an accountant.
- **Losses** in a registered account permanently reduce contribution room.
- **Regime rule.** The split between long-term holdings and trading is a rule that goes through the evaluator like any strategy, within a fixed ceiling. It is the first strategy to go through the pipeline. The ceiling is not yet set and must be set before any live capital.

## Known limits

- **The model knows the holdout period.** The language model's own knowledge extends to mid-2026, so 2025–2026 is a filter, not a truly unseen test. Only forward results are clean.
- **Web access lets later information in.** Handled by recording sources and weighting forward results.
- **The owner knows the holdout period too.** Steering after seeing a result is logged as a trial.
- **The holdout wears out.** Each use makes it less independent. Running it last and once slows this; it does not stop it.
- **Counting is exact for calls, not for what happens inside one.** Submitted code can test variants internally. Counting free-form values as trials and keeping the submitted code in the log reduce this without removing it.
- **History may be short.** If the Massive plan covers about ten years, development data starts around 2015 and excludes the 2008 crisis. Stability across market conditions is then tested on fewer episodes unless more history is obtained.
- **Choosing the ETF list uses hindsight.** Today's most liquid funds are the ones that succeeded. The list should be limited to funds that were already liquid at the start of the sample.
- **The two simulators share an author.** A misunderstanding could be built into both. Hand-worked examples are the check.

## Open decisions

1. Cap the signal finder at 2024-12-31 (proposed).
2. Scratch Python has no network access (proposed).
3. Record source and publication date on signal cards (proposed).
4. Count each free-form value as a trial, and the size limit for free-form results (proposed).
5. Number of strategy submissions allowed per signal (suggested: two).
6. The ETF list for the first version.
7. Cap on trades per week.
8. Ceiling on the trading portion (deferred until before live capital).

## Sources for broker constraints

- [Wealthsimple options trading](https://www.wealthsimple.com/invest/options)
- [Wealthsimple self-directed fee schedule](https://www.wealthsimple.com/en-ca/legal/fees/trade)
- [Wealthsimple USD accounts](https://help.wealthsimple.com/hc/en-ca/articles/4414660979355)

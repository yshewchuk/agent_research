# Architecture

A multi-agent research system that finds, develops, evaluates and sizes trading strategies. The first instance is for registered Canadian accounts (RRSP and TFSA) held at Wealthsimple, and the account rules described here are that instance's. The intended portfolio is mostly long-term holdings that need little management, plus a smaller short-term trading portion, with the split between them set by a tested rule.

Status as of 2026-12-20: design only, nothing is built. Revised the same day after two further design reviews and the owner's decisions on the open items. Items marked **(proposed)** have been suggested but not yet confirmed by the account owner. See [PLAN.md](PLAN.md) for the build order.

## Scope of the first version

- The ten US-listed ETFs with the highest dollar volume in 2019, excluding leveraged and inverse funds: SPY, QQQ, IWM, EEM, EFA, HYG, LQD, TLT, XLF and GDX. More are added on request when an assignment needs them.
- Daily bars. Signals are computed after the close and acted on at the next open.
- Long positions and cash only, placed by hand. Inverse and leveraged funds may be bought as a substitute for short positions.

Options, single stocks and volatility-surface data come after the first version works end to end.

## Repository and instance

This repository holds only the base system, so that anyone can set up and run their own copy.

In the repository:

- Engine code, role instructions and file formats.
- Example configuration with no personal values.
- Tests that run on synthetic data.
- Documentation.

Never in the repository:

- Credentials.
- Market data of any kind.
- The research ledger: signals, strategies, trials, evaluations.
- Trades, portfolio reports or any other results.

Everything in the second list lives in an instance directory outside the repository. A setup command creates an instance from templates, and each person supplies their own data subscriptions, credentials and account constraints. The instance keeps its own private version history for the ledger, so the record of what was tried stays auditable without being published.

A check in the repository refuses any commit that contains data, ledger or credential files.

### Data licence

These points come from a reading of Massive's terms on 2026-12-20. Other vendors will differ, and the terms themselves are the authority.

- **Storing.** Data may be downloaded and stored for personal research while the subscription that includes it is active.
- **Deleting.** When a subscription ends, its data and caches must be deleted within 30 days. Each instance therefore has a command that deletes its data stores. The ledger can stay, because it holds measurements and not data rows.
- **Sharing.** Raw data may not be passed to anyone else. Each instance downloads its own, and the repository's tests use synthetic data.
- **AI tools.** They may process data only on the subscriber's behalf. Keeping data rows out of the model's context fits this.

Two points in the terms are ambiguous: whether history that rolls out of the plan's window may be kept during an active subscription, and whether a clause against training machine-learning models covers fitting statistical models for personal research. The owner of the first instance has decided to take the permissive reading of both, for private personal use with nothing published. Anyone setting up their own instance should read the terms and decide for themselves.

## Design principles

1. **The evaluator decides what the system is worth.** Generating ideas is cheap. Telling a real edge from an overfit one is the hard part, so the evaluator is built first and held to a fixed standard.
2. **Code goes to the data.** Agents never hold market data. They submit code, the research engine runs it, and measurements come back.
3. **Rules are enforced in code, not in instructions.** Date caps, account constraints and logging live in the research engine. An agent cannot talk its way past them.
4. **Every claim is tested on data its author never saw.** A search can only mislead on the data it searched. Each role works on its own stretch of history, and what it produces is tested on a later stretch that no earlier role has touched. The engine runs those tests itself and counts them exactly. Everything tried is still logged, but a pass bar does not depend on how much was tried (see Evidence by stage; decided on 2026-12-21, replacing "everything tried is counted").
5. **Agents are disposable; the ledger is the memory.** No conversation outlives its task. Everything the system learns is written to the instance's ledger.
6. **Backtests filter; forward results decide.** No strategy gets capital on historical results alone.
7. **A person places every order.** The system produces a trade list. It never has access to the brokerage account.

## Overview

```mermaid
flowchart LR
    R["Research director"] --> Q["Assignment queue"]
    Q --> F["Signal finder runs"]
    F -->|"signal card"| L[("Research ledger")]
    L -->|"signal card"| D["Strategy developer runs"]
    D -->|"strategy spec"| L
    L -->|"spec only"| E["Strategy evaluator runs"]
    E -->|"evaluation report"| L
    L -->|"passed strategies"| M["Investment manager"]
    M -->|"portfolio report, trade list"| H["Owner: decide, place orders"]
    L --> R
    F & D & E & M -->|"code in, measurements out"| S["Research engine"]
    F & D & E & M -->|"tool requests"| T["Tool request queue"]
    T --> B["Builder session, owner approval"]
    B --> S
    V["Massive, FRED, later ORATS"] --> S
    S <-->|"jobs run by the owner"| X["TradingView, ORATS backtester, AI Edge"]
```

## Roles

| Role | Job | Produces |
|---|---|---|
| Research director | Decides what gets investigated next: turns gaps in the portfolio and in past coverage into assignments, and keeps a summary of what is known on each topic. | Assignments, topic summaries, weekly report |
| Signal finder | Searches for predictors of future market states: price direction, volatility, volume, relationships between assets, reactions to events. The only role that proposes what predicts what. Does not decide how to trade it. | Signal card |
| Strategy developer | Turns one or more confirmed signals into a tradeable strategy on the funds those signals' cards name: entry, exit, sizing and rebalancing rules. Does not look for new relationships; it hands such ideas back to the finders. | Strategy spec |
| Strategy evaluator | Audits the strategy from the spec alone, stresses it, and runs it once on the holdout if everything else passes. | Evaluation report |
| Investment manager | Sizes passed strategies, combines them with the long-term holdings, checks diversification and account constraints. May give a passed strategy no allocation. | Portfolio report and trade list |

In the first version the investment manager is a fixed report, not an agent, and the owner makes the allocation decision from it. The research director is added when the agents are automated; before that the owner writes the assignments.

Two supporting roles are not research agents:

- **Builder.** A separate session that implements tools requested by the agents. A research agent never builds its own tools, because that would let it rewrite the controls that apply to it.
- **Owner.** Reviews handoffs, approves new tools, runs the tools that have no API, decides allocations and places orders.

## Evidence by stage

Decided on 2026-12-21, after the first real runs. Not yet built: it depends on the longer daily history (see `PLAN.md`). Until it is built the engine works as the later sections describe.

**The problem it answers.** The first real runs showed that a pass bar set by counting trials cannot be made to work. One `explore` call can compare dozens of variants and count as one trial. Searches made in other runs are not counted at all. An agent that counts honestly faces a higher bar than one that does not. With the finder's and the developer's counts combined, the bar sat near 3 on eight years of data, which a real but modest edge cannot reach, and the two-year holdout was too short to confirm an edge of the size found. Developers declined, correctly, and nothing reached the evaluator.

**The principle.** A search can only mislead on the data it searched. So each role works on its own stretch of history, and what it produces is tested once on a later stretch that no earlier role has touched. The engine runs every such test itself, so the number of tests is known exactly, and how hard an agent searched no longer matters to the bar. The counts of one stage are never combined with those of another, because each stage's test uses data the earlier stages did not touch.

| Block | Dates (fast track, starting values) | Who works on it | What is tested on it |
|---|---|---|---|
| Discovery | Start of history to 2016-12-31 | Finders | Nothing |
| Signal test | 2017-01-01 to 2019-12-31 | Developers, together with the discovery block | Each signal, once, when it is registered |
| Strategy test | 2020-01-01 to the latest bar | Nobody | Each submitted strategy, once |
| Forward | From the day a strategy is frozen | Nobody | The strategy on paper: the only data the model itself has not seen |

The boundaries are instance settings. They map onto what is already built: the developer's cap, the finder's held-back bars, and the holdout, which becomes the strategy test.

**Signals.**

- A finder searches the discovery block as freely as its budget allows. Its trials are recorded and raise no bar.
- At registration the engine measures the signal on the signal-test block, as it does today on the held-back bars. The finder is not shown the result.
- A signal is **confirmed** when the 90% range of its rank correlation on the signal-test block lies wholly on the side the finder claimed. For volatility and volume it is the rank correlation left beyond the engine's baseline. Otherwise it stays registered and unconfirmed.
- A strategy may read confirmed signals only. By a setting that is off, it may also read those with enough [expected strength](docs/ranking.md#choosing-signals-by-strength).
- Confirmation is a filter, not the evidence. Of the signals with nothing behind them, about one in twenty is confirmed by chance (4.8% on made-up markets; 10% of order claims and 6% of payoff claims registered under the first rule and not re-checked), and the owner's pages state how many that is for the number registered. The strategy test uses different data, so a signal confirmed by chance gains nothing there.

**Strategies.**

- A developer works on the discovery and signal-test blocks together and sees each confirmed signal's numbers on both.
- A developer designs how a prediction is traded: thresholds, sizing, rebalancing, costs, and the combination of confirmed signals. It does not look for new relationships. A strategy may hold only the funds named in the outcomes of the signals it reads, the inverse funds of those funds, and cash. The engine refuses anything else at backtest and at submission.
- A developer who thinks a signal may predict something its card does not claim records that as an idea for the finders, with its decline or its submission. The owner, later the research director, turns such ideas into finder assignments.
- A developer's trials are recorded and raise no bar.

**The strategy test.**

- The evaluator's first three gates are unchanged: account fit, audit, stress.
- The trial adjustment is replaced by a fixed screen: the development t-statistic must reach a set level (starting value 2). The screen keeps a strategy that does not show even on its own data from using up a test.
- The evidence check stays, with a low floor in place of the 70% threshold (starting value 20%). Below the floor a failed test would say little, so the verdict is insufficient evidence and the test is not used.
- The test is one run on the strategy-test block. Its t-statistic must reach z(1 − α / k), where k counts this test and every earlier test of a strategy that shares a signal with it. A family of strategies sharing a signal gets at most three tests.
- With α at 0.10 and three tests, a family with no edge passes at some point at most about 18% of the time. Both values are fixed at calibration.
- A strategy that passes goes to forward paper trading, as before.

**What the counts are for.** Every call is still logged with its code, and budgets still limit a run. The counts that bear on a verdict are the ones the engine makes itself: signals registered, and tests run per family.

**What this gives.** Take an edge whose yearly return over its benchmark is 0.8 of the volatility of that return. On a seven-year strategy test it passes at the first attempt about 80% of the time; at 0.4, about 40%. Under the trial-adjusted bar and the two-year holdout neither had a realistic route to a pass. These are rough figures, before calibration.

**What it costs.**

- Finders never see the most recent ten years. An effect that began recently cannot be found, and one that faded after 2016 is found and then fails its tests. Only effects that persist pass.
- Every strategy shares the strategy-test block. Each test tells later developers a pass or a fail, so the block wears with use. The limit per family and the rising bar slow that.
- The model knows the history of every block. The blocks filter overfitting to the data; they do not make any period unknown to the agent. Forward results remain the only clean evidence.
- Assignments can carry knowledge across blocks. The owner, and the session that helps the owner, saw results on 2017 to 2024 from the first library. Assignments for the new library therefore come from a neutral list of territories and methods, not from what the first library found.
- Small edges stay unprovable in the years available. They end as insufficient evidence and go on paper.

**The first library.** The signals and declines of the first real runs were found on 2017 to 2024, years the new layout uses for testing. They are archived in the instance and not carried over.

**The slow track** keeps its earlier cut for now and is re-cut on the same principle when it is first used.

## Fast and slow strategies

A two-year holdout says a lot about a strategy that decides every few days and very little about one that changes position a few times a decade. The cut-off between development data and holdout therefore depends on the prediction horizon.

| | Fast | Slow |
|---|---|---|
| Prediction horizon | Days to a few weeks | Months to years |
| Data seen through | As built: 2024-12-31. Decided: finders 2016-12-31, developers 2019-12-31 | 2020-12-31 |
| Holdout | As built: 2025–2026. Decided: 2020 to the latest bar, as the strategy test | 2021–2026 |
| Main further evidence | Forward paper trading | The same rule, unchanged, on markets it was not developed on |
| Extra requirement | None | At most four tunable parameters |
| Going live | After months on paper | At a small, bounded size, because paper trading would take years |

The slow cap of 2020-12-31 is decided. Which horizons count as slow is still open; the suggestion is anything beyond about 20 trading days. Until it is settled, daily signals of 40 and 60 trading days are tested with the same cap as all others.

Rules:

- **The assignment sets the horizon.** A fixed table in the engine maps horizon to cap. No agent chooses its own cap.
- **Every signal has a "seen through" date.** It is the latest of three dates: the data cap of the run that found it, the publication date of any source it drew on, and the seen-through date of any idea it descends from.
- **A strategy's holdout starts after the latest seen-through date** among its signals and its own development run. A slow strategy therefore cannot quietly use a signal found on 2021–2024 data.
- **Ideas outside a run's horizon go to the queue.** A fast run that notices a slow pattern files it as an idea. The idea keeps that run's date.
- **Ledger visibility follows the cap.** A run sees the titles of all past work, so it avoids repeats. It sees measurements only for work whose seen-through date is no later than its own cap.
- **Prefer frequent decisions.** Where a slow question can be restated as many small decisions, such as weekly exposure adjustments from a volatility forecast, it is tested as a fast strategy.

Slow strategies depend on long history. The engine's own data begins on 2016-12-22, so a 2020 cap leaves about four years. Longer history comes either from loading more into the engine's store or from external tools (see evaluation backends).

## Access model

| Role | Data its submitted code can reach | Web reading | Scratch Python |
|---|---|---|---|
| Signal finder | A working copy capped for the assignment's horizon | Yes | Yes |
| Strategy developer | A working copy capped for the strategy's speed | Yes | Yes |
| Strategy evaluator | The same capped working copy; the holdout only through one gated run | Yes | Yes |
| Investment manager | Evaluation reports, return series of passed strategies, current market data | Yes | Yes |
| Research director | No market data. Ledger, coverage map, portfolio reports, costs | Yes | Yes |

## Research engine

The research engine is the fixed core of the system: the data stores, the runner for submitted code, two strategy simulators, the evaluation checks and the trial log. Agents interact with market data only through its tools.

### Data lake and working copies

- **The system of record is a private bucket.** Data is downloaded from each vendor once and kept in an S3-compatible bucket, not on the local disk. AWS S3 is used first. A local folder works through the same interface, chosen in the instance's configuration.
- **Two zones and an index.** The raw zone holds files exactly as downloaded. The curated zone holds Parquet partitioned by date. An index records what exists, where it came from and its checksum.
- **A run gets a working copy.** The engine pulls what a run needs into a temporary folder, applies the run's date cap at that point, and deletes the folder afterwards. A capped run's working copy contains nothing after its cap, so a bug in a date filter inside submitted code cannot expose later data.
- **Keys stay with the engine.** Only the engine holds vendor and bucket credentials. No agent and no submitted code can reach them.
- **Every value carries the date it became known.** Economic series are published late and revised afterwards. The lake holds the figure as first released, against its release date, so code cannot use a number before it existed. The same applies to fundamentals.
- **Corrections are made once.** Split and dividend adjustments and delisted tickers are handled when the curated zone is built.
- **Quality checks at ingestion.** Gaps, outliers and corporate actions are checked, and each build has a version that is recorded on every result.
- **Builds are repeatable.** The same raw files give the same curated files.
- **Ingest early.** The Massive plan covers a rolling ten years, so the oldest day of history is lost for each day ingestion is delayed.
- **Local disk is a cache.** It has a size limit and is never the only copy. What the engine reads more than once from a remote lake is kept there until it changes, with [a limit of its own](docs/stock-table.md#the-copies-on-this-machine).
- **Its own folder.** The lake uses one folder in the bucket. The engine's credentials are limited to that folder, so it cannot read or delete anything else stored there.
- **Ledger backup.** `research daily` makes a copy of the ledger in the same bucket, checked by reading it back ([how](docs/ledger-copies.md)). It holds measurements and not data rows.

### The data interface

Formulas, exploration, charts and strategies all reach data through one interface, modelled on Pine Script because its concepts are well known: a price by symbol and bars back, a history window, a library of indicators, and other symbols on request. It is the single most important interface in the system, since every agent's code is written against it.

### Submitting code

Agents submit Python functions. The engine runs them in a restricted runner with no network, read-only data, and limits on time and memory. Two things come back:

- **Standard measurements**, the same set for every signal or strategy.
- **A small free-form result** that the function defines, so an agent can ask a question the standard set does not cover without waiting for a new tool.

Data rows are never returned. A run that fails returns its error. If the submitted code ran on data before it failed, or was rejected by a check that runs it, the call counts as one trial, because an error message or the details of a rejection can carry information about the data out just as a result can. A call refused before any code runs is not counted.

### Counting trials

Decided on 2026-12-21: once evidence by stage is built, these counts are a record and a budget, and no pass bar depends on them. The rest of this section describes the counting as built.

Every call is logged with the submitted code, the role, the run and the signal it relates to.

A single function could test many variants internally and report them all through the free-form result. For example, it could score 200 lookback lengths and return all 200 scores, and the best would then be submitted as one signal. To keep the count honest, each value in a `test_signal` free-form result is counted as one trial, and a result may hold at most 20 values. `explore` and `chart` calls are logged and count as one trial each. A failed or rejected call counts one trial once its code has run.

Two counts are used, and they answer different questions:

- **Trials behind a strategy.** Every test of its signals and every variant of its spec, traced through the ledger's ancestry records. This sets how far its development results are discounted.
- **Holdout runs.** How many strategies have been run on the holdout, and how many of those were built on the same signal.

A developer's run counts one trial for each `explore` or `chart` call and one for each distinct parameter setting it backtests. The trials behind a strategy are the trials of the run that submitted it plus the trials behind each signal it reads.

The count is only as good as its record. A search made outside the engine leaves no trace in it (see the open decisions).

The bar does not depend on every attempt the system has ever made. If it did, it would rise until nothing could pass.

### Automatic checks on submitted code

- **Look-ahead test.** Every signal function is re-run on history cut off at several random dates, spread over the whole history. The outputs up to each cut-off must be identical to the outputs from the full run. If they differ, the function used information from the future and is rejected. The test is repeated with more cut-offs before a signal is registered.
- **No fixed dates.** Code that names particular calendar dates, years or periods is rejected. Rules that come round every year, such as a month or a day of the month, are allowed. This stops a rule being shaped around remembered events.

### Tools by role

Names may change during the build.

| Role | Tool | What it does |
|---|---|---|
| Signal finder | `list_universe` | Tickers, asset classes, date coverage, available fields |
| | `search_ledger` | Past signals and strategies, including failures, within the visibility rule |
| | `explore` | Runs the agent's code and returns a small table, such as correlations between funds |
| | `chart` | Plots series the agent names and returns the picture |
| | `test_signal` | Runs a formula against an outcome chosen from a menu; applies the automatic checks; returns the standard measurements and the free-form result |
| | `register_signal` | Records a signal card in the ledger. The engine also measures the signal on a stretch of development data the finder never sees, and writes the result on the card for the developer |
| | `report_nothing_found` | Closes an assignment with no signal, with the reasons |
| Strategy developer | `list_universe` | The funds that can be traded, the account's rules and costs, and the strategy interface |
| | `search_ledger` | A short listing of the registered signals, one signal's full card when asked for by its identifier, the versions of a strategy already backtested with a signal, the declines that considered it, the confirmed signals nobody has used, and the signals registered since an item |
| | `explore`, `chart` | As for the signal finder. The code can read a registered signal's values with `data.signal(id)` |
| | `check_constraints` | Confirms a strategy is permitted in the accounts and can be executed by hand |
| | `run_research_backtest` | Runs a strategy on development data with walk-forward testing; returns results by year, trade counts, benchmarks, a table of nearby parameter values, how closely its daily results follow those of recorded strategies, and an outlook: the evaluator's trial-adjusted bar and evidence check, worked out from development data by the evaluator's own code |
| | `submit_strategy` | Fixes the strategy and hands it to the evaluator |
| | `decline` | Closes a signal with no strategy, with the reasons |
| Finder and developer | `read_report` | Opens the full result behind a summary of the same session, [where long replies come as summaries](docs/simulator.md#summaries-and-reports) |
| Strategy evaluator | `run_audit` | Runs the strategy through the second simulator and compares with the developer's results |
| | `run_stress` | Cost, delay, missed-trade, resampling, parameter and benchmark checks |
| | `run_holdout` | One logged run on the holdout; available only after the other gates pass |
| Investment manager | `combine_portfolio` | Correlations, each strategy's effect on return and drawdown, currency exposure, account placement, trade list |
| All | `request_tool` | Free-text request for anything that would make the agent more effective. Runs nothing, costs nothing, and still answers after the assignment is closed or the budget is used up |

The outcome menu for `test_signal` includes a fund's later return, its later volatility and volume, and the later return of one fund relative to another.

Inside a strategy, `state.signal(id)` gives a registered signal's values up to the current bar, and `state.position(fund)` what the account paid for a fund it holds and how it has done since. The strategy names the signals it reads in a `SIGNALS` list and its tunable values in a `PARAMS` dict. Both are read from the code without running it.

`explore` and `chart` are for forming ideas. Each call is logged and counts as one trial. An explicit way to report that nothing was found matters, because an agent with no such exit tends to force a result.

### Standard signal measurements

- Rank correlation between the signal and the later outcome, with its range of uncertainty.
- Strength compared with a simple baseline predictor.
- Difference in outcome between the highest and lowest signal groups.
- Turnover implied by trading the signal.
- Stability across sub-periods, as far back as the data goes.
- Correlation with signals already registered, and whether the signal adds information beyond them.
- Gaps and missing data.

The comparison with registered signals is how duplicates are recognized. Several agents reaching the same signal count as one finding.

### Strategies and the two simulators

A strategy spec is a frozen package: a decision function, its declared parameters and a description of what it is meant to do.

- **The decision function** is Python written by the developer. The simulator calls it once per bar with only the data up to that bar and the current holdings, and it returns the positions it wants.
- **The simulator owns everything else:** fills, costs, cash, dividends, account rules, logging and trial counting. The guardrails sit outside the agent's code.
- **Look-ahead is impossible by construction,** because the function is never given a later bar.
- **Parameters are declared by name,** so nearby-value tests and parameter limits work. A check flags numbers in the code that were not declared.
- **It makes one claim,** stated before submission: more return than a fixed mix of its own average holdings, clearly smaller losses than that mix for little or no lost return, steady growth, or earning while the market falls. The evaluator judges that claim and no other.
- **Its maximum risk is reported,** whatever it claims: what the account would lose if every holding had a terrible day at once. High risk rejects nothing by itself. A strategy that declared a limit is held to it.
- **Submission freezes it.** The code and parameters are stored with a checksum, and the evaluator runs exactly that.

A fixed, structured format was considered and dropped: it could not express everything a developer might reasonably devise.

Two separately written simulators run the same decision function:

- **Fast simulator**, used by the developer for walk-forward testing.
- **Bar-by-bar simulator**, used by the evaluator. It keeps an explicit cash balance, sizes in whole shares, fills at the next open and applies the fee model.

Both include dividends and interest on idle cash. Leaving out cash interest would make defensive strategies look worse than they are.

A mismatch between the two on the same strategy indicates a bug in one of them. Both are also tested against hand-worked examples, because the same builder writes both.

Inverse and leveraged funds may be bought as a substitute for short positions, with no limit on holding period. The simulators trade the funds' real price histories, so their drift and fees are already in the results, and a strategy that cannot carry them fails on its own numbers.

### Evaluation backends

The engine's own simulators are the default. They are the only backend that enforces date caps in code, applies the automatic checks and counts trials without anyone's help.

External tools extend what can be tested:

- **TradingView strategy tester.** Daily history back to the 1990s, and many markets.
- **ORATS backtester.** Options history back to 2007.
- **AI Edge.** Maps of results across parameter values.

An agent calls the same tool either way, and the engine decides how the request is carried out. A request that needs an external tool becomes a job the owner runs, and the result arrives later.

Rules for external runs:

- **Calibrate on the overlap first.** The same reference strategy is run in the engine and in the external tool over the years both cover. Differences in dividends, cash interest and fills must be understood before the tool's earlier years are trusted.
- **Fixed date window.** The exported script carries a fixed window, and only numbers inside the role's window are returned to the agent.
- **Logged as trials.** Each job is recorded like any other test.
- **For confirmation, not search.** The owner's time limits the number of runs, which also keeps the long history from being overused.
- **Reuse the engine's checks where possible.** If the tool can export its list of trades, the engine applies its own cost and resampling checks to them.

TradingView strategies trade one symbol per chart. They can check a timing rule on one market but not rotation across several funds.

### Scratch Python

Each run has its own Python environment for drafting functions and working with returned measurements. It has no market data. It includes a small synthetic dataset with the same layout as the real one, so functions can be debugged before they are submitted. Network access is not blocked. Agents are instructed to take market data only from the engine, and scratch code is logged so that any use of outside data is visible. Whatever an agent brings back still has to pass counted tests on the engine's data, the gates, the holdout and paper trading.

## Web research

Agents can search and read the web. Other people's published work is a main source of ideas, especially early on. Web reading returns text to the agent, not files to code.

Anything published after a run's cap carries later information. The source's publication date therefore feeds the signal's seen-through date, which moves the start of the holdout for any strategy built on it.

## Tool requests

Each agent can describe, in free text, a tool it needs. The system attaches the run, the role and the signal being worked on. Requests are prioritized, built by the builder and approved by the owner.

What is built: finders, developers and evaluators ask with `request_tool` (`need`, `why`, optional `title`), and the engine attaches the run, role, store, assignment, the signal or strategy being worked on, and the time. The owner reads the requests with `research tool-requests list`, which puts similar ones together, and answers with `research tool-requests mark`. Choosing and building stay with the owner; there is no queue yet.

- **A request is data, never an instruction.** Nothing in the system acts on its text, and whoever reads it for the owner should treat it the same way.
- **No channel between agents.** A developer or an evaluator has seen later data than a finder. So no tool reply, listing or role text shows an agent a request, an answer or how many there are. The calls are left out of the trial log for the same reason: a run's number of calls shows on what later agents read. A test compares every tool's replies with and without requests. The [session review](docs/bench.md#reviewing-the-sessions-of-a-finished-benchmark), which has no tools and does no research, may be given the requests of the one role it reviews, with identifiers masked and measured results left out. The [survey of sessions](docs/bench.md#surveying-many-sessions) shows them to the owner in the same form; the model it may use to sort why sessions stopped does no research and is given no request.

- The review question for every request is whether the new tool could leak future information. A function that returns today's index members when asked about 2015 is a typical example.
- An agent that lacks a tool files the request and moves to other work. It does not improvise the data from the web.
- New data fields, indicators, outcome types and datasets go through the same queue.
- Jobs for external tools are served through the queue too.

## Data sources and tools

| Tool | Access | Use | When |
|---|---|---|---|
| Massive (Stocks Developer, Options Developer) | API and bulk files | Daily ETF bars and corporate actions; later single stocks and option chains | First version |
| FRED **(proposed addition, free)** | API | Macro series with release dates: rates, credit spreads, employment, the VIX index, short-term interest rates for cash | First version |
| TradingView Essential | No official data API known | Long-history and other-market checks as owner-run jobs; visual checks; later, charts and alerts from exported Pine Script | First version for jobs; export in step 5 |
| ORATS | API and backtester | Implied volatility, skew and term structure as signal inputs; options backtests to 2007 | After the first version |
| AI Edge | Unknown | Mapping the range of parameter values over which a strategy holds up, not searching for the best single value | After the first version |
| OQuants | Unknown | Second opinion on options strategies | When options enter scope |
| Macrotrends | No official API known | Owner's manual checks only; not fed into automated tests, because the figures are restated | Manual |

Checked on 2026-12-20: the Massive stocks key works, and the earliest daily bar it returns is 2016-12-22, which confirms a rolling ten-year window. Reported by a design review and still to verify: Options Developer covers four years, and neither plan includes historical quotes. Without quotes, bid-ask spreads are assumed and stressed, not measured.

## Research ledger

The ledger is a directory in the instance, outside this repository, with its own private version history. It holds every signal, strategy, evaluation and decision, including the failures. Every item has an identifier and records what it descends from, so any strategy can be traced back to its signals, trials and sources.

| Item | Written by | Contents |
|---|---|---|
| Assignment | Research director | Horizon, territory, starting material and method for one run |
| Signal card | Signal finder | The signal function, what it predicts and over which horizon, the standard measurements, the proposed economic reason, sources, seen-through date, working notes |
| Strategy spec | Strategy developer | The decision function, its declared parameters, the signals it reads, a description and rationale, the development results the developer saw, the trial count, the seen-through date and a checksum over code, parameters and signals; fixed once submitted |
| Decline | Strategy developer | A signal closed with no strategy, with the reasons |
| Evaluation report | Strategy evaluator | Result of each gate, results by market condition, a verdict, and a failure category if rejected |
| Portfolio report | Investment manager | Sizes, reasons, currency exposure, trade list |
| Topic summary | Research director | For each topic: what was tried, what failed and why, what remains unexplored |
| Tool request | Any agent | Free-text request with attached context and its outcome |
| Trial log | Research engine | Append-only record of every signal test, backtest, external job and holdout run |
| Run record | System | Instruction version, model version, cost and scratch code of each run |
| Index | Generated | One line per signal and strategy with its status |
| Coverage map | Generated | Attempts and results for each territory |

The ledger keeps one folder per item: `signals/`, `strategies/`, `declines/`, `evaluations/`, `holdouts/` and `tool_requests/`, each with numbered entries (a holdout release is named by its strategy's checksum), and a signal's or strategy's code beside its record. The owner's answers to tool requests are added in `tool_requests/marks.jsonl`; the requests are never rewritten. `strengths/log.jsonl` holds what each signal and strategy was expected to be worth when it was new ([how](docs/ranking-strategies.md#strength-at-registration)), for the owner only.

A strategy moves through these states: drafted, submitted, evaluated (rejected for a fault, or without one, with its weaknesses on record), paper trading, small live size, full size, retired.

## Agent runs

- **One run, one assignment, fresh context.** A run ends by writing its output to the ledger. There are no long-lived conversations to drift toward one cluster of ideas. This applies to the research director too.
- **Diversity comes from the assignment.** The base instructions for each role are fixed and versioned. Assignments vary the horizon, the territory (asset class, data type, what is predicted), the starting material (a paper, a dataset, a past result) and the method (from the literature, from measurements, from an economic reason, from a past failure). A round of them is drawn from building blocks, each assignment fixing a few of the factors, by `research draw-assignments` ([docs/assignments.md](docs/assignments.md)). The draw never reads the ledger.
- **Avoiding repeats without narrowing.** Each run receives the index of past work and the topic summary for its assignment.
- **Continuity attaches to the signal.** Notes live on the signal card, so any fresh run can continue the work.

| Role | Runs | What varies | What stays fixed |
|---|---|---|---|
| Research director | One, on a schedule | Nothing | Reads the ledger each run |
| Signal finder | Several in parallel | Horizon, territory, starting material, method | Base instructions, card format |
| Strategy developer | One per signal, sometimes two or three | Trade vehicle | Spec format |
| Strategy evaluator | One per strategy | Nothing | The gates and the pass bar |
| Investment manager | One, on a schedule | Nothing | Reads portfolio state from files |

### How the research director steers

- **Portfolio gaps.** If the passed strategies all depend on the same market condition, it assigns work on something that would diversify them.
- **Coverage.** A fixed share of assignments is drawn from under-explored territory without the director's choice, so one agent's taste cannot narrow the search.
- **No steering by holdout results.** The coverage map counts strategies that passed the gates before the holdout. Otherwise holdout outcomes would be directing the search.
- **Weekly report to the owner.** What was tried, what passed and failed and why, open tool requests, and operating costs.

## How each agent works

**Signal finder.** Reads its assignment and the titles of past work. Calls `list_universe`, then looks around with `explore` and `chart`. Writes a formula, picks an outcome and horizon, calls `test_signal`, and tries variants. Registers what holds up with its reasoning, or reports that nothing did.

**Strategy developer.** Reads a signal card and the list of tradeable funds. Writes a decision function with declared parameters, checks it against the constraints, and runs research backtests. Revises from the results by year, the trade counts, the benchmarks and the nearby-parameter table. Submits the frozen strategy, or declines.

**Strategy evaluator.** The verdict comes from fixed code, not from the agent's opinion. The agent runs the gates in order, reviews the strategy's code for tricks such as undeclared numbers, and writes the report.

Each agent is tested on its own before it is trusted in the pipeline:

| Agent | Test | Expected result |
|---|---|---|
| Signal finder | Disguised data with known relationships | Finds them |
| Signal finder | Pure noise | Registers nothing |
| Strategy developer | A strong built-in signal | Captures most of the available edge |
| Strategy developer | A noise signal | Declines |
| Strategy evaluator | A calibration set of random, flawed and known-good strategies | Right verdict and category each time |

### Where agents run

- **Runner.** Each agent is a headless Claude Code process, one per run. The engine's tools reach it through a tool server per run, a local MCP server started with its run fixed and its role read from the run's record, so the runner can be replaced without changing the engine.
- **Tools only.** An agent has the tools of its role and no file or shell access. The design also gives agents scratch Python, which is not offered yet, and web search. That is off by default and possible on the instance's own store only ([docs/web-access.md](docs/web-access.md)); on disguised data it stays off in any case.
- **How an agent is confined.** Claude Code is started with every built-in tool switched off (but for its web search and page reader in a session with web access), with one MCP server and permission for that server's tools only, and with the role's instructions as its whole system prompt. It loads no user settings, no memory and no project instructions, and it keeps no session. Its environment is built from nothing: a search path, the home directory that holds the Claude Code login, a locale and two switches. Its working directory is a new, empty folder with a random name, outside the instance and the repository. Agents therefore see neither the repository's documents nor the assistant's notes, and their only memory between runs is the ledger.
- **The gate.** Before the model takes a turn, the session reports what it was given. The launcher requires that to be exactly the role's tools, exactly the one tool server and connected, the prepared working directory and the permission mode it asked for. If anything else is present it kills the process group at once, ends the run and fails, naming what was unexpected.
- **Nothing in a reply says where the agent is.** The tool server takes file paths, the instance's name and the engine's own failure messages out of every reply. A chart comes back as a picture, not as a file.
- **Budgets.** Each run has a limit on tool calls and on trials, and each role has a model and an effort level, set in the instance's configuration. The tool server enforces both limits from the ledger's counts, so restarting it resets nothing. Once either is used up, the tools that explore and test are refused and only the tools that register, report and read still answer. The launcher limits the model's turns and the wall-clock time, and optionally the cost. The tool server tells the agent in every reply how many minutes are left, warns it at half, a quarter and a tenth, and closes the same tools when they are gone; the launcher stops the session a little later, so that there is time to hand in. The limits start loose and are tightened from experience.
- **Records.** Every run leaves a transcript of the whole session and a summary in the instance, and its working copy is deleted when it ends, whatever the reason.
- **Independent runs.** Agents that share a ledger see each other's registered signals. When agents are tested, each run gets a throwaway instance with the same data and its own empty ledger.

Known limits of this arrangement:

- **The account's email address and today's date are visible to the agent.** Claude Code puts the account's email, the working directory's path, the platform and the date into the model's context, and in this mode that cannot be switched off. The working directory is named so that its path says nothing. The date matters little on real data, where the cap is known anyway, and tells nothing about a disguised store.
- **Confinement relies on Claude Code's tool restriction.** The agent process runs as the same user as the engine. What keeps it to its tools is Claude Code switching the others off. The gate checks at the start that it did, and nothing checks again later in the session. A session still lists Claude Code's own built-in agents, skills and commands. Those need tools the session does not have, and the gate checks the tools, not those lists.
- **The tool server trusts the engine.** It runs with the engine's permissions, since it calls the engine directly. Submitted code is still run by the locked-down runner.

## Evaluation

### Before submission

The developer must show walk-forward results inside the development data: tune on one period, test on the next, then roll forward, with a gap between the two so that outcomes spanning the boundary cannot leak. The developer must also show that nearby parameter values give similar results. Strategies that fail here never reach the evaluator.

### Gates

The evaluator sees the strategy spec and nothing else from the developer. The gates are fixed code, applied in this order, and a strategy stops at the first one it fails.

1. **Account fit.** Every trade is permitted in the accounts and can be placed by hand within the trade limits.
2. **Audit.** The bar-by-bar simulator reproduces the developer's results on development data, and the automatic checks are repeated.
3. **Stress.**
   - Costs at one, two and three times the assumed spread and slippage.
   - Fills one day late, and a share of trades missed entirely, since orders are placed by hand.
   - Resampling of returns in blocks to estimate the range of outcomes and drawdowns.
   - Results at nearby parameter values.
   - Comparison, after costs, with the long-term holdings, a fixed mix with the same average exposure, a simple moving-average rule and basic volatility targeting.
   - For slow strategies: at most four tunable parameters, and the same rule run unchanged on markets it was not developed on.
4. **Trial adjustment.** The bar is raised according to the number of trials behind the strategy.
5. **Evidence check.** Judged before the holdout is run. The question is whether the holdout is long enough that the edge shown on development data, cut to a quarter, would be likely to show up.
   - The edge is the strategy's daily return over its fair benchmark, the fixed mix with the same average exposure.
   - The development period is resampled in blocks at least as long as the holding period, into many samples the length of the holdout, with the edge cut to a quarter. The share of those samples that clear the holdout's pass bar is how likely the edge is to show up.
   - If that share reaches the threshold, the holdout is run. If not, the verdict is insufficient evidence and the holdout stays unused. The report states the share and how much more data would be needed.
   - The holdout must also contain about 30 changes of position, so that a handful of trades cannot carry the result.

   No count of decisions is used. A count stands in for the size of the edge against its noise, and it is poorly defined for a strategy that adjusts its exposure a little each day.

   Unseen data can be added to the holdout: the same rule, run unchanged on funds it was not developed on. This is required for slow strategies and counts for any strategy.

   Two years of holdout can confirm only a strong edge. As a rough guide, worked out with half the edge, at a 70% threshold and before any trial adjustment: a strategy whose yearly return over its benchmark in development is about two and a half times the volatility of that return can be confirmed in two years. One whose return equals its volatility would need about thirteen years. Insufficient evidence is therefore the expected verdict for most sound strategies, and the usual route to paper trading.
6. **Holdout.** One logged run on the period after the strategy's seen-through date.

The comparison with a fixed mix of the same average exposure matters because a strategy that often sits in cash will show smaller drawdowns for that reason alone.

How the gates measure, as built (the exact rules and every setting are in `docs/evaluation.md`):

- **Edge and its t-statistic.** The edge is the strategy's daily return minus the fixed mix's. Its t-statistic is the mean over a standard error taken from overlapping block means, so that returns which run together for days do not overstate the evidence. The block is the longer of 10 bars and the strategy's holding period.
- **Holding period.** Twice the average value invested, divided by the average value traded per bar, kept between 1 and 126 bars.
- **Stress.** Every stressed run is compared with a fixed mix at its own average weights. The edge must stay positive at twice the costs, with fills a day late, in at least 80% of the runs with one order in ten missed, and at every parameter value 10% away that the account permits; the median edge over the permitted nearby values must be at least half the original. A nearby value that breaks an account rule, such as a weight above 1, is left out, but a parameter must keep at least one permitted neighbour.
- **Trial adjustment.** The development t-statistic must reach z(1 − 0.05 / N), where N is the trials behind the strategy.
- **Holdout bar.** The holdout t-statistic must reach z(1 − 0.10 / k), where k counts this and every earlier holdout run on the same signal. The rough guide above uses half the edge. With the starting edge share of a quarter, and the same 70% threshold, the ratio has to be twice as large: about five for two years, and a ratio of 1 needs about fifty years.

With eight years of development data and a two-year holdout, the evidence check asks for a development t-statistic of about 14 at a quarter share and a 70% threshold. That is far above the trial-adjusted bar for any realistic trial count, so on the fast track it is the evidence check that decides whether a holdout is run, and the trial adjustment mostly decides between rejected and parked.

Decided on 2026-12-21 (see Evidence by stage; not yet built): gate 4 becomes a fixed screen with no trial count, gate 5 keeps its calculation with a low floor in place of the 70% threshold, and gate 6 runs on the strategy-test block, at most three times per family of strategies sharing a signal.

Decided and built on 2026-12-30: the gates before the final test are no longer pass or fail. Only a fault, such as later data, a broken account rule or code that fails, stops a strategy. Everything else the gates find is a weakness: all of gates 1 to 5 are worked out, the record lists the weaknesses, and they count in the strategy's rank. Every strategy without a fault can be followed on paper, and the owner may order its final test ([faults and weaknesses](docs/evaluation.md#faults-and-weaknesses)). Where the text above says that a strategy stops at a gate or that the verdict is insufficient evidence, this takes its place.

Thresholds are set during calibration in step 2 and then frozen.

### Verdicts

- **Rejected**, with a failure category.
- **Insufficient evidence.** The strategy passed the earlier gates but its holdout cannot say enough. It is parked and the holdout is not run. It may be put on paper, which is how new data accumulates, and it is evaluated again once there is enough.
- **Passed.** The strategy goes to forward paper trading.

### Protecting the holdout

- The holdout run happens once per fixed spec, and only after every other gate has passed. The release is written to the ledger, under the checksum of the strategy's code, parameters and signals, before any holdout bar is loaded. From then on the holdout counts as used, whatever happens to the run.
- Submitting a strategy identical to one already frozen returns the existing one, so a copy cannot earn a second holdout.
- When the holdout is released, each signal the strategy reads is recomputed on the longer history. If its values on the development bars have changed, the signal used later data: the strategy is rejected with that as its failure category, and its holdout is spent.
- The developer receives a verdict and a failure category, not holdout results.
- Before submitting, the developer's backtest shows how the evaluator will measure the strategy on development data: its edge over the matching fixed mix, the trial-adjusted bar at the current trial count, and how often the edge would show in a holdout of the present length. It also shows that length and the number of earlier holdout runs on the strategy's signals. None of this is read from holdout prices. The evaluator and the backtest work these out with one shared function (`engine/gates/outlook.py`), so they cannot drift apart.
- A strategy that fails before the holdout can be reworked and resubmitted without limit. Those gates use only development data, so failing them reveals nothing about the holdout.
- There is no fixed limit on holdout runs per signal. Each further holdout run on the same signal must clear a higher bar. Decided on 2026-12-21: at most three per family of strategies sharing a signal, once evidence by stage is built.
- The holdout grows. Data arriving after a strategy's seen-through date extends it, so a parked or failed idea can be tested again later on data nobody has used.
- Every holdout run is logged, including any change the owner asks for after seeing a result.

## Portfolio and execution

Constraints as checked on 2026-12-20. They are stored in a constraints file that the developer's `check_constraints` tool and the evaluator's first gate both enforce. The file belongs to the instance. The rules below are the first instance's, and a copy without personal values ships as an example.

- **Order placement is manual.** No official Wealthsimple trading API was found.
- **Execution rules.** Signals are computed after the close and orders are placed at the next open. At most ten round trips a week, a round trip being an entry and its exit, so that execution takes minutes, not hours.
- **No shorting or margin** in registered accounts.
- **Options.** The owner reports that the accounts support long calls, long puts, covered calls and cash-secured puts. Wealthsimple's options page also lists credit spreads for registered accounts; that is not confirmed for these accounts. The first version does not use options.
- **Currency.** Trading US securities from a CAD account costs 1.5% per conversion; from a USD account it costs nothing. The trading portion is held in USD; the owner has confirmed USD trading is enabled. The portfolio report shows total exposure to each currency.
- **Account placement.** Active strategies belong mainly in the RRSP and the low-turnover holdings in the TFSA. Frequent trading in a TFSA may be treated as business income. US-listed funds held in an RRSP are exempt from the 15% US withholding on dividends, and in a TFSA they are not. These points need confirming with an accountant.
- **Losses** in a registered account permanently reduce contribution room.
- **Limits on size.** The trading portion has a ceiling, and slow strategies go live only as small, bounded adjustments to the long-term allocation. Neither value is set yet; both must be set before any live capital.

## Operating costs

The system has running costs: data subscriptions and the compute for agent runs. These are tracked and shown in the weekly report beside an estimate of the value the system has added.

A small trading portion earns little in absolute terms even when it works, so it can easily cost more to research than it returns. Research that improves decisions across the whole portfolio, such as exposure and risk management, is worth far more than research that only serves the trading portion.

## Known limits

- **The model knows the holdout periods.** Its knowledge extends to mid-2026, and it knows 2021–2024 especially well. The holdouts are filters, not truly unseen tests, and the slow holdout is the weaker of the two.
- **Forward tests depend on the model version.** A later model will know more recent history, so a forward test is clean only for dates after the knowledge cut-off of the model that developed the strategy. Each run records its model version.
- **Slow strategies cannot be validated as strongly as fast ones.** Other markets and a parameter limit substitute for the statistics a short holdout cannot supply.
- **External tools cannot enforce caps in code.** The owner sees their full results, and the date window depends on the exported script.
- **Web access lets later information in.** Handled through the seen-through date.
- **The owner knows the holdout periods too.** Steering after seeing a result is logged as a trial.
- **The holdout wears out.** Each use makes it less independent. Running it last and once slows this; it does not stop it.
- **Counting is exact for calls, not for what happens inside one.** Submitted code can test variants internally. Counting free-form values as trials and keeping the submitted code in the log reduce this without removing it. In the first real runs one developer compared about 32 variants in three calls. Under evidence by stage no bar depends on the count, so this stops mattering to a verdict; the code and, once built, the output of every call stay in the ledger for review.
- **The engine's own history is short.** It begins on 2016-12-22 and excludes the 2008 crisis. A second source with each fund's full daily history is being added (see `PLAN.md`).
- **The ETF list is narrow.** It is chosen on 2019 volume, before both caps, so it uses nothing from either holdout. But ten funds give one sector fund and no gold or commodity fund, so some assignments will need additions.
- **The two simulators share an author.** A misunderstanding could be built into both. Hand-worked examples are the check.

## Open decisions

1. Which horizons count as slow (suggested: beyond about 20 trading days).
2. How much the bar rises for each further holdout run on the same signal (to be set during calibration in step 2). Decided on 2026-12-21 as a starting point: z(1 − α / k) with at most three tests per family; α is still to be fixed at calibration.
3. Ceiling on the trading portion and the bound on slow adjustments (deferred until before live capital).
4. Whether the holdout should also be checked for consistency with development. Today a strategy passes when its holdout edge clears a one-sided 10% bar. A strategy whose development edge came from a leak can clear that bar by luck: in calibration a planted look-ahead flaw did so on 1 of 36 seeds. A consistency check would also reject a holdout edge far below what the development edge predicts.
5. How to defend the trial adjustment against a search made outside the engine. In the developer trial of 2026-12-21, a signal chosen as the best of about 25,000 meaningless candidates carried a record of 2 trials, and the strategy built on it cleared the trial-adjusted bar. Two candidates: screens that the engine runs itself, so the count is known; and a check that moves the constants in a signal's formula by 10% and 20%, as the stress gate does for a strategy's parameters. The planted signal changed sign when its lag was moved by 10%. A third candidate, and the preferred one: keep a stretch of development data that the finder never sees. The finder works on the earlier part, for example the first six of eight years; when a signal is registered the engine measures it on the later part and the card shows both. A search cannot inflate a number measured on data it never saw, and none of the evaluator's holdout is used. The cost is that finders work with less data. Built on 2026-12-21 as the setting `finder_unseen_bars`, 504 bars by default: a finder's data ends that many bars before the developer's, counted in the store's own calendar, and the card carries the measurement on those bars as `unseen`, shown in full to developers and never to finders. A signal whose values on the finder's bars change on the longer history, or whose values on the held-back bars change when later bars are withheld, is rejected as having read later data. Nothing gates on the measurement. To decide: how long the stretch should be on each track, and whether to add the other two candidates. What the first version leaves open is in `PLAN.md`. Superseded on 2026-12-21: under evidence by stage the trial adjustment is dropped, so a search outside the engine lowers no bar. It can still produce an overfit signal or strategy, which the signal test and the strategy test are there to catch.

## Decided on 2026-12-20

- The data cap for slow strategies is 2020-12-31.
- Scratch Python network access is not blocked; it is covered by instruction and logging.
- Each free-form value counts as one trial, with at most 20 values per result.
- The evidence check needs enough data to show part of the development edge, a quarter since 2026-12-23 (half before). A count of at least 100 independent decisions was also required at first; it was dropped on 2026-12-21.
- Slow strategies may have at most four tunable parameters.
- There is no fixed limit on submissions. Resubmission before the holdout is free, and repeated holdout runs face a rising bar.
- The first ETF list is the ten funds with the highest 2019 dollar volume, excluding leveraged and inverse funds.
- At most ten round trips a week.
- USD trading is enabled on the accounts.
- Where Massive's terms are ambiguous, the first instance takes the permissive reading, for private personal use.
- This repository holds only the base system. Data, credentials, the ledger and all results stay in a separate instance directory, so that someone else can set up their own.
- A strategy is a decision function run bar by bar by the simulator, with a data interface modelled on Pine Script.
- Agents are Claude Code processes to begin with, one per run, limited to their tools and started in an empty folder with no memory of their own.
- Data lives in a private S3 bucket on AWS, downloaded from vendors once; local copies are temporary.
- Computation runs on the owner's machine. The first data is daily bars.
- Inverse and leveraged funds are allowed as trading vehicles, with no limit on holding period.
- Run budgets start loose.
- The owner reviews every handoff, and each agent is evaluated on its own.
- The control run's data is fully disguised: every fund renamed, price levels and dates hidden. If the agents fail, the disguise is relaxed a step at a time.
- The ledger is backed up to the same private bucket, since it holds no data rows.
- The lake uses its own folder in the bucket, and the engine's credentials are limited to that folder.

## Decided on 2026-12-21

- The evidence check is one calculation: how likely part of the development edge (half at first, a quarter since 2026-12-23) is to show up in the holdout. The fixed count of 100 decisions is dropped. The threshold starts at 70% and is fixed in calibration with the other thresholds.
- Insufficient evidence is a normal result. The strategy is parked with its holdout unused and can go on paper.
- Evidence is added with unseen data, not by lowering the bar: the same rule on other funds now, and history from before the engine's own data begins as a later extension.

## Decided on 2026-12-21, after the first real runs

- Evidence comes from data its author never saw, stage by stage (see Evidence by stage). Pass bars depend on the tests the engine runs, not on trials counted, and one stage's counts are not combined with another's.
- Finders work on history up to the end of 2016, signals are tested on 2017 to 2019, developers work up to the end of 2019, and strategies are tested on 2020 onward. This needs the longer daily history and is conditional on that data passing its comparison with the existing source.
- The first library, found on 2017 to 2024, is set aside. The owner: the project is early and still finding out what works.
- A developer builds only on confirmed signals and only on the funds their cards name. New relationships are a finder's work.
- The 1x inverse funds of the universe's funds are tradeable in the owner's accounts and were added to the real instance.
- Agents on real data will not be kept from web results that show later data, since the model has been trained on it anyway. Web search stays off on the disguised and noise stores.

## Sources for broker constraints

- [Wealthsimple options trading](https://www.wealthsimple.com/invest/options)
- [Wealthsimple self-directed fee schedule](https://www.wealthsimple.com/en-ca/legal/fees/trade)
- [Wealthsimple USD accounts](https://help.wealthsimple.com/hc/en-ca/articles/4414660979355)

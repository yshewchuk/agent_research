# Architecture

A multi-agent research system that finds, develops, evaluates and sizes trading strategies for registered Canadian accounts (RRSP and TFSA) held at Wealthsimple. The intended portfolio is mostly long-term holdings that need little management, plus a smaller short-term trading portion, with the split between them set by a tested regime rule.

Status as of 2026-12-20: design only, nothing is built. Items marked **(proposed)** have been suggested but not yet confirmed by the account owner. See [PLAN.md](PLAN.md) for the build order.

## Design principles

1. **The evaluator decides what the system is worth.** Generating ideas is cheap. Telling a real edge from an overfit one is the hard part, so the evaluator is built first and held to a fixed standard.
2. **Rules are enforced in code, not in instructions.** Date caps, account constraints and logging live in the data service and the launcher. An agent cannot talk its way past them.
3. **Agents are disposable; the ledger is the memory.** No conversation outlives its task. Everything the system learns is written to files under version control.
4. **Everything tried is counted.** More attempts mean more results that look good by chance. The pass bar depends on the total number of attempts across all agents.
5. **Backtests filter; forward results decide.** No strategy gets capital on historical results alone.
6. **A person places every order.** The system produces a trade list. It never has access to the brokerage account.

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
    M -->|"allocation memo, trade list"| H["Owner: review, place orders"]
    F & D & E & M -->|"data calls"| S["Data service"]
    F & D & E & M -->|"tool requests"| T["Tool request queue"]
    T --> B["Builder session, owner approval"]
    B --> S
    V["Massive, ORATS, FRED"] --> S
```

## Roles

| Role | Job | Produces |
|---|---|---|
| Signal finder | Searches for predictors of future market states: price direction, volatility, volume, relationships between assets, reactions to events. Does not decide how to trade them. | Signal card |
| Strategy developer | Turns one or more signals into a tradeable strategy: which tickers, which vehicle (shares, options, leveraged funds), entry, exit and sizing rules. Optimizes only on data up to the end of 2024. | Strategy spec |
| Strategy evaluator | Rebuilds the strategy from the spec alone, tests it on the full history, and applies a fixed set of checks. | Evaluation report |
| Investment manager | Sizes passed strategies, combines them with the long-term holdings, checks diversification and account constraints, applies the regime rule. | Allocation memo and trade list |

Two supporting roles are not research agents:

- **Builder.** A separate session that implements data functions and tools requested by the agents. A research agent never builds its own data tools, because that would let it rewrite the controls that apply to it.
- **Owner.** Reviews handoffs, approves new tools, runs the tools that have no API, and places orders.

## Access model

| Role | Market data | Web reading | Python sandbox |
|---|---|---|---|
| Signal finder | Functions only, capped at 2024-12-31 **(cap proposed)** | Yes | Yes |
| Strategy developer | Functions only, capped at 2024-12-31 | Yes | Yes |
| Strategy evaluator | Functions only, full history | Yes | Yes |
| Investment manager | Evaluation reports, return series of passed strategies, current market data | Yes | Yes |

The finder cap is proposed because a signal selected using 2025–2026 data contaminates the holdout before the developer starts.

### Data service

No agent holds a vendor API key or reads raw data files. All market data comes from a local data service through a small set of functions.

- The service holds the keys, pulls from the vendors once, and stores a local snapshot. The same call returns the same data every time, so results are reproducible.
- The role is set by the launcher when a run starts, not passed by the agent. The service clamps every request to that role's date cap.
- Corrections are made once, in the service: split and dividend adjustments, delisted tickers, fundamentals as originally reported and not as later restated.
- Every call is logged with the run, role and arguments.
- Functions are callable from inside the sandbox and return whole tables **(proposed)**. Data does not pass through the agent's conversation.

Functions are few and broad. They fetch data; the agent's own code does the analysis. Planned first set (names may change in step 1):

| Function | Returns |
|---|---|
| `get_prices` | Adjusted bars for a list of tickers |
| `get_option_chain` | Option quotes for an underlying on a date |
| `get_volatility_history` | Implied and realized volatility series |
| `get_fundamentals` | Financial statement items as known on a given date |
| `get_macro_series` | Economic series such as rates and employment |
| `list_universe` | Tickers that existed and traded on a given date |
| `run_backtest` | Results for a submitted strategy spec; always logged as a trial |

### Sandbox

Each run gets its own Python sandbox for analysis. Code in the sandbox can reach the data service and nothing else on the network **(proposed)**. Without this, sandbox code could download 2025–2026 prices and tune against them, which the date cap exists to prevent.

### Web research

Agents can search and read the web. Other people's published work is a main source of ideas, especially early on. Web reading is a separate tool from the sandbox: it returns text to the agent, not files to the code.

Anything published in 2025–2026 was partly selected because it worked in those years. Each signal card therefore records its source and publication date **(proposed)**. A signal from a post-2024 source gets less credit for passing the 2025–2026 test and must prove itself in forward paper trading.

### Tool requests

Each agent has a function that takes free text describing a tool it needs. The system attaches the run, the role and the signal being worked on. Requests are prioritized, built by the builder and approved by the owner.

- The review question for every request is whether the new function could leak future information. A function that returns today's index members when asked about 2015 is a typical example.
- An agent that lacks a tool files the request and moves to other work. It does not improvise the data from the web.
- Tools without an API (see below) are served through the same queue: the agent files a job and the owner runs it and returns the results.

### Data sources and tools

| Tool | Access | Intended use | To verify in step 1 |
|---|---|---|---|
| Massive (Stocks Developer, Options Developer) | API | Main source for share and ETF prices; cross-check for options | History depth on each plan, rate limits, terms for local storage |
| ORATS | API and backtester | Options and implied volatility history; options backtests | API access and history on the current plan |
| FRED **(proposed addition, free)** | API | Macro series | None |
| Macrotrends | No official API known | Owner's manual check of fundamentals | Whether any export is permitted |
| TradingView Essential | No official data API known | Owner's visual checks | None |
| AI Edge | Unknown | Parameter sensitivity studies | Whether it can be driven by a program |
| OQuants | Unknown | Options backtests and trade structures | Whether it can be driven by a program |

Building strategies on one vendor and re-testing them on another catches data errors, so the evaluator should use a different options source from the developer where the plans allow.

## Research ledger

The ledger is a directory under version control. It holds every signal, strategy, evaluation and decision, including the failures.

| Item | Written by | Contents |
|---|---|---|
| Assignment | Queue | Territory, starting material and method for one run; instruction version |
| Signal card | Signal finder | What predicts what, over which horizon, the evidence, the proposed economic reason, source and publication date, working notes |
| Strategy spec | Strategy developer | Complete, unambiguous trading rules; fixed once submitted |
| Evaluation report | Strategy evaluator | Result of each check and a verdict |
| Allocation memo | Investment manager | Sizes, reasons, trade list |
| Tool request | Any agent | Free-text request with attached context and its outcome |
| Trial log | Data service | Append-only record of every backtest and every holdout evaluation |
| Index | Generated | One line per signal and strategy with its status |
| Coverage map | Generated | Attempts and survivors for each territory |

A strategy moves through these states: drafted, submitted, evaluated (rejected, returned once for a stated flaw, or passed), paper trading, small live size, full size, retired.

## Agent runs

- **One run, one assignment, fresh context.** A run ends by writing its output to the ledger. There are no long-lived conversations to drift toward one cluster of ideas.
- **Diversity comes from the assignment.** The base instructions for each role are fixed and versioned. Assignments vary the territory (asset class, data type, horizon, what is predicted), the starting material (a paper, a dataset, an oddity in the data) and the method (from the literature, from data anomalies, from an economic reason, from a past failure).
- **Avoiding repeats without narrowing.** Each run receives the one-line index of everything already tried, and full detail only for items related to its assignment.
- **Steering.** The coverage map directs most new assignments to under-explored territory and some to territory that has produced survivors.
- **Continuity attaches to the signal.** Notes live on the signal card, so any fresh run can continue the work.

| Role | Runs | What varies | What stays fixed |
|---|---|---|---|
| Signal finder | Several in parallel | Territory, starting material, method | Base instructions, card format |
| Strategy developer | One per signal, sometimes two or three | Trade vehicle | Date cap, spec format |
| Strategy evaluator | One per strategy; a second independent rebuild before any capital | Nothing | The checks and the pass bar |
| Investment manager | One, on a schedule | Nothing | Reads portfolio state from files |

Several agents reaching the same signal count as one finding. They share a model and a dataset, so agreement is not confirmation.

## Evaluation

The evaluator sees the strategy spec and nothing else from the developer. Its checks are fixed code applied identically to every strategy:

1. **Clean rebuild.** Reimplement from the spec and reproduce the developer's results on data to the end of 2024. A mismatch means the spec is ambiguous or the result is wrong.
2. **Holdout.** Run on 2025–2026 data the developer never had.
3. **Costs.** Apply realistic commissions, spreads and slippage, then stress them.
4. **Resampling.** Monte Carlo reordering and resampling of trades to estimate the range of outcomes and drawdowns.
5. **Parameter stability.** Nearby parameter values should give similar results.
6. **Trial adjustment.** Raise the bar according to the total number of attempts in the trial log.
7. **Benchmark.** Compare with the long-term holdings after costs.
8. **Account fit.** Confirm every trade is permitted in the accounts.

Thresholds are set during calibration in step 2 and then frozen.

Protecting the holdout:

- The developer receives a verdict and a broad reason, not detailed holdout results.
- Each signal has a small, fixed number of submissions.
- Every holdout evaluation is logged, including any change the owner asks for after seeing a result.

## Portfolio and execution

Constraints as checked on 2026-12-20; they are stored in a constraints file that the evaluator and manager both enforce.

- **Order placement is manual.** No official Wealthsimple trading API was found. Strategies should decide daily or slower and hold few positions.
- **No shorting or margin** in registered accounts.
- **Options.** Wealthsimple's options page lists long calls, long puts, covered calls and credit spreads for registered accounts. Other Wealthsimple pages mention secured puts and multi-leg strategies. The actual permissions on these accounts still need to be confirmed.
- **Currency.** Trading US securities from a CAD account costs 1.5% per conversion; from a USD account it costs nothing. The trading portion should be held in USD.
- **Tax.** Frequent trading in a TFSA may be treated as business income. Losses in a registered account permanently reduce contribution room. Both points need confirming with an accountant.
- **Regime rule.** The split between long-term holdings and trading is a rule that goes through the evaluator like any strategy, within a fixed ceiling. The ceiling is not yet set and must be set before any live capital.

## Known limits

- **The model knows the holdout period.** The language model's own knowledge extends to mid-2026, so 2025–2026 is a filter, not a truly unseen test. Only forward results are clean.
- **Web access lets later information in.** Handled by recording sources and weighting forward results.
- **The owner knows the holdout period too.** Steering after seeing a result is logged as a trial.
- **The holdout wears out.** Each use makes it less independent. Limited submissions and coarse feedback slow this; they do not stop it.
- **Options history may be short.** If the Massive options plan covers only a few years, the developer has little options data before the 2024 cap.

## Open decisions

1. Cap the signal finder at 2024-12-31 (proposed).
2. Sandbox code has no network access apart from the data service (proposed).
3. Record source and publication date on signal cards (proposed).
4. Number of submissions allowed per signal (suggested: two).
5. Ceiling on the trading portion (deferred until before live capital).
6. How the sandbox is implemented (to settle in step 1).

## Sources for broker constraints

- [Wealthsimple options trading](https://www.wealthsimple.com/invest/options)
- [Wealthsimple self-directed fee schedule](https://www.wealthsimple.com/en-ca/legal/fees/trade)
- [Wealthsimple USD accounts](https://help.wealthsimple.com/hc/en-ca/articles/4414660979355)

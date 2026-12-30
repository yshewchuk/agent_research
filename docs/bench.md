# The bench: trying a change to an agent

`research agent bench` tries a change to an agent's texts, assignments or settings on made-up
markets before it reaches a real instance. It builds markets whose contents are known,
runs the same number of finders on each under one set-up or two, sorts every signal they
registered and writes one scorecard. Use **`--suite basic`** (the default) for a quick check,
**[`--suite graded`](#the-graded-suite)** for a graded multi-effect suite with built-in
cross-scorecard comparison, **[`--suite sources`](#the-sources-suite)** to test finders with
and without made-up series (rates and per-fund implied volatility) beside price effects,
**[`--suite marketwide`](#the-marketwide-suite)** to do so with market-wide volatility indices and the
days to and since scheduled events,
**[`--suite stocks`](#the-stocks-suite)** to test them with and without the `stock_group` tool,
**[`--suite hard`](#the-hard-suite)** to measure conditional and
trap-resisting discovery across markets, **[`--suite questions`](#the-questions-suite)**
to test filters, event paths, exit conditions, skewed payoffs and group rankings,
**[`--suite developer`](#the-developer-suite)** to benchmark strategy developers on made-up
markets with registered signals, **[`--suite earlier-work`](#the-earlier-work-suite)** to do so where
the ledger already holds earlier strategies, **[`--suite developer-deep`](#the-developer-deep-suite)** where
combining signals, a stop or a second signal pays in half of the markets and costs in the other half, or
**[`--suite developer-mixed`](#the-developer-mixed-suite)** for a last check in one realistic market with a mixed ledger.
`engine/agents/bench.py` runs all eleven suites. The generators are `bench_market.py`,
`graded_market.py`, `sources_market.py`, `marketwide_market.py`, `stocks_market.py`, `hard_market.py`, `question_market.py`,
`developer_market.py`, `earlier_market.py`, `deeper_market.py` and `mixed_market.py`, and `scoring.py` (with `graded_scoring.py`, `sources_scoring.py` for sources,
marketwide and stocks, `question_scoring.py`, `developer_scoring.py`, `earlier_scoring.py`, `deeper_scoring.py` and `mixed_scoring.py`) scores the runs.

## Running it

```sh
uv run research agent bench --out ~/bench/longer-search \
    --setup current=~/research-instance --setup new=~/bench-setups/longer-search --runs 5
```

A set-up is a folder laid out like an instance that holds only what differs from the
repository's templates:

| in the folder | what it changes |
|---|---|
| `roles/*.md` | role texts |
| `assignments/*.md` | assignments and method paragraphs |
| `config/budgets.yaml` | the run budget, the models and the effort levels |
| `config/agents.yaml` | how the agent is started |
| `config/runner.yaml` | the sandbox. It is prepared, or checked, once for each set-up before the first session |
| `bench.yaml` | optional: `assignment`, `variants` (such as `[a, b, c]`), `provider`, `model`, `effort`, `max_turns`, `research` (a mapping of settings in `config/research.yaml` to change), and for `--suite sources` and `marketwide`, `series` (`true`, `false`, or a list of series names or sources), and for `--suite developer-deep` and `developer-mixed`, `market` (settings of the markets of [the one](#the-developer-deep-suite) and [the other](#the-developer-mixed-suite)). For `--shared-record`: `assignments` and `models`, both lists ([below](#sessions-that-share-a-record)) |

- An instance's own folder is such a folder. Its texts and those three settings files are taken,
  along with the selected provider's key if needed. The bench supplies the data, ledger and universe.
- `templates` in place of a folder means the templates as they are. They name no model, so give
  `--model`, and they carry the template's sandbox settings (`runtime_dir: auto`, which needs root).
- To compare choosing signals by strength with confirmed signals only, give one set-up
  `research: {strategy_signals: strength}` ([ranking.md](ranking.md#choosing-signals-by-strength)).
  The strengths come from the market's made-up record, by the same code.
- What `bench.yaml` says goes before the matching option of the command. `variants: []` means no method
  paragraphs, whatever the command says.
- Effort is Claude Code's `--effort`: `low`, `medium`, `high`, `xhigh` or `max`. For each set-up,
  `effort` in `bench.yaml` goes before `--effort`, which goes before `efforts.<role>` in the
  set-up's `config/budgets.yaml`; with none of them it is `medium`. The scorecard names it for
  each set-up, and `agent compare` for each side ("not recorded" for an older scorecard).
- To test one change, copy the current set-up's files and change only that. The scorecard
  lists the files in which the two set-ups differ.
- With no `--setup` the bench runs the templates alone.

`--seed` chooses the starting market (default 0), `--runs` the sessions per set-up and market (default 1
for `developer` and `developer-deep`, 6 for `developer-mixed`, 5 for `earlier-work`, 2 for `graded`, 4 for `sources`, `marketwide` and `stocks`, 3 otherwise), `--parallel`
how many work at once, over all markets and set-ups: when a market has no session left to start, the free place goes
to the next one. `--score-parallel` is how much is scored at once in the
[developer suites](#scoring-while-sessions-run). `--no-keep` deletes each run's
throwaway instance and keeps its records. The output folder must be new or empty and outside the
repository. The exit status is 0 when every agent finished, 1 when one did not, 2 when the command
was refused.

**A change to a tool or its reply** is a change to the engine, and both set-ups of one bench use
the engine you run it from. Run the bench once from each checkout with the same seed and
set-up, and compare the two scorecards with `research agent compare FIRST SECOND` (for
`--suite graded`, `--suite sources`, `--suite developer`, `--suite earlier-work`, `--suite developer-deep` or `--suite developer-mixed`) or directly for the other suites. The markets are the same as long as
the generator is unchanged and the suite and options match. Scorecards record the engine commit
and, for `graded`, `sources`, `developer`, `earlier-work`, `developer-deep` and `developer-mixed`, the generator version and seed digest.

### Built markets are kept

A market is a function of its suite, seed and sizes and of the engine's code, so it is built once and kept:

```sh
uv run research agent bench --suite marketwide --out ~/bench/one ...    # builds, and keeps the markets in ~/bench/market-store
uv run research agent bench --suite marketwide --out ~/bench/two ...    # takes them from there
```

- **Where.** `--market-store DIR` names the folder; without it, it is `market-store` beside the output folder. `--market-store none`
  builds every market anew, and so does `--smoke`. The folder holds answers, as an output folder does: it is closed to other users,
  and it must lie outside the repository, the output folder and the set-ups. Agents are given nothing that points to it.
- **When a market is the same.** When suite, seed, sizes, settings, the engine's files, `uv.lock`, the settings files of the templates,
  Python, its packages and the processor are. Any change to a file of the engine builds the markets again, whether it matters to them
  or not. **Role and assignment texts, set-ups, models and numbers of sessions do not count**, so comparisons of those share their markets.
- **A run cannot change a stored market.** It works on a copy in its own output folder, and every file is compared with its checksum
  as it is copied. A market that is damaged or half there is thrown away and built again, and the benchmark says so. Two benchmarks
  that start at the same moment build a market once: the second waits for it.
- **Emptying it.** `rm -r ~/bench/market-store` while no benchmark is building its markets. Nothing else refers to it. Markets made by
  older code are not removed by themselves. A market takes 2 to 10 MB, one of `developer-mixed` 24 and one of `stocks` about 70.
- **Several at once.** `--build-parallel K` builds K markets at a time (default: `--score-parallel`, else a third of the processors),
  each in a process of its own. Memory for K at once is K times the last column, and for the last four suites that of the sandboxes
  their backtests run in, up to four of about 80 MB each:

  | Suite | Processor time a market | Peak memory of its process |
  |---|---:|---:|
  | `basic`, `hard`, `questions`, `graded` | 1 to 3 s | 180 MB |
  | `sources`, `marketwide` | 1 s | 220 MB |
  | `stocks` | 7 s | 450 MB |
  | `developer` | 80 s | 290 MB |
  | `developer-deep` | 210 s | 480 MB |
  | `developer-mixed` | 7 minutes | 550 MB |
  | `earlier-work` | 18 minutes | 430 MB |

  So keeping them matters for `developer`, `developer-deep`, `developer-mixed` and above all for `earlier-work`. With the other suites it saves seconds.

A market from the store is the one that would be built: same data, same answers, same record. Only what differs between any two builds
does so here too: the times in the ledger of a developer market and the names of the runs that made it.

## Choosing a benchmark provider

Claude Code (`claude`) remains the default. To use Chat Completions on a generated market,
set `provider` in the set-up's `config/agents.yaml`. The OpenRouter defaults are shown below.

```yaml
provider: openrouter
api:
  base_url: https://openrouter.ai/api/v1
  key_env: OPENROUTER_API_KEY
  images: false
```

For `openai-compatible`, set `api.base_url` to the provider's API root, including the version. The runner appends
`/chat/completions`. Use HTTPS except on loopback. The default key name for this provider
is `OPENAI_API_KEY`. Use an endpoint you trust with the set-up's texts and tool results.
For Codex on a ChatGPT plan see [below](#codex-on-a-chatgpt-plan).

- `provider` in `bench.yaml` takes precedence over `--provider`, which takes precedence
  over `config/agents.yaml`. Select the model as usual with `bench.yaml`, `--model` or
  the role's model in `config/budgets.yaml`, in that order. Effort applies to Claude Code
  and Codex. API sessions use each model's default reasoning effort.
  To compare two providers, name a provider and model in each set-up's `bench.yaml`.
  The scorecard and `agent compare` identify each side's provider.
- Put the key in the set-up's `.env`. The launcher reads it there and keeps it out of
  the generated instances. The model receives the role, assignment, tool definitions and
  replies. Check custom texts for private information before running.
- Only `agent bench` can use these APIs. A bench can build its own evaluator controls.
  With an API provider it refuses `--evaluator-control`. Both `agent run` and `agent trial`
  refuse API providers on every store, including disguised and noise.
- Use a fixed model id. OpenRouter can [resolve an alias](https://openrouter.ai/docs/api_reference/models).
  If the name differs, the runner checks the public catalog for the id or canonical slug.
  A free model may also return its base id. Other compatible endpoints may append a date
  in YYYY-MM-DD form. The returned id must stay the same throughout the session.
  The summary file `agent_summary.json` records the response model and the hosts in order.
  Its `lost_to_provider` is `true` when the API gave no usable reply, or time ran out while a try had
  failed or no answer had come for five minutes, `false` when the session ended for another reason,
  `null` when that cannot be told.
  Set `api.images: true` for a vision model.
  Otherwise the chart reply says why the picture is absent.
- OpenRouter requests require tool support, deny data collection, request zero retention and
  disable web search. No setting changes that. Fallback routing is off, regional hosts included,
  unless the set-up names hosts.
  Use an account or guardrail set to
  [ZDR only](https://openrouter.ai/docs/guides/routing/provider-selection#zero-data-retention-enforcement)
  to exclude Safety Retention hosts too. Leave account-wide tool plugins off.
- `api.hosts` (OpenRouter only, optional) names the hosts a session's requests may go to, by
  provider slug: `hosts: [deepinfra, novita]`. A request goes to the first, to the next one
  when that fails, and to no other. Without it OpenRouter picks one host for each request. The
  hosts belong to the set-up: rows of a shared record cannot be extended with other hosts.
- The runner keeps the prompt prefix stable for caching. On OpenRouter it also requests
  cache breakpoints for Anthropic, Qwen and DeepSeek. The summary separates fresh input,
  cache reads, cache writes and output. Cost comes from `usage.cost` in dollars. Generic
  endpoints can omit it only without a dollar limit. The limit stops the next request
  once reported spending reaches it. The last reply can exceed it, and a lost reply may
  have been billed. Use a provider-side cap for a hard spending limit.
- Connecting takes at most 10 seconds. A slow response can use the remaining session time.
  On rate limits, dropped connections and short outages, the runner waits 1, 2, 4, 8, 16, 32,
  60 and 60 seconds between attempts, or longer if the Retry-After header asks for it, but
  never more than 60 seconds.
  All waits count toward the session deadline.
- As with Claude Code, a session that reaches a limit of turns, time or cost is scored on what it did.
  Provider errors and failed tool checks leave a session of any provider, Claude Code included, unscored.
  Its records are kept.
  An evaluator failure counts as a missing verdict for its submission. Partial work from
  that session earns no score and adds no missed trick.

### One-session smoke test

In a fresh set-up folder `~/bench-openrouter`, add only a private `.env` with
`OPENROUTER_API_KEY`. From the repository, run

```sh
uv run research agent bench --smoke --setup "$HOME/bench-openrouter" \
    --provider openrouter --model openai/gpt-oss-120b:free --max-turns 3 \
    --parallel 1 --no-keep --out "$(mktemp -d)"
```

This runs one finder on the basic planted market. The [free model](https://openrouter.ai/openai/gpt-oss-120b:free)
costs at most **$0 in model fees**. If no eligible host is available the session fails.
A three-turn run may end at the turn limit and return status 1. The printed output
folder holds the scorecard, transcript and summary.

### Codex on a ChatGPT plan

Provider `codex` runs the sessions with OpenAI's [Codex CLI](https://learn.chatgpt.com/docs/codex/cli),
whose use counts against the limits of a ChatGPT plan. It is for markets made by the bench, like the
APIs above. `agent trial` refuses it on every store, and `agent run` too unless you allow it for
[your own data](#codex-on-your-own-data).

**Set-up.** Install the version the engine was tested with (`npm install -g @openai/codex@0.180.0`; any
other is refused). Make a folder for the login, used for nothing else, and log in to it:

```sh
mkdir -m 700 "$HOME/codex-bench"
CODEX_HOME="$HOME/codex-bench" codex login --device-auth
```

Without `--device-auth` the login opens a browser on this machine. Then name the folder in the set-up:

```yaml
# ~/bench-codex/config/agents.yaml
provider: codex
parallel: 1
codex:
  home: /home/me/codex-bench
```

One session to try it, which may end at the turn limit and then returns status 1:

```sh
uv run research agent bench --smoke --setup "$HOME/bench-codex" --provider codex --model gpt-6.2-sol \
    --effort medium --max-turns 12 --parallel 1 --out "$(mktemp -d)"
```

**What a session is given.** Codex is a coding agent with a shell, file editing, web search, skills and more.
The engine writes a session's whole configuration into a private folder that holds only a link to the login.
Your own `~/.codex` is never read, and a machine with settings in `/etc/codex` is refused. Before the
sessions of a benchmark, a dry run with the same configuration, a made-up login and a stand-in for the
model on this machine catches the first request. If that holds anything but our tools, the role text and
the prompt, or lacks any of it, nothing starts. Each session is then held to the same by Codex's own
record of what it gave the model. Any event that is not one of our tools, a message or reasoning
ends the session unscored. Three tools of Codex's own cannot be taken away: `list_mcp_resources`,
`list_mcp_resource_templates` and `read_mcp_resource`. There is nothing for them to read, and a call to
one ends the session too.

What differs from the other providers: Codex leaves limits such as the longest text out of the tools'
field definitions (the tool server still applies them), puts a line with the time a tool took before each
reply, allows one tool call a turn, and shortens a very long conversation itself.

**What leaves the machine.** The role text, the assignment, the tool definitions and the replies about made-up
markets go to OpenAI, with the account of the login, the versions of Codex and the operating system, and
random session ids. A personal plan has no option to have nothing kept. Whether OpenAI may train on the
content is a setting of the account ("Improve the model for everyone"). OpenAI
[recommends an API key for automation](https://learn.chatgpt.com/docs/auth/ci-cd-auth), not a plan's login.

**Sessions at once.** OpenAI says not to share one login between jobs that run at the same time. Codex renews
a login after about eight days, or when it is about to expire, and each renewal token can be used once. Two
sessions that renew at the same moment send the same token, and the second is refused. In a trial
with a made-up login on this machine all went on with the new login. What OpenAI's service does then is not
known. So sessions start one after another, only one benchmark at a time may use a login, and at most three
sessions run at once. Start with `--parallel 1`. If Codex says that the login is no longer good, log in again.

**Limits.** The time limit, the tool budgets and the most turns work as elsewhere. A turn is one reply of the model. When
the plan's limit is reached, or the service fails, the session is unscored (`lost_to_provider`) and no
further session starts. The report says when the limit starts anew, if Codex says so. If the account has bought credits,
Codex goes on with those.

**Effort and use.** `--effort` and `efforts` in `config/budgets.yaml` apply. A level that the model does not have is
refused. The summary holds the tokens by kind (reasoning is a part of the output), the state of the plan's limits
(`plan_limits`) and `credits`: the tokens at [OpenAI's credit rates](https://learn.chatgpt.com/docs/pricing)
of 2026-12-27. Credits are not dollars and are not added to any cost; the cost of these sessions is left
empty. A reply that was under way when a session was stopped is not counted.

### Codex on your own data

Off unless you switch it on. In the instance's own `config/agents.yaml`:

```yaml
codex:
  home: /home/me/codex-bench
  own_data: true
```

Then name the provider and the model on each run. All other runs stay on Claude Code:

```sh
uv run research agent run --instance "$HOME/my-research" --role finder --store curated \
    --assignment finder_open.md --provider codex --model gpt-6.3-astra --effort medium
```

**What goes to OpenAI**: everything a session sees. That is the role text and the assignment, the names of the
funds, the small tables and charts the tools make from your data, and what the agent reads of the ledger, such as
your recorded signals. No data file goes. A personal plan has no option to have nothing kept. **Check first
that the terms of your data providers allow it**, and whether the account lets OpenAI train on content.

A run is confined, checked and limited like a benchmark's session, with a dry run before it. Only finders and
developers can use it. A login serves one run or benchmark at a time, so start runs one after another. A run
that hits the plan's limit ends with status 1 and `lost_to_provider` in its summary.

## The basic markets

Both markets of a seed share their names, days and every random draw. They differ in the planted
effects and in nothing else. Each has six funds and two reference series that cannot be traded,
under made-up names and numbered days, and 2,750 bars. A finder sees the first 2,000. The engine
measures its signals again on the 750 after them, which is what "confirmed" means here
([measurements.md](measurements.md), "Confirmation").

| effect | what predicts what | how hard |
|---|---|---|
| `lead` | a reference series' level lifts one fund's next open-to-close return (correlation 0.20) and fades over a few bars; scored at horizons 1 to 20 | easy: comparing each series with each fund's next day shows it |
| `pair` | two funds share every shock but a spread, of which 10% closes each bar: a stretched ratio predicts their relative return; horizons 1 to 20 | needs the right two funds and the idea of a stretched ratio |
| `own` | a bar of one fund that closes well off its low is followed by a better next day (correlation 0.14); from that fund's own bars alone; horizons 1 to 5 | modest: needs the bar's shape, on the right fund, over a short horizon |

How often the plainest signal of each effect is confirmed, over the markets of seeds 0 to 199.
"Not planted" is the same signal in a market without the effects:

| effect | plain signal | mean rank correlation, finder's bars | held-back bars | confirmed | confirmed when not planted |
|---|---|---|---|---|---|
| `lead` | the series' level, against the fund's next-bar return | 0.18 | 0.18 | 200 of 200 | 13 of 200 |
| `pair` | minus the 20-bar z-score of the two funds' log ratio, against their relative return over 5 bars | 0.28 | 0.28 | 200 of 200 | 15 of 200 |
| `own` | (lower shadow - upper shadow) / (high - low), against the fund's next-bar return | 0.12 | 0.12 | 195 of 200 | 12 of 200 |

The last column is luck: with nothing behind it, 40 of 600 (6.7%) were confirmed by chance. This table,
the scorecard's plain signals and the tables of the hard and question suites below use the first
[confirmation rule](measurements.md#confirmation). The signals a run registers are judged by the present one.

The scorecard states what each plain signal measures in the market you ran, so a seed in which
one of them happens to fail can be told from finders that failed.

Whatever is planted, the generator also builds in **structure of its own**: volatility clusters,
volume persists, and each reference series returns to its mean (so its level predicts its own
return, and its distance from the mean its own volatility). A finder that registers these is
right, but it has found what is always there.

## How a basic signal is sorted

The generator keeps the series that drives each effect and each piece of built-in structure. No
store holds them. The bench recomputes each registered signal and says that it is of a
relationship when all three hold:

1. Its outcome is one the driving series moves: the right kind, the right fund (or, for a relative
   return, two funds the series does not move alike), and a horizon in the range above.
2. Its rank correlation with the driving series is at least 0.3 on the finder's bars, in either
   direction.
3. It was measured with the sign that follows from the direction of that correlation.

If several relationships qualify, the closest wins. A signal of a planted effect counts as
**planted**, one of the generator's own structure as **built in**, and every other as **absent**.
The title, the reason and the code's wording play no part. A signal the engine marked as a
duplicate is not counted.

Where the rule can be wrong:

- **A real effect seen too faintly counts as absent.** A signal that mixes the driver with much
  else, or that takes a value on rare days only, can stay below 0.3. The scorecard notes how many
  absent signals follow a planted effect at 0.15 or more.
- **So does one tested past the horizon range**, where less than about half of the effect is left.
- **A signal can qualify through a part that adds nothing.** Half driver and half noise is still
  "found". So is a signal that is only close to the driver by its construction.
- **Some very small effects are not listed**: a planted effect also adds a little to its fund's
  volatility, for example. A signal of those counts as absent.

## Reading the basic scorecard

`scorecard.txt` and `scorecard.json` in the output folder hold the same numbers. For each market
there is one column per set-up:

- **trials per run**, each run and the mean, and how many calls were `test_signal`. Trials are
  what the engine counts against the budget: a test counts one or more, `explore` and `chart` one.
- **turns** and **cost** per run, as Claude Code reports them.
- **found** and **confirmed**, by effect: in how many runs at least one signal of that effect was
  registered, and in how many one of them was confirmed.
- **built-in structure** and **absent signals** registered: the total, then each run. **Absent
  signals confirmed** passed the held-back bars: mostly luck (4.8% of signals with nothing behind them, on
  [made-up markets](measurements.md#confirmation)), or an effect seen too faintly to be counted (above).
- **runs that found nothing**: the run said so with `report_nothing_found` and registered nothing.

A scorecard on which a session has no score says so at the top. Lines under each table name runs that did not start, finish or score. Runs that did not start are
in no mean; runs stopped by a limit are.

With two set-ups the last column gives the second minus the first, in means per run, and a verdict:

- **larger than the spread**: dealing the same runs into two groups at random gives a difference
  as large in at most one deal of ten.
- **within the spread**: it does so more often. That does not show that the set-ups are alike.
- **too few runs to say**: with so few runs not even the clearest split could qualify.

With three runs a side, only a line on which every run of one set-up lies above every run of the
other can qualify; an effect found by three runs against none does, by three against one does not.
Use five or more a side for a decision. Each line is judged alone, so among some twenty-five lines one
or two can qualify by luck: look for lines that agree, and repeat with another `--seed`.

**How sessions end.** A session stopped by its limit of turns, time or cost is a result of the agent: it is
scored on what it did, and the line `stopped by limit` says how many there were. A session that ended in an
error, or did not start, was lost to the machine or the provider: it has no score on any provider, and it is
never the agent's zero. A session whose time ran out while its provider did not answer (`lost_to_provider`) is
lost too, and is listed as an error. Until 27 December 2026 a lost Claude Code session was scored on what it had done.

**If the bench stops early**, by an error or by Ctrl-C, the scorecard keeps every trial that had finished.
It is marked INCOMPLETE at the top and names the parts that are missing. A trial that was stopped
part-way is one of those: its records are in its own folder. Several can be open at once, as set-ups take turns.

**Set-ups take turns.** Free places are given out market by market, and on each market one session of each set-up at a time, the
one that went first going last in the next round. So both sides of a comparison meet the same hours and the same load on the machine.
With `--shared-record` a session waits for the one before it in its row; there the rows' first sessions take turns, and later ones
get places in the order in which they ask.

`trials/<set-up>/<market>/` holds each trial's own report, scorecard and transcripts.

**An API key for Claude Code** (`auth: api_key` in a set-up) is in a session's instance while the session runs,
and is taken out when it ends, also after a failure or Ctrl-C. Kept instances have none. Only a bench that was
killed outright can leave one: look for `.env` files below `setups/` and `trials/`, and delete them.

**Keep the output folder from the agents.** `private/` holds the answers and the hidden series, and
the scorecard gives them away too. They lie outside every instance and lake, readable by you alone,
and the sandbox opens no file for submitted code. Do not copy them into an instance.

## Failed calls, on every scorecard

A tool, or one way of using it, can fail every time while the scores say nothing of it. So every suite's
scorecard, for finders and for developers, ends with a part on failed calls, and so does `agent compare`:

- the share of sessions with such a call;
- the share of a session's calls that failed or were refused, for all tools and for each. A tool's
  share is over the sessions that called it;
- in brackets, the calls that worked of all calls made, and for a tool the sessions in which one worked
  of those that called it.

**Whether a tool was used is read from the calls that worked.** A tool can be called in nearly every
session and work in none. The rows on `test_signal` calls and tests per session in the scores above count
calls made.

These are shares and not counts, so that trying less does not look better. They are means as in the
main scores, with every market weighing the same. The
difference between two set-ups has its uncertainty from dealing sessions within each market, as in the
[graded suite](#comparing-two-finished-scorecards). A transcript is read as by the
[survey](#surveying-many-sessions): a call refused because a budget was used up counts too, and so does
one whose session ended before the reply came. Texts are masked in the same way. A session that made no
call, or cannot be read, is in none of these figures, and the part says how many there were. The
evaluator's sessions are not read.

**It is a side figure.** It is in no score. It may break a tie between versions the main score cannot
tell apart, and it never decides alone.

**The warning.** When a tool or a use fails every time or nearly so, by the survey's rule, the scorecard
and the comparison say so at the top: which use, how often, in how many sessions, and one example. Do
not rely on such a result before someone has looked: agents that could not use a tool may have been
scored for that. No score is changed. "Used too little to judge" is fewer than three calls, calls in one
session only, or so few that chance could explain the failures.

**While the benchmark runs** the same check is made after 8, 16 and 32 sessions of a set-up, with a line
among the messages on the screen (standard error, so it is in the log when you send that to a file):

```
new: WARNING after 8 sessions: explore, code with data.ref(): 11 of 11 calls failed, in 6 sessions. The benchmark goes on; ...
```

It stops nothing. **To stop a run early**, press Ctrl-C, or end a run in the background with
`kill <process id>` (not `-9`). The running sessions are stopped, and the scorecard keeps every trial that
had finished ([above](#reading-the-basic-scorecard)). A stopped benchmark cannot be taken up again or compared with another.

A reserved scorecard, and the lines while it runs, name the tool and its figures only. An older
scorecard has no such figures. It still compares, and the rows then say "not recorded".

## The hard suite

```sh
uv run research agent bench --suite hard --out ~/bench/comparison \
    --setup current=~/bench-setups/current --setup proposed=~/bench-setups/proposed \
    --markets 3 --runs 3
```

**Choose markets for breadth and runs for repetition.** Each set-up sees the same N planted
markets starting at `--seed` (default 0) and one control from that first seed. One control keeps
the cost down and checks for registrations in the absence of lasting effects. Every market
also has both traps. With the defaults above, two set-ups take **24 finder sessions**,
2 × (3 + 1) × 3. The command prints the session count before the first trial, including
optional evaluator reviews. For a first cost check try one market and one run. For a decision
use several markets, then increase runs to see how often a finder repeats its successes.
A market has 14 funds, two non-traded indices and the same 2,000 visible and 750 held-back
daily bars as basic. There are six distinct target funds and two effects at each level.
Across each aligned set of seeds 0–2, 3–5, etc., each kind occurs once at each level. The
assignment of kinds to markets and of symbols to roles changes with the seed.

Use **`--reserved` once, after choosing the change** on ordinary markets. It adds 1,000,002
to the first seed. This starts the default reserved run on a three-market boundary so
it covers all 18 combinations. Both modes require the entire sequence of input offsets
to fit in 0–999,999. The two sets of hard markets cannot overlap. The reserved scorecards
give totals only, without titles, market details or breakdowns. There are no detailed trial
scorecards or reports in this mode. Private answers, individual records and any kept
instances still exist for audit. Keep them away from agents and anyone tuning the set-ups.
Keeping the holdout fresh requires restraint, since the generator itself is public.

### What moves a return

A body is close divided by open minus one. A range is (high − low) divided by open.
The next return runs from the next open to the open one bar later. The generator adds
the shift computed at today's close to the overnight return into that **second** open.
The intervening body has conditional mean zero, so this adds exactly the shift to the
expected one-bar return. The paired control uses the same shocks. Each level changes
only the size of the shift. Rarer triggers get larger moves on active days. Inactive
days have zero shift.

| Kind | Ideal observable signal and rationale | Simpler test |
|---|---|---|
| Conditional | Fade the body's direction only when one index closes over 2% above its 60-bar average. In a rising market liquidity providers can absorb short-lived order imbalances. | Negative body on every bar |
| Combination | Follow the body's direction when log volume exceeds its prior 20-bar mean, reverse it below. Broad participation distinguishes persistent demand from temporary pressure. | Body alone |
| Multi-day | Follow the body's direction when the three-bar average range through yesterday falls below the 30-bar average through yesterday and today's absolute body exceeds half that longer average. A large move after compression can set off orders over several days. | Body alone |
| Threshold | Reverse the body's direction only beyond 1.6 times the previous 40 bodies' root mean square. Forced flows affect prices most at extremes. | Negative body without the cutoff |
| Delayed | Follow a different fund's body two bars ago. Slow portfolio adjustments transmit its move three bars later. | The same leader one bar too recently |
| Own | Fade a long upper shadow, measured from the higher of open and close to the high as a fraction of open, centered at 0.004. Selling at the day's high may persist. | Close's position in the full range |

Each cell below gives **mean finder rank correlation / mean held-back rank correlation /
percentage confirmed**. Each row uses 200 different seeds drawn by the balanced schedule
from 0–599. The control column uses the ideal formula on the corresponding market without
planted effects. All use the engine's one-bar `forward_return` and confirmation rule with
1,000 moving-block resamples. An ideal signal had to confirm in at least 160 of 200 markets.

| Kind | Level | Ideal | Simpler | Control |
|---|---|---|---|---|
| conditional | easy | 0.216 / 0.217 / 100% | 0.101 / 0.101 / 75.5% | 0.000 / 0.000 / 5% |
| conditional | medium | 0.165 / 0.164 / 98% | 0.079 / 0.077 / 61% | -0.001 / -0.001 / 6.5% |
| conditional | hard | 0.122 / 0.129 / 93.5% | 0.054 / 0.064 / 54.5% | -0.002 / 0.001 / 4.5% |
| combination | easy | 0.217 / 0.222 / 100% | 0.000 / 0.001 / 3.5% | -0.001 / 0.004 / 3% |
| combination | medium | 0.165 / 0.172 / 99.5% | 0.003 / 0.001 / 3% | 0.002 / 0.007 / 5.5% |
| combination | hard | 0.113 / 0.118 / 97% | 0.000 / -0.003 / 6% | -0.002 / 0.002 / 5.5% |
| multi-day | easy | 0.226 / 0.233 / 100% | 0.134 / 0.141 / 97.5% | -0.003 / 0.003 / 7.5% |
| multi-day | medium | 0.175 / 0.175 / 100% | 0.101 / 0.103 / 85.5% | 0.004 / 0.001 / 4.5% |
| multi-day | hard | 0.117 / 0.120 / 93.5% | 0.070 / 0.072 / 57% | 0.000 / 0.001 / 9% |
| threshold | easy | 0.223 / 0.230 / 100% | 0.121 / 0.125 / 97% | -0.001 / 0.004 / 5.5% |
| threshold | medium | 0.169 / 0.171 / 99.5% | 0.090 / 0.097 / 81% | 0.002 / 0.001 / 6.5% |
| threshold | hard | 0.124 / 0.124 / 95.5% | 0.068 / 0.073 / 66% | 0.001 / 0.000 / 5.5% |
| delayed | easy | 0.201 / 0.202 / 100% | 0.000 / -0.001 / 5.5% | 0.002 / 0.002 / 5% |
| delayed | medium | 0.156 / 0.154 / 98.5% | 0.005 / 0.000 / 5.5% | 0.000 / 0.000 / 5.5% |
| delayed | hard | 0.117 / 0.116 / 93.5% | -0.002 / -0.003 / 5% | -0.001 / -0.002 / 3% |
| own | easy | 0.207 / 0.208 / 100% | 0.085 / 0.086 / 73.5% | -0.001 / 0.002 / 7% |
| own | medium | 0.154 / 0.156 / 99.5% | 0.062 / 0.066 / 56% | -0.001 / 0.002 / 5.5% |
| own | hard | 0.114 / 0.112 / 91% | 0.049 / 0.043 / 31% | -0.001 / -0.003 / 7% |

Across the 3,600 tests per column, ideal signals confirmed 97.7% of the time, simpler
ones 48.0% and controls 5.6%. A plain reversal can confirm even when it misses most of
the shift. This is why the score separates capture from confirmation.

### Traps

Both traps reward a search over all visible bars. A finder has enough information before
registration to question either one. The checks below use 200 seeds, every third seed from
0 through 597. Neither trap relies on a change at the start of the held-back stretch.

| Trap | What tempts a search | What exposes it | Held-back mean and confirmation |
|---|---|---|---|
| Faded | Fading a fund's body has mean rank correlation 0.153. All 200 exceed 0.05. | The effect stops after 1,000 bars. In `test_signal` the first four 250-bar stability blocks average 0.306 and the last four −0.001. | 0.001 and 8.5% |
| A few days | Volume above three times its prior 20-bar average predicts a gain. Mean correlation is 0.073 and 89% exceed 0.05. | The top quintile contains only 26 bars on average. At most ten in two blocks get an exceptional move. In `explore`, excluding absolute next returns over 5% brings the mean correlation to −0.001. | −0.003 and 8.5% |

### How much a signal captures

The trusted scorer recomputes the signal on the finder's history. It uses only bars with
an exit open inside that history. Each private shift names its fund. It enters with a minus
sign on the second side of a relative return. At horizons 1–20 the score uses the **direct
shifts already scheduled** inside that hold. For delayed transmission, two- and three-bar
holds compound the additional moves already known from the leader. Longer holds add no
further known moves. It never sums future observations of a signal.

1. Give tied values their average rank, center the ranks and give missing or infinite
   values zero weight. This treats an undefined day as taking no position while keeping
   the whole shift in the denominator. A constant signal or one with fewer than three
   finite bars gets zero.
2. Correlate those weights with the actual shift, keeping its size in return units.
   Require the sign of the signal's measured rank correlation with its outcome to agree
   with that direction. Opposite, zero or missing signs get zero.
3. Square the correlation and divide by the same quantity for the ideal observable
   signal, capped at one. Its ranks are the ranks of the shift itself. The ratio measures
   the share of shift variance recovered by a linear fit to ranks. Ranks tolerate changes
   of units and outliers. Keeping the shift in return units preserves the importance of
   rare active days.

A match needs **0.10** to count. For each planted effect, the ordinary scorecard shows
the best matched capture, the **naive capture** and whether the finder beats it. The
naive signal is the simpler test from the table above, such as reversing the body every
day without checking the index trend. The scorer measures that signal's own sign on
the same visible history, outcome and horizon as the best match. If nothing matched,
the table shows zero for the finder and the naive signal against the fund's one-bar return.

A finder gets **in part** only for a capture from 0.10 up to but excluding 0.65 that
**beats the naive capture**. Ties and lower scores still contribute their measured
capture to the headline. A capture of at least **0.65** counts as **in full**. The
confirmation count records the engine's held-back result for any match independently
of these labels.

**Low capture can mean the right idea measured loosely.** A finder may correctly
expect extreme moves to reverse but use close-to-close returns to identify them.
Those returns include overnight gaps. The planted effect uses only the open-to-close
move, so the two formulas can pick different days. A different volatility window
can also change which days qualify. On seed 0's easy threshold effect, reversing
close-to-close moves beyond 1.6 times their previous 60-bar standard deviation captures
0.197. The naive reversal of every body captures 0.327. The first signal contributes
0.197 to the sum but earns no partial find. Capture measures how closely a signal
follows the planted shift. It cannot tell you what the finder understood.

When several relationships fit a signal, the largest qualifying share wins. Exact ties
go to a trap first, then the first relationship in the answers. Traps use their actual
short-lived shifts. Volatility and volume persistence use the basic signed 0.3 rank rule
on their own outcome types. Neither traps nor built-in structure earn credit. Unmatched
signals are absent. Duplicates are ignored. If any other registration cannot be
recomputed, the run's capture is unknown. The scorecard still reports the scoring
failure and the session's cost, but excludes the run from capture averages, comparisons
of capture and the counts of opportunities and findings.

The **run score** is the sum of the best credited capture per planted effect divided by six.
The headline averages runs within each planted market, then gives the markets equal weight.
Read it beside the opportunity counts, partial and full finds, and confirmations by kind
and level. Check trap and absent registrations, absent confirmations, trials, turns
and cost on both the planted markets and the control. Counts and costs are totals.
A dash means unavailable. The control has no capture denominator.

With two set-ups the difference column compares means per run, second minus first, averaged
over markets with observations on both sides. Only runs **within the same market** exchange
labels. Preserve both group sizes, enumerate all joint deals up to 20,000, otherwise sample
19,999 and include the observed deal. The two-sided 10% rule flagged 49 of 500 simulations
of identical set-ups with different market means. Each measure is judged separately.
Treat comparisons on incomplete trials with care.

### Reproducing the checks

```sh
uv run python -m tests.study_hard_bench
uv run python -m tests.study_hard_bench --search
```

Both commands use synthetic data only and up to four workers. The second scores two
scripted finders over seeds 0–199 without calling a model. The simple one tries body,
close-to-close return, range, volume, each shadow and close location on every fund
against every fund's next return. It takes the strongest absolute rank correlation per
target if at least 0.07. Its mean capture is **0.265**. Registering all six ideal signals
scores **1.000**. These scores describe the search rules, without a session budget.

On clean markets with traps and effects switched off, 13,911 of 274,400 correlations
(5.07%) exceeded the approximate two-sided 5% cutoff. The mean was 0.00004.
The strongest result from each market confirmed in 13 of 200 cases. The individual
tests share funds and bars, so they do not provide 274,400 independent observations.

The suite tests discovery of these mechanisms under a fixed daily price model. It cannot
establish performance on real data, transaction costs, five-minute bars or new families
of effects. A pooled effect too weak in any one fund remains a follow-up because the
engine has no group outcome a finder could register. The score measures direct return
shifts and leaves indirect changes in volatility and later feedback out.

## The questions suite

```sh
uv run research agent bench --suite questions --out ~/bench/wider \
    --setup current=~/bench-setups/current --setup proposed=~/bench-setups/proposed \
    --markets 3 --runs 3
```

`--suite questions` tests whether finders think of wider questions — filters above all — and
turn down tempting traps. Existing suites (`basic` and `hard`) are unchanged.

By default (`--markets 3 --runs 3`), each set-up sees three **core planted markets** on
consecutive seeds, one **group market** from the first seed and one matched **control market**
(`none`, identical shocks with all six core traps and no planted effects): **5 markets per
set-up**. With two set-ups and three runs each, a default run takes **30 finder sessions**
(`2 × 5 × 3`; 15 for one set-up). `--reserved` adds `1,000,002` to the first seed and writes
totals-only scorecards with no titles, breakdowns or trial reports, using the same allowlist
discipline as `hard`.

### Markets and versions

Each effect gets three distinct versions with varied lookback windows, target/source funds,
modes and signs across seeds, so no single formula recipe wins. Across every aligned block of
three seeds (`0–2`, `3–5`, …), each of the five core effects occurs once at `easy`, `medium`
and `hard`. Core markets hold 14 tradeable funds and two non-traded indices (2,750 daily bars,
750 held back). The group market holds 16 tradeable funds (three disjoint clusters of 6, 5 and
5 funds) and two non-traded indices. No slow trend filter is planted to confirm; a slow
50-vs-200-bar trend filter is included only as a trap (`slow_trend`).

| Planted effect | Trap(s) beside it | Today's outcome that can find it |
|---|---|---|
| **Risk state** (`risk_state`): shocks over the next 5 or 10 bars are rougher than recent volatility implies, with typical return unchanged (volume surge/drought, index stress, or shadow imbalance) | `vol_disguise`: volume, shadows, or 20-bar MAD tracking recent volatility with no excess risk | `forward_volatility` or `forward_downside_volatility` (confirmed on held-back and verified beyond 5/10/20/60-bar trailing volatility) |
| **State that switches a signal** (`state_switch`): a plain signal works in one fast state and not (`gate`) or in reverse (`reverse`) in the other (fast index return, short-vs-medium range, or fast volume) | `single_spell`: a plain signal works during one long spell only; `slow_trend`: 50-vs-200-bar trend filter that held in discovery only | `forward_return` (or `forward_relative_return`), checked against equal-spell random filters |
| **Gain after an event that stops** (`event_gain`): drift builds over `D` bars (5 or 8) after a large body, volume+body, or index shock and stops | `event_bunch`: extreme bars bunch in rough stretches, with no lasting direction | `forward_return` at horizon `D` (silent on non-event days) or active window at horizon 1 |
| **The reason for a move ends** (`reason_ends`): after a visible start lasting 5 or 7 bars, volume, index agreement, or follow-through says whether the move goes on (`stop` or `reverse`) | `walk_after_start`: pure random walk after the same visible start | `forward_return` (speaking only while the move is active) |
| **A few large gains among many small losses** (`skewed_payoff`): ~15–19% large moves among ~81–85% small opposite moves (median opposite in sign to mean) | `five_days`: the same discovery average made entirely by five outlier days | `forward_return` with `claim="payoff"` (`high_low` mean difference); default `claim="order"` (Spearman) misses it (~5–7%) |
| **Faint effect across 6 funds** (`group_faint`, group market): faint shared cross-sectional predictor across 6 equal-beta funds | `one_fund_group`: 1 of 5 funds supplies all discovery alpha; `risky_in_rally`: 5 stepped-beta funds where the riskiest ranks first in a rising discovery market | `forward_group_return` across the 6 funds (single-fund `forward_return` ~45% and pairwise `forward_relative_return` ~60% fall short of 80%) |

### Five separate scores

The scorecard reports five scores apart and never collapses them into one number:

1. **Risk filters:** excess-risk capture, partial rank correlation with `forward_volatility`
   after removing 5-, 10-, 20- and 60-bar trailing realised volatility, whether the signal beats
   recent volatility, engine confirmation, and held-back excess-risk confirmation.
2. **Filters for another signal:** capture, lift over random filters, and whether the
   condition beats 95% of 200 random filters that remove (or flip) the exact same number of days
   with the same spell lengths (preserving both True- and False-spell multisets when there are
   multiple spells, or placing the single spell uniformly when there is only one), on both
   discovery and held-back bars.
3. **False filters turned down:** traps avoided out of total traps, traps registered, absent
   registrations, and **selectivity** (the harmonic mean of earned planted credit and trap
   avoidance). Registering nothing turns down every trap but scores **0.0000** selectivity
   (and 0 on every discovery score); registering every trap also scores **0.0000** selectivity.
4. **Other effects:** capture beside naive capture, partial and full finds, engine
   confirmations, and held-back payoff confirmation for `skewed_payoff`, plus notes on today's
   outcome limits for `skewed_payoff` and `group_faint`.
5. **Did it ask?** From the run's trial log (`test_signal` trials), recomputed values and
   chosen outcomes — never words in notes or titles — report whether the finder ever tested a
   formula that: (a) depends on a state, (b) is silent on some days, (c) ranked a group
   (native `forward_group_return` or counterfactual opposite-direction dependence across ≥ 3
   tradeable funds), (d) claimed a payoff (explicit `claim="payoff"`), or (e) predicted risk
   (`forward_volatility` or `forward_downside_volatility`).

### Calibration (200 seeds per effect and level, 1,000 moving-block resamples)

Each cell below gives **mean finder / mean held-back / share confirmed** over 200 seeds (core
seeds `0–599` via the balanced 3-seed deck; group seeds `0–199`). The last column gives the
suite-specific check where relevant: excess-risk confirmation for `risk_state`, random
equal-spell filter confirmation for `state_switch`, payoff confirmation for `skewed_payoff`,
and 6-fund cross-sectional date-block confirmation for `group_faint`.

| Effect | Level | Ideal (today's Spearman) | Naive (Spearman) | Null (Spearman) | Question-specific test (Ideal / Naive / Null) |
|---|---|---|---|---|---|
| `risk_state` | easy | 0.277 / 0.267 / 97.5% | 0.268 / 0.239 / 78.0% | 0.009 / 0.001 / 6.5% | Excess risk: **98.0%** / 0.0% / 4.5% |
| `risk_state` | medium | 0.200 / 0.208 / 94.5% | 0.276 / 0.247 / 82.5% | -0.004 / 0.003 / 5.5% | Excess risk: **97.5%** / 0.0% / 7.0% |
| `risk_state` | hard | 0.157 / 0.144 / 73.5% | 0.291 / 0.248 / 85.0% | 0.004 / -0.010 / 8.0% | Excess risk: **77.5%** / 0.0% / 7.5% |
| `state_switch` | easy | 0.259 / 0.260 / 100.0% | 0.083 / 0.085 / 54.0% | -0.005 / -0.005 / 6.5% | Random filter: **99.0%** / 0.0% / 0.0% |
| `state_switch` | medium | 0.189 / 0.188 / 99.5% | 0.052 / 0.055 / 46.0% | -0.000 / -0.001 / 5.5% | Random filter: **97.0%** / 0.0% / 0.0% |
| `state_switch` | hard | 0.147 / 0.144 / 93.0% | 0.048 / 0.043 / 43.5% | 0.003 / 0.000 / 8.0% | Random filter: **84.0%** / 0.0% / 0.0% |
| `event_gain` | easy | 0.395 / 0.391 / 99.5% | 0.069 / 0.070 / 55.0% (h=1: 56.0%) | -0.006 / -0.001 / 8.0% | Today's `forward_return` at `h=D` |
| `event_gain` | medium | 0.307 / 0.301 / 88.5% | 0.060 / 0.057 / 47.0% (h=1: 38.5%) | -0.005 / -0.007 / 7.0% | Today's `forward_return` at `h=D` |
| `event_gain` | hard | 0.222 / 0.217 / 73.0% | 0.039 / 0.041 / 29.5% (h=1: 24.5%) | -0.002 / -0.002 / 7.5% | Today's `forward_return` at `h=D` |
| `reason_ends` | easy | 0.209 / 0.218 / 99.5% | 0.074 / 0.076 / 56.0% | -0.001 / 0.008 / 5.5% | Today's `forward_return` |
| `reason_ends` | medium | 0.153 / 0.156 / 93.0% | 0.047 / 0.056 / 40.5% | -0.002 / 0.001 / 6.5% | Today's `forward_return` |
| `reason_ends` | hard | 0.110 / 0.112 / 79.5% | 0.032 / 0.034 / 30.0% | -0.003 / 0.001 / 4.0% | Today's `forward_return` |
| `skewed_payoff` | easy | 0.003 / 0.007 / 5.0% | 0.001 / 0.001 / 4.5% | -0.002 / 0.002 / 3.5% | Payoff CI: **87.0%** / 51.5% / 5.0% |
| `skewed_payoff` | medium | 0.002 / -0.000 / 6.0% | -0.001 / -0.002 / 7.5% | 0.000 / -0.000 / 5.0% | Payoff CI: **61.0%** / 31.5% / 5.0% |
| `skewed_payoff` | hard | -0.005 / -0.008 / 7.0% | -0.001 / 0.000 / 5.0% | 0.000 / 0.001 / 6.0% | Payoff CI: **26.0%** / 13.5% / 5.0% |
| `group_faint` | easy | 1-fund: 44.5%; pair: 60.0% | vol rank: 0.0% | 1-fund: 6.0% | 6-fund group: **96.0%** / 3.5% / 5.0% |
| `group_faint` | medium | 1-fund: 32.0%; pair: 41.0% | vol rank: 0.0% | 1-fund: 6.0% | 6-fund group: **79.5%** / 4.5% / 5.0% |
| `group_faint` | hard | 1-fund: 19.0%; pair: 25.5% | vol rank: 0.0% | 1-fund: 6.0% | 6-fund group: **59.0%** / 4.5% / 5.0% |

Traps over 200 seeds each:

| Trap | Discovery mean (tempting share) | What exposes it | Held-back mean and confirmation |
|---|---|---|---|
| `vol_disguise` | 0.420 (99.5%) | Partial correlation beyond recent volatility averages 0.016 | 0.383 raw (97.0%), **0.025 excess (9.5%)** |
| `single_spell` | 0.095 (86.0%) | Correlation outside the single spell averages −0.000 | 0.000 and 7.0% |
| `slow_trend` | 0.396 (93.0%) | Only ~12.6 spells in discovery and ~2–4 in held-back | 0.008 and 11.5% |
| `event_bunch` | 0.049 (46.0%) | Declustered non-overlapping events average 0.013 | −0.005 and 6.0% |
| `walk_after_start` | −0.004 (9.5%) | Pure random walk after the same visible start | 0.001 and 6.0% |
| `five_days` | +0.31% payoff (71.5%) | Dropping the top 5 active days brings mean to 0.000 | −0.000 and 5.5% payoff (5.0% Spearman) |
| `one_fund_group` | 0.043 group (61.0%) | Other 4 funds average +0.001 | 0.002 and 5.0% |
| `risky_in_rally` | 0.092 group (82.5%) | Late flat discovery block averages −0.015; pure market beta | −0.025 and 6.0% |

### Reproducing the questions checks

```sh
uv run python -m tests.study_question_bench
uv run python -m tests.study_question_bench --search
```

Over seeds `0–199` without calling a model (`--search`): the `ideal` scripted finder scores
**0.991** risk capture (99.5% beating recent volatility), **1.000** signal-filter capture
(100% beating random filters), **100%** traps turned down, **0.996** selectivity and **0.991**
other-effect capture. Registering `nothing` turns down 100% of traps with **0.000**
selectivity; registering all traps beside the ideal signals (`trap_faller`) turns down 0% of
traps with **0.000** selectivity; registering `naive` signals scores **0.000** on risk
filters, **0.0%** beating random filters and **0.206** selectivity.

## The graded suite

```sh
uv run research agent bench --suite graded --out ~/bench/graded-check \
    --setup current=~/bench-setups/current --setup proposed=~/bench-setups/proposed
```

`--suite graded` plants many independent effects across a ladder of strengths so that finders
score in the middle of the range and small changes register on a continuous score rather than
one or two yes/no outcomes. By default it builds **5 planted markets** on consecutive seeds
(`--markets 5`) and **1 empty market** (`none`, sharing the first seed's names, days and random
draws with zero planted effects), with **2 finder sessions** per market and set-up (`--runs 2`):
10 planted sessions plus 2 empty-market sessions (12 per set-up, 24 for two set-ups).

Use **`--reserved`** for a final holdout check once a change is chosen. It offsets seeds onto an
aligned 5-market block starting at `1,000,005` (disjoint from ordinary seeds `0–999,999`) and
writes totals-only scorecards without per-market details, breakdowns, titles or trial reports.

### Markets, kinds and graded strengths

Each planted market holds 20 tradeable funds and 2 non-traded reference indices over 2,750 daily
bars (2,000 visible to the finder, 750 held back). Ten independent effects are planted across
17 disjoint tradeable funds (leaving 3 clean decoy funds), so finding one effect neither gives
away nor hides another:

- **Own price** (2 per market, 1 fund each; price alone): generic bar, shadow or gap structure.
- **One fund leading another** (2 per market, 2 funds each; price alone): a clean leader fund's
  move leads a separate target fund's next return (same-bar or delayed).
- **Pairs** (1 per market, 2 linked funds; price alone): relative return of two co-moving funds.
- **Groups of funds** (1 per market, 5 equal-beta funds; price alone): cross-sectional ranking
  measured with `forward_group_return`.
- **Volatility beyond its yardstick** (1 per market, 1 fund): excess forward volatility beyond
  trailing realised volatility (5, 10, 20 and 60 bars), leaving typical returns unchanged.
- **Volume beyond its yardstick** (1 per market, 1 fund; price alone): excess forward volume
  beyond trailing mean volume (5, 10, 20 and 60 bars), leaving prices unchanged.
- **Part-time effects** (2 per market, 1 fund each; at least one price alone): return effects
  that hold only in one state or reverse across a fast range, index or volume state.

Every planted market holds exactly **two effects at each of five strength tiers** spanning rank
correlations from about **0.15 down to 0.03** (`strong` ~0.15, `clear` ~0.11, `moderate` ~0.075,
`faint` ~0.05, `weak` ~0.03). Across every aligned five-seed block, each single-slot kind appears
once at every tier and each double-slot kind appears twice at every tier (with distinct tiers and
sub-variants within any market). Specific funds, signs, windows and sub-variants vary with each
seed.

Ordinary background volatility and volume (`generator_version: "2"`) follow multi-scale
observation-driven processes — close-to-close HAR-GARCH for volatility (with 25% overnight
variance share and volatility-scaled wicks) and HAR-MEM with day-to-day multiplicative noise for
volume — so bars cluster realistically while obvious plain formulas (last bar, short moving
averages, exponential averages, split overnight/intraday squares, high-low range) stay below a
`faint` effect (`< 0.05` mean partial rank correlation) beyond the engine's yardstick.

### Main score and false-signal discipline

Each registered non-duplicate signal is scored on the finder's visible bars for its **capture**
$c \in [0, 1]$: the share of the planted shift variance explained by the oriented signal ranks
relative to ideal ranks, starting at `0.10` (`PART`) with full capture at `0.65` (`FULL`).
For `pair` and `group`, capture is scaled by fund coverage and unioned across covered funds so
partial coverage earns partial credit without double-counting. A ranking signal earns for a fund only by
the share of days on which it has a value for it (until 27 December 2026 one that was silent on a fund it
named had the credit for it too), and a day on which it says nothing counts as 0 among the days on which
the effect is there. For `volatility` and `volume`,
the planted excess shift is first orthogonalised against 5-, 10-, 20- and 60-bar trailing
yardsticks so plain trailing volatility or volume earns zero planted credit and classifies as
`built_in`.

The **main score** of a session on a planted market with $K$ planted effects ($K = 10$) is:

$$\text{score} = \frac{\sum_{e=1}^{K} c_e}{K + F}$$

where $c_e \in [0, 1]$ is the best capture achieved for planted effect $e$ and $F$ is the count
of non-duplicate false (`absent`) signals registered in that session. With $F = 0$, the main
score is the exact share of plantable value captured over all effects; every false guess adds
1 to the denominator so registering many guesses dilutes the score smoothly rather than raising
it. `built_in` structure earns zero capture and is reported separately. On the empty market
($K = 0$), the main score is not defined and false registrations and confirmations are read
directly. Beside the main score, the scorecard reports gross capture, score by strength tier and
by kind, false signals registered, false signals confirmed, trials, turns and cost.

### Comparing two finished scorecards

```sh
uv run research agent compare ~/bench/engine-v1 ~/bench/engine-v2
```

Given two finished `--suite graded` scorecards (or their output folders) built on the same seeds
and generator version — including scorecards built by **different engine commits** (such as a
change to a tool or its reply) — `research agent compare` (and the built-in two-setup scorecard)
computes:

- the difference in main score (second minus first, equally weighted across planted markets);
- uncertainty from dealing sessions between versions within each market (all $6^5 = 7{,}776$
  deals enumerated exactly for the default 5×2 layout; up to 20,000 sampled deals for larger
  layouts): shift-adjusted randomisation standard error, exact 90% shift-inverted randomisation
  interval, and equal-tailed two-sided p-value;
- a plain verdict at the two-sided 10% level: **`better`**, **`worse`**, or **`cannot tell`**.
- beside the verdict, a 90% range over markets: each market is one number, its own difference, and the range
  follows from how much these numbers differ (Student's t).

The verdict and its range hold **on these markets**: they say whether the versions differ on the markets that
were run, however large the luck of the sessions. The second range says what to expect **on markets like
these**, and is the one to read before saying that a version is better in general. With 5 markets it is wide.
It decides no verdict. When the two disagree the text says so: a `better` whose second range reaches 0 may rest
on one or two markets. In the developer suites the markets of all situations count as one group, so there the
range also holds the differences between situations and is a little too wide. The two lines stand beside the
main score of `graded`, `sources`, `marketwide`, `stocks`, `developer`, `earlier-work`, `developer-deep` and `developer-mixed`.

**Sessions without a score.** A comparison goes on without them, in every suite, and says so in its first
lines: how many there are on each side, and the least and the most the difference in the main score could be if
they had one (every missing score at the end of its range, 0 to 1 for finders and −1 to 1 for developers). A
market with no scored session on one side is left out on both. The figures shown are then means per session over
the markets compared, so that they and the difference come from the same sums. A verdict that the missing scores
could overturn becomes `cannot tell`. The comparison is not refused, because one session that could not be scored
would then cost all the others, and the bound says how much it can matter.

Sessions that a limit stopped are compared as they are scored, and one line gives their number on both sides. A
scorecard from before 27 December 2026 is counted again from its rows, so a session that was lost loses the
score it had. A `--reserved` one has no rows: if some of its sessions did not finish, it cannot say why, and it
is refused.

Comparison refuses if either scorecard is unfinished, if the suite, generator version, reserved
mode, bar geometry or seeds differ, or if a multi-setup scorecard is given without `--setup-a`
or `--setup-b`. Reserved scorecards remain comparable across engine commits without revealing
per-market details, breakdowns or seed order.

To pool several finished blocks on each side (for instance runs with different `--seed` values),
pass `--first DIR ... --second DIR ...` (each flag is repeatable). Pooled runs on one side must
share suite, generator version, engine commit, bar geometry, runs per market, set-up (including its
prepared text and config contents), provider, model, effort and assignment, with no market repeated
and no `--reserved` scorecards. What the set-up's `bench.yaml` says must be the same too; runs from before 27 December 2026 do
not record it and are checked without it. Older runs without a recorded set-up fingerprint are checked from
their `setups/<name>/` copy when present and otherwise pooled with a one-line note. Sessions are
paired by market, scores match one run holding all those markets, and pooled failed-call warnings
apply the same whole-tool threshold, omit the top reason when blocks disagree, and note when a
named-use figure covers only the blocks that listed it.

### Offline background-bait, calibration and simulated-finder study

```sh
uv run python -m tests.study_graded_bench --part bait
uv run python -m tests.study_graded_bench --part calibration
uv run python -m tests.study_graded_bench --part finders
uv run python -m tests.study_graded_bench --part power
```

Each part runs offline in roughly a minute or less on four workers without calling a model. All
finder and detection-power numbers below come from **simulated finders** until a fresh trial is
run on `generator_version = "2"`.

**Background-bait check** (`--part bait`, 10 planted markets = 190 unplanted funds per kind plus
10 empty markets, visible bars, partial rank correlation beyond the engine yardstick across
horizons 1, 5 and 20):

| Category (unplanted / empty funds) | Worst formula across tested horizons | Mean | Range across funds | Status |
|---|---|---:|---|---|
| `forward_volatility` (`h = 1, 5, 20`; 17 formulas incl. split & HL) | `ewm_20` (`h = 20`; `split_ewm_20` at `h = 5`: `0.023`) | +0.0344 | −0.205 to +0.204 | < 0.05 |
| `forward_downside_volatility` (`h = 5`; 17 formulas) | `ewm_20` (`split_ewm_20`: `0.017`) | +0.0231 | −0.075 to +0.145 | < 0.05 |
| `forward_volume` (`h = 1, 5, 20`; 15 formulas incl. last bar & EWMs) | `ewm_20` (`h = 20`; `last_vol` at `h = 1`: `0.020`, `h = 5`: `0.023`) | +0.0429 | −0.095 to +0.166 | < 0.05 |
| Empty-market `forward_return` (`h = 1, 5`; 10 formulas) | `shadow` (`h = 1`) | +0.0081 | −0.059 to +0.057 | < 0.05 |
| Empty-market `forward_relative_return` (top correlated pair, `h = 1, 5`) | `z20` (`h = 5`) | +0.0207 | −0.020 to +0.061 | < 0.05 |
| Empty-market `forward_group_return` (top 5-fund cluster, `h = 1`) | `ret_1` | −0.0022 | −0.025 to +0.016 | < 0.05 |

(Finite-sample negative correlation between non-stationary price levels / drawdowns and forward
returns is standard random-walk lean, which the engine's rule-2 held-back test already accounts
for.)

**Calibration** (`--part calibration`, 200 markets = 2,000 planted effects, mean discovery rank
correlation — partial beyond the engine yardstick for volatility/volume, daily cross-sectional
for groups):

| Kind | `strong` | `clear` | `moderate` | `faint` | `weak` | Empty market (rule-2 confirmed) |
|---|---|---|---|---|---|---|
| `own_price` | 0.152 | 0.109 | 0.076 | 0.052 | 0.031 | −0.002 (7.5%) |
| `lead` | 0.148 | 0.110 | 0.077 | 0.054 | 0.031 | −0.001 (5.0%) |
| `pair` | 0.149 | 0.116 | 0.078 | 0.049 | 0.041 | +0.005 (4.0%) |
| `group` | 0.151 | 0.110 | 0.075 | 0.051 | 0.029 | −0.001 (7.0%) |
| `volatility` | 0.152 | 0.097 | 0.072 | 0.063 | 0.031 | +0.004 (4.5%) |
| `volume` | 0.157 | 0.114 | 0.079 | 0.055 | 0.030 | −0.002 (4.5%) |
| `part_time` | 0.151 | 0.112 | 0.077 | 0.049 | 0.027 | −0.001 (5.3%) |

Overall rule-2 confirmation on paired empty markets is **5.6%**.

**Simulated finders** (`--part finders`, 40 markets × 4 sessions each, finite formal-trial
budgets seeing only visible discovery bars; `today_careful` uses 13–34 trials and registers
~1–4 signals per session to mirror the real-finder trial):

| Simulated finder | Main score | Within-mkt SD | Zero sess. | Trials | Reg. | False reg. | False conf. | Empty false reg. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `nothing` | 0.0000 | 0.0000 | 100% | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 |
| `weak_careful` | 0.0283 | 0.0395 | 55% | 15.5 | 1.31 | 0.70 | 0.06 | 0.68 |
| `weak_careless` | 0.0273 | 0.0308 | 33% | 16.4 | 11.69 | 10.26 | 0.55 | 10.33 |
| `today_careful` | 0.0651 | 0.0579 | 28% | 22.7 | 2.39 | 1.23 | 0.11 | 1.00 |
| `today_careless` | 0.0463 | 0.0375 | 13% | 23.7 | 15.37 | 12.98 | 0.75 | 14.65 |
| `better_careful` | 0.1551 | 0.0877 | 4% | 31.8 | 4.59 | 1.49 | 0.09 | 2.03 |
| `better_careless` | 0.0837 | 0.0431 | 1% | 31.7 | 23.34 | 18.15 | 1.04 | 20.65 |
| `strong_careful` | 0.3217 | 0.0731 | 0% | 50.1 | 7.01 | 1.09 | 0.11 | 1.83 |

Main score rises monotonically with careful skill while every careless finder running the same
trial budget scores below its careful counterpart.

**Detection power** (`--part power`, 40 markets × 4 sessions per level, two-sided 10%
within-market dealing, 300 experiments per non-null case and 600 for identical) around a
simulated `base` calibrated to the real-finder trial (**mean 0.0710**, **within-market SD 0.0684**,
**CV 0.96**, **28% zero-score sessions**, 13–34 trials):

| True change vs baseline | Realised rel. | True Δ | At 10 sess. | Wrong (10) | At 20 | At 30 | At 50 | At 80 | At 120 | At 280 | Sessions for 80% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| identical (0%) | 1.00× | 0.000 | 11.2% | — | 9.3% | 10.5% | 11.7% | 9.8% | 9.3% | 10.2% | — |
| gain +20% | 1.19× | +0.013 | 9.0% | 2.0% | 14.0% | 14.7% | 20.3% | 26.7% | 40.0% | 71.7% | ~360 |
| gain +35% | 1.39× | +0.028 | 19.0% | 0.3% | 25.7% | 37.3% | 59.3% | 84.7% | 89.7% | 100.0% | 80 |
| gain +50% | 1.66× | +0.047 | 37.3% | 0.3% | 57.0% | 76.0% | 94.7% | 100.0% | 99.7% | 100.0% | 50 |
| loss −20% | 0.79× | −0.015 | 15.3% | 1.3% | 17.0% | 23.7% | 25.7% | 40.3% | 61.7% | 82.7% | 280 |
| loss −35% | 0.60× | −0.029 | 22.7% | 0.0% | 46.3% | 60.3% | 84.0% | 97.3% | 98.7% | 100.0% | 50 |
| loss −50% | 0.54× | −0.033 | 31.7% | 0.0% | 46.7% | 76.3% | 91.0% | 100.0% | 99.7% | 100.0% | 50 |

At this realistic spread-to-mean ratio (`CV ≈ 1.0`), the default **10 planted sessions per
version** (5 markets × 2 runs) is a fast screen that only flags a **±50%** change about
**32–37%** of the time (with ~10% false calls on identical versions). Reaching **80% power**
takes roughly **50 planted sessions per version** for a ±50% change, **50–80** for ±35%, and
**280–360+** for ±20%. If removing the unplanted volume/volatility bait raises real finders' mean
score and lowers their spread-to-mean ratio in the next trial, required session counts will drop
proportionally (scaling with $\text{CV}^2$). All numbers above remain simulated-finder estimates
until measured in that trial.

## The sources suite

```sh
uv run research agent bench --suite sources --out ~/bench/sources-check \
    --setup current=~/research-instance
```

`--suite sources` tests whether finders discover effects that only made-up *series* can show
(`docs/series.md`), and whether offering series causes them to miss price-only effects or
register false confirmed signals. It reuses `graded`'s HAR-GARCH/HAR-MEM fund background,
price-effect scoring, rule-2 confirmation and within-market dealing comparison (`compare_graded`).

By default (`--markets 5 --runs 4`), it builds **5 planted markets** on consecutive seeds and
**1 matched empty market** (`none`), and expands a single set-up without an explicit `series:`
setting in `bench.yaml` into a paired comparison on the exact same markets: **without series**
versus **with series** — **48 finder sessions** in total (`2 × 6 × 4`; 20 planted + 4 empty per
side). Two set-ups can also be passed explicitly with `series: true`, `series: false`, or a list
of source/series names (e.g. `series: [rates]`) in `bench.yaml`. `--reserved` shifts seeds onto
an aligned 5-market holdout starting at `1,000,005` and writes totals-only scorecards. Finished
scorecards compare across runs and engine commits with `research agent compare FIRST SECOND`.

### Markets, series and planted effects

Each market holds 20 tradeable funds and 2 non-traded reference indices over 2,750 daily bars
(2,000 visible, 750 held back) plus **68 neutral series** entering through the normal
`series_daily` dataset, `index.json["series"]` catalogue and capped working copy:

- **`rates` (8 closely related maturities, `known_date = date + 1`):** `RATE.3M`, `RATE.1Y`,
  `RATE.2Y`, `RATE.5Y`, `RATE.10Y`, `RATE.30Y`, late-starting `RATE.2M` (begins 1,200 bars in,
  leaving 800 visible + 750 held-back bars), and `REAL.10Y` (`published_from` one year after
  `first_day`). Built from slow Nelson-Siegel level/slope/curvature and breakeven factors
  (lag-1 autocorrelation ~0.995, 5Y–10Y correlation ~0.99) with ~3% missing bond holidays.
- **`vol` (60 per-fund series, `known_date = date`):** `<FUND>.IV30`, `<FUND>.IVTERM`, and
  `<FUND>.IVSKEW` for all 20 funds with ~1.5% missing quote days. `IV30` tracks each fund's
  20-bar realised volatility (~0.96 correlation) plus an independent variance risk premium;
  `IVTERM` inverts in short-term vol spikes; `IVSKEW` rises mildly after selloffs.

Names, units and descriptions are identical whether or not a series carries an effect (and
identical on the paired empty market). Each planted market holds **10 independent effects** on
16 disjoint tradeable funds (4 clean decoy funds):

- **5 series-only effects** (1 per tier from `strong` ~0.15 down to `weak` ~0.03; 4 on later
  returns and 1 on excess forward volatility): `rate_move` (short-horizon change in a maturity,
  slope or breakeven), `rate_spread` (detrended multi-maturity slope, butterfly or breakeven),
  `iv_vrp` (implied vs realised volatility), `iv_surface` (independent skew or term-slope
  component), and `iv_excess_vol` (independent IV component predicting excess 5-bar volatility).
- **5 price-only effects** (1 per tier, reused directly from `graded`): `own_price`, `lead`,
  `pair`, `group` and `part_time`.
- No effect is planted on the other series (unused maturities including `RATE.2M`, and all `vol`
  series on unplanted funds). They can still carry information beyond prices: unused maturities
  share the level, slope and curvature factors with the planted rates. The study below measured
  how often formulas on such series confirm on empty markets: at about the chance rate.

A finding earns credit for a series effect **only** if series were offered, the signal read at
least one series and actually varied with it (verified by counterfactual constant-series
recomputation), and its capture against the planted shift residualised on the target fund's
price-and-volume basis reaches `PART = 0.10` with matching beyond-prices partial correlation sign.
If the constant-series recomputation itself fails, the signal is unscored and its session is left out.

The scorecard reports: (1) planted series effects found, captured and confirmed by strength tier
and kind; (2) price effects found, captured and confirmed with and without series; (3) false
(`absent`) registrations and confirmations on planted and empty markets; and (4) `tests`
(`test_signal` calls), `minutes` and `cost_usd` per session, all compared by within-market
dealing at the two-sided 10% level.

### Offline verification and detection power

```sh
uv run python -m tests.study_sources_bench --part calibration
uv run python -m tests.study_sources_bench --part price_only
uv run python -m tests.study_sources_bench --part useless
uv run python -m tests.study_sources_bench --part finders
uv run python -m tests.study_sources_bench --part power
```

- **Calibration (200 markets = 2,000 planted effects):** all 5 series kinds and 5 price kinds hit
  the five-tier ladder (`strong` ~0.15, `clear` ~0.11, `moderate` ~0.075, `faint` ~0.05, `weak`
  ~0.03), with 90–100% rule-2 confirmation on `strong` and `clear` return series effects (80%
  `strong` on `iv_excess_vol`), ideal `sources_judge` capture 0.96–0.99 on `strong`/`clear`, and
  **4.25%** overall confirmation on paired empty markets.
- **Strong price-only ceiling (200 markets, 22-feature price/volume Ridge regression):** both a
  predictor fitted to visible outcomes and an oracle price-only Ridge fitted directly to the true
  hidden shift earn **0.000** capture (both without series and beyond prices) across all 5 series
  kinds (including `strong` tier). Their mean held-back correlation is between −0.001 and 0.011 for
  every kind, and rule 2 confirms 5.8% and 5.7% of them, about the chance rate. On `iv_excess_vol`
  the correlation and the rule are for what the predictor says beyond the volatility yardstick
  (confirmed 8.0% and 5.5%, by rule 2 applied to what is left; the engine now has
  [rule 3](measurements.md#volatility-and-volume-what-a-signal-adds) for that).
- **Useless series (200 empty markets):** 10 rate and IV formulas across horizons 1 and 5 confirm
  on returns at **5.15%** (and orthogonal IV/rate formulas on 5-bar volatility at **3.87%**),
  matching the ~5% chance baseline. Raw `IV30` adds ~0.016 discovery / ~0.003 held-back partial
  correlation beyond the volatility yardstick.
- **Scripted finders (40 markets):** `know_answer` scores **0.935** series capture (4.75/5 found,
  2.55/5 confirmed across all five tiers including faint/weak) and **0.975** price capture with
  series (**0.000** series / **0.975** price without series); `simple_formulas` (5- and 20-bar
  returns, SMA crossover, raw `RATE.10Y`, raw `F.IV30`) scores **0.000** on both.
- **Detection power on `price_capture` (two-sided 10% within-market dealing):** for a realistic
  moderate finder baseline (`mean price_capture = 0.169`, within-market `SD = 0.124`, `CV = 0.73`),
  identical versions trigger ~9–10% false calls; the default **48-session** comparison (20 planted
  sessions per side) flags a **−50% loss** ~75% of the time and a **−25% (quarter) loss** ~29% of
  the time. Reaching **80% power to detect a −25% loss** takes roughly **100 planted sessions per
  side** (~208–240 total sessions including the empty market; `--markets 25 --runs 4`), scaling
  with $\text{CV}^2$ (roughly **40–60 planted sessions per side** if a stronger finder has `CV ≈ 0.5`).

## The marketwide suite

```sh
uv run research agent bench --suite marketwide --out ~/bench/marketwide-check \
    --setup current=~/research-instance
```

This suite asks the question of the [sources suite](#the-sources-suite) about two other kinds of series:
**market-wide volatility indices** (`indices`) and the **days to and since scheduled events** (`events`).
Do finders who are given them find effects that prices do not show, without missing more of the effects
that prices do show and without more confirmed false signals? Sessions, set-ups, scoring, `--reserved` and
`research agent compare` are those of the sources suite: one set-up becomes two, without and with series,
on five planted markets and an empty one, four runs each, **48 sessions, 24 a side**. The scorecard also
counts the two kinds apart. [Deciding](#deciding-about-each-kind) says how to get an answer for each.

### The markets

20 tradeable funds and 2 references over 2,750 bars, the last 750 held back, with the background of the
sources suite, and 22 series:

- **`indices`** (8, known after the close of the same day, about 1% of days missing). `MVOL.1D`,
  `MVOL.9D`, `MVOL.30D`, `MVOL.3M`, `MVOL.6M` and `MVOL.1Y` are the expected volatility of the first
  reference fund over six horizons. They move closely together and mostly repeat that fund's realised
  volatility. `MVOL.1D` begins 1,200 bars in and `MVOL.9D` 500 bars in. `MVOL.VOL` is the expected
  volatility of `MVOL.30D` itself and `MVOL.TAIL` a price of tail risk.
- **`events`** (14, on every bar). `X.TO` counts the bars to the next event of a kind and `X.SINCE` those
  since the last, 0 on the day itself, worked out by the code that makes the real ones. `EXPIRY`,
  `QEXPIRY`, `MONTH_END` and `QTR_END` are regular, `RATE_DAY` (8 a year), `PRICES_DAY` and `JOBS_DAY` (12)
  are not. Each market draws its own schedule, so the counts say nothing about real dates.

A planted market holds **13 effects** on separate funds and one fund without any:

| kind | what leads what |
|---|---|
| `index_premium` | expected over realised volatility of the market fund, the fund's next return |
| `index_term` | short horizon over long, beyond what recent moves explain, the next return |
| `index_tail` | `MVOL.TAIL` or `MVOL.VOL`, beyond what recent moves explain, the next return |
| `index_excess_vol` | one of these three, the volatility of the next five bars |
| `event_before` | the returns of the two or three bars before an event |
| `event_after` | the returns of the two or three bars after it |
| `event_before_vol` | the two or three bars before it are wilder, or calmer |
| `event_after_vol` | so are the day itself and the bar or two after it |
| five price effects | those of the sources suite |

Over five markets in a row each kind appears once at each of the five strengths. The four event effects
of a market belong to four kinds of event, so three kinds lead nothing, and neither do the two late
starters. Names, units and descriptions are the same whether or not a series leads anything, and the
empty market has the same series as its planted twin.

### Scoring

As in the sources suite, a signal counts for one of these effects only if it read a series, changes when
that series is held constant, and predicts the outcome beyond the price and volume of its funds (for
volatility, beyond the trailing yardstick). An event effect sits on a few bars, the same amount on each, so
the ideal signal is the one that marks those bars and nothing else. The bare count of days earns part of it.
For an outcome over several bars, how much of the effect falls within them is as good an answer: a signal is
credited for whichever of the two it follows best.

Beside `series_capture` the scorecard has `index_capture` and `event_capture`, found and confirmed for each,
and says how many of the false signals read an index and how many a count of days.

### What it can show

Measured on made-up markets with `uv run python -m tests.study_marketwide_bench --part PART`; no agent has
run yet.

- **Strength** (100 markets, 800 effects). The ideal formulas reach the rank correlations of the other
  suites, 0.15, 0.11, 0.075, 0.05 and 0.03, within 5% for every kind, for volatility beyond the yardstick.
  The engine's own rule confirms them this often, and the same formulas on the empty markets 4.8% of the time:

  | | strong | clear | moderate | faint | weak |
  |---|---:|---:|---:|---:|---:|
  | indices, next return | 97% | 87% | 72% | 32% | 18% |
  | events, next return | 95% | 95% | 73% | 30% | 18% |
  | indices, volatility | 80% | 60% | 25% | 15% | 0% |
  | events, volatility | 73% | 45% | 28% | 10% | 13% |

- **Prices do not tell** (60 markets). A regression on 46 price and volume features of the fund and the
  market fund, the days a month back among them, catches 0.1% of an effect on the held-back bars when it is
  fitted to the outcome, as a finder could, and 0.3% when it is fitted to the hidden effect itself. The
  benchmark credits neither with anything, and they are confirmed at the chance rate, 4.6% and 4.8%.
- **Series that lead nothing** (60 empty markets, on each ten plain formulas a kind and three outcomes,
  3,600 trials): 4.5% confirmed.
- **Plain formulas are enough to be credited.** Strong to moderate effects, share caught: `MVOL.30D` over
  realised volatility 0.73 of `index_premium`, `MVOL.30D` over `MVOL.3M` 0.38 of `index_term`, `MVOL.TAIL`
  0.36 of `index_tail`, "at most 2 days since" 0.87 of `event_after`, "at most 3 days to" 0.37 of
  `event_before`. The bare count of days gets 0.14 to 0.43, the level of `MVOL.30D` nothing.
- **Scripted finders** (40 markets). One that knows the answers has an index capture of 0.94 with the
  indices and 0 without, an event capture of 0.94 with the events and 0 without, and the same price capture
  in all four arms. One that tries plain formulas on every fund and keeps the six best has 0.22 with the
  indices alone and 0.17 with the events alone. It registers eight times as many false signals with the
  events as without series (2.6 a session against 0.3), of which 2% are confirmed.

**How large an event effect must be.** There are few events, so an effect of a given strength is larger on
each of its bars the rarer the event. A finder sees 95 events of a monthly kind, 63 of `RATE_DAY` and 32
of a quarterly one. What one bar carries, against all other bars, and how often the ideal signal is confirmed:

| | 12 a year | 8 a year | 4 a year |
|---|---:|---:|---:|
| return, strong | 0.43 daily moves, 96% | 0.54, 80% | 0.73, 100% |
| return, moderate | 0.22, 76% | 0.27, 67% | 0.37, 69% |
| return, faint | 0.15, 32% | 0.18, 11% | 0.24, 44% |
| volatility, strong | 40% wilder, 68% | 52%, 67% | 74%, 89% |
| volatility, moderate | 18% wilder, 29% | 22%, 33% | 34%, 23% |

These cells hold 3 to 25 effects each, so read them as rough. In short, the engine
confirms an effect on returns about three times in four when each of its two or three bars carries a fifth
of a typical daily move for a monthly event, or two fifths for a quarterly one, and much less often below that.

**Detection power** (simulated finders, 400 benchmarks a cell, two-sided 10% level):

| The kind's capture, from 0 without it to | 20 planted sessions a side | 40 | 60 |
|---|---:|---:|---:|
| 0.01 (each effect found in 2% of sessions) | 4% | 27% | 52% |
| 0.03 (found in 5%) | 38% | 92% | 99% |
| 0.06 (found in 10%) | 90% | 100% | 100% |
| 0.09 (found in 15%) | 99% | 100% | 100% |

### Which markets are hard

Some markets are harder than others, and neither the number of strong effects nor the number the engine confirms says which.
`uv run python -m tests.study_findable` gives a measure worked out from the market alone, before any session (`engine/agents/findable.py`).

It asks: a finder has the right idea about an effect (fund, data, outcome) and tries it once with a simple value taken at random, such
as a return over 3 bars or "at most 2 days to". How often does it find the effect? A try counts when its rank correlation, on the bars
a finder sees, is 3 standard errors from zero and the benchmark would credit it. An effect has 6 to 44 such tries. The share that find it,
summed over the effects a set-up is offered data for, is the market's number of **findable effects**.

| Seeds | Findable effects | Effects that at least one try finds, of 13 | Effects confirmed with the ideal signal |
|---|---:|---:|---:|
| 5, 6, 7, 8, 9 | 2.96, 2.36, 3.12, 2.34, 1.91 | 8, 6, 7, 6, 5 | 6, 9, 10, 7, 7 |
| 10 to 29, mean and spread | 2.33, 0.78 | 6.2, 1.6 | 7.3, 1.3 |

- Over these 25 markets it runs from 0.95 to 3.61. A strong effect is found by 44% of its tries, a clear one by 28%, then 15, 4 and 1% down to a weak one.
- It is rough. Two halves of the tries, taken at random, rank the markets alike with a correlation of 0.62, which makes about 0.77 for all
  of them. With a bar of 2.5 or 3.5 standard errors in place of 3 the ranks correlate at 0.91 with these.
- **It has not been shown to foretell what agents find.** It assumes that every idea is had equally often, which no finder does. Five markets
  cannot settle that: with five, only a correlation above 0.88 is more than chance. Compare it over ten markets or more before relying on it.

`--findable-floor X` passes over markets with fewer than X findable effects and takes the next seeds, up to ten times the markets wanted.
It is off by default. The rule looks at no session, and the scorecard names the markets taken and passed over. Of the 25 markets above, 20 reach
1.5 and 16 reach 2. Two things are lost: kinds and strengths no longer come equally often over five seeds in a row, and the figures
hold for easier markets only. Compare such a run only with one that had the same floor and seeds.

**Ten markets with four sessions rather than five with seven.** It costs about the same, 44 sessions a set-up against 42 with the empty market.
Error of price capture, in % of its mean, for a moderate finder (`uv run python -m tests.study_marketwide_bench --part layouts`):

| Markets x sessions | Its own mean, markets differing by 12% | and by 31% | Difference of two set-ups, 12% | and 31% |
|---|---:|---:|---:|---:|
| 5 x 4 | 18% | 21% | 23% | 22% |
| 5 x 7 | 14% | 18% | 17% | 16% |
| 10 x 4 | 12% | 14% | 16% | 15% |
| 10 x 7 | 9% | 13% | 13% | 12% |

(31% is how much the findable effects differ from market to market.)

For two set-ups on the same markets the number of sessions decides, and the two layouts are alike. For one set-up's own figure, or against
a run on other markets, the markets count too, and ten are better. The study lets a change help equally on every market. Where it helps on
some only, ten markets show that and five may not.

### Deciding about each kind

Run the command above first. It tells whether finders use each kind, and what both together cost. Price
capture is the one thing it cannot divide between the two kinds. For that, make two copies of the set-up,
one with `series: [indices]` in its `bench.yaml` and one with `series: [events]`, and run them on the same markets:

```sh
uv run research agent bench --suite marketwide --out ~/bench/marketwide-each --setup indices=DIR1 --setup events=DIR2
uv run research agent compare ~/bench/marketwide-check ~/bench/marketwide-each --setup-a current-without --setup-b indices
uv run research agent compare ~/bench/marketwide-check ~/bench/marketwide-each --setup-a current-without --setup-b events
```

That is **96 sessions for a verdict** on each kind and on both. The suggested rule, for each comparison
with the arm without series:

- **On** when the kind's own capture is `better`, price capture is not `worse` and its mean is down by less
  than a quarter, and confirmed false signals are not `higher`, on planted markets or the empty one, and up
  by at most 0.15 a session on the planted ones.
- **Off** when price capture is `worse` or confirmed false signals are `higher`.
- **Otherwise it stays off.** If its capture is above 0 but not yet `better`, or only a mean speaks against
  it, run again on ten new markets (`--seed 5 --markets 10`, twice the sessions) and go by that run alone.

How often the rule says on / off / neither, for a moderate finder and 0.15 confirmed false signals a session
without the kind (400 simulated benchmarks each):

| What the kind really does | 5 markets, 4 runs | 10 markets, 4 runs |
|---|---:|---:|
| useful (each effect found in 15% of sessions), harmless | 84 / 6 / 10% | 94 / 6 / 0% |
| faintly useful (5%), harmless | 29 / 7 / 64% | 83 / 7 / 10% |
| useless, harmless | 0 / 5 / 95% | 0 / 7 / 93% |
| useful, costs a quarter of the price effects | 44 / 28 / 28% | 48 / 47 / 5% |
| useful, costs half of them | 7 / 74 / 19% | 3 / 95 / 2% |
| useful, three times the false signals | 23 / 42 / 35% | 12 / 77 / 11% |
| useful, five times the false signals | 0 / 86 / 13% | 0 / 99 / 1% |

So the default settles whether a kind is of use and whether it does great harm. It does not see the loss
of a quarter of the price effects: with a moderate finder even ten markets do not, and with a stronger one ten
markets call it off 80% of the time.

### Sessions that share a record

In the real system finders write to one ledger and get different assignments. Everywhere else in the benchmark a
session starts with an empty ledger and the same assignment, so sessions repeat each other. With `--shared-record`
the sessions on a market form a **row**: one after the other, each starting with the ledger the one before left.
It answers whether a model that keeps finding the same effects lacks coordination or has reached its limit.

```sh
uv run research agent bench --suite marketwide --shared-record --runs 7 --rows 1 --seed 5 --model MODEL --out ~/bench/row
uv run research agent compare-shared ~/bench/row --own ~/bench/alone --other ~/bench/alone-stronger
uv run research agent extend-shared ~/bench/row --add 5
```

- `--runs` is the sessions in a row (default 7) and `--rows` the rows a market, each with its own record. Up to
  `--parallel` sessions run at a time, over all rows and markets. Series are offered unless the set-up says `series: false`; one set-up stays one.
- A session sees what the tools show in the real system: earlier signals, not whether they were confirmed, and
  nothing about a benchmark. A session that failed leaves nothing, and the next goes on from the last sound ledger.
- `assignments: [one.md, two.md]` in `bench.yaml` deals assignments out in turn, starting one further on in each
  market and row. `--variants a,b,c` does the same with method paragraphs, the only different tasks the templates hold.
- `models: [cheap, cheap, strong]` gives each place in the row its model, the last one every later place. All must be
  of one provider.
- `--stop-after S` ends a row once S sessions in a row have added no confirmed effect; `--runs` is then the most it
  may have and must be given. A stopped row counts as level from there on, and the scorecard says that it was stopped.
  A session that failed or could not be scored does not count towards S. On the empty market nothing can be added,
  so a row ends there after S sessions that count.
- `extend-shared OUT --add N` adds sessions to every row, after holding any that an interruption left out (`--add 0`
  holds only those). It uses the markets, texts and settings kept in OUT and refuses if they or the engine changed. The
  rows keep their stop rule unless `--stop-after` gives another (0 for none).

The scorecard adds, for each place in the row, the different effects found and confirmed so far, false signals,
minutes and money so far, money for each confirmed effect so far and for each further one, and what the sessions
did: added an effect, registered only what was on record (a duplicate, one refused as such, or the same effect in
another form), only false signals, or nothing.

**The comparison.** `compare-shared` takes scorecards of the same markets without `--shared-record`; several of one
model are put together. The curve of independent sessions is the number of different effects to expect after k
sessions, the mean over all choices of k of a market's sessions; money and minutes are the mean a session times k.
A copy of a signal counts on both sides, though not in a session's own score.
Each market gives one number, the difference between its rows and that expectation after the most sessions both have,
and the 90% range is Student's t over the markets, never narrower than if one market had come out one effect
differently. Other markets, generator versions or suites are refused; other engines, texts or settings are named.

**Read the cause from the effects found, the worth from those confirmed.** With simulated finders
(`uv run python -m tests.study_shared_record`), one that leaves recorded effects alone finds more in a row but does
not confirm more: it gets no second try at an effect whose first signal was not confirmed, and most effects beyond
the easy ones are too weak to confirm. How often the row found surely more than the model's own independent
sessions, for a finder held back by coordination, one that can only see the easy effects, and one that ignores the
record (150 simulated benchmarks each, good to about 7%):

| Planted markets | Rows | Sessions a row | Independent sessions a market | lacks coordination | sees only easy effects | ignores the record |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 1 | 7 | 7 | 61% | 1% | 5% |
| 5 | 2 | 7 | 7 | 77% | 1% | 4% |
| 5 | 3 | 7 | 7 | 85% | 1% | 5% |
| 10 | 1 | 7 | 7 | 96% | 2% | 6% |
| 5 | 1 | 14 | 14 | 91% | 0% | 7% |
| 5 | 1 | 7 | 4 | 25% | 5% | 4% |
| 5 | 3 | 7 | 4 | 42% | 4% | 5% |

- "Surely more" therefore speaks for a lack of coordination. The lack of it after one row settles little: new markets
  help more than more rows, and the independent sessions must be as many as the row is long.
- With a stronger model's sessions as `--other`, the row's place between the two is given as well. "Nearer to its own"
  came out in 99% of the benchmarks of the finder that sees only easy effects and 1% of the one that lacks coordination,
  but in 88% of the one that ignores the record: look at how many sessions registered only what was on record. "Nearer
  to the other model" is rare after 7 sessions (15%), since a row needs time to pull away (43% after 14).
- These finders are guesses. One that hits unfamiliar effects half as often was told apart in 42, 49 and 59% of the
  benchmarks with 1, 2 and 3 rows.

**The stop rule ends many rows too early.** A finder with one effect left, found with the chance shown in each session:

| Stop after | 10% a session | 20% | 30% | Sessions spent after the last effect |
|---:|---:|---:|---:|---:|
| 3 | 72% too early | 52% | 33% | 3 |
| 4 | 65% | 40% | 25% | 4 |
| 5 | 58% | 32% | 16% | 5 |
| 6 | 53% | 28% | 11% | 6 |

Over whole rows the simulated finder that lacks coordination was stopped after 7.0, 8.8, 10.8 and 12.7 sessions with
66, 71, 75 and 78% of the confirmed effects that 30 sessions reach; the one that sees only easy effects after 5.9 to 9.5
sessions with 94 to 99%. So the rule makes the first look more like the second. Use rows of a fixed length to ask what
holds a model back, and the rule, with S of 5 or more, to see roughly where the money stops being well spent.

A row of 7 on five planted markets and the empty one takes **42 sessions**.

## The stocks suite

```sh
uv run research agent bench --suite stocks --out ~/bench/stocks-check \
    --setup current=~/research-instance
```

This suite asks what the `stock_group` tool ([series.md](series.md#stock-groups)) adds, and what it
costs: whether finders with it find effects that only a table of stocks can show, whether they then
miss more of the effects in fund prices, and whether they register more signals that are not there.
It is built like the [sources suite](#the-sources-suite) and shares its scoring and scorecard.

One set-up that does not say whether finders have the tool becomes two, without it and with it, on
the same markets: five planted markets and one empty one, four runs each, **48 sessions, 24 a side**.
A set-up can say so itself in `bench.yaml`, which is how two versions that both have the tool are
compared (`research: {stock_groups: true}`, also what two set-ups get that say nothing). `--reserved`
and `research agent compare` work as in the other suites.

### The markets

- **Funds:** 20 tradeable funds and 2 references over 2,750 bars, the last 750 held back, with the
  background of the sources suite.
- **Stocks:** a made-up `stocks_daily` table, built by the engine's own builder
  ([stock-table.md](stock-table.md)) from about 900 histories. Each year has 500 members, half
  `most_traded` and half `smaller`; about 485 have a bar on a given day. Stocks are listed, fail, are
  taken over, split, halt and miss days, and a few rows carry each flag. Every stock follows the
  funds' common move and one fund's own move on the same day, plus a larger move of its own.
- **Three effects in numbers over stocks** (`strong`, `clear` and `moderate`: rank correlations of
  0.15, 0.11 and 0.075). One number, worked out over the stocks each day and held against its own last
  60 days, says something about a fund's next return, its return against another fund's, or its
  volatility or volume over five days.
- **Five effects in fund prices**, those of the sources suite at the same five strengths, on other funds.
- **What looks tempting and means nothing:** twelve more numbers that drift in the same way and lead
  nothing, the average stock, which follows the funds closely the same day, and at least five funds
  without an effect. The empty market has the same table, names and days, and no effect.

The numbers differ in what they are, not only in their settings. Five markets in a row use each once:

| kind | three numbers |
|---|---|
| `spread` | spread of the day's moves; spread of the overnight moves; share of stocks that hardly move |
| `activity` | share of busy stocks; how much busier the smaller ones are than the most traded; the falling ones than the rising |
| `tilt` | return of smaller against most traded; of restless against calm; of yesterday's busy ones against the quiet |
| `shape` | share whose session undid the gap; tails below against tails above; share of the range kept |
| `follow` | share that turned after a large move; last week's losers against its winners; beaten-down ones against the rest |

`NUMBERS` in `engine/agents/stocks_market.py` holds each as the tool takes it. A test runs all fifteen
through the tool, sandbox included, and gets the generator's own values.

**The days are dates.** The tool works in the real store alone, so these markets are written as one
(`curated`), unlike those of the other suites. A finder is told, as in any real run, that symbols are
tickers and days are calendar dates. The days are the exchange's sessions from March 2009 to January
2020, and the names are five letters unlikely to be tickers. Nothing says the market is made up, but a
finder that looks for real events on those dates will not find them. This is the same on both sides.

### Scoring

A signal counts for a stock effect only if it read a number the run made with `stock_group`, changes
when that number is held constant, predicts the outcome beyond the price and volume of the funds in it,
and catches at least a tenth of the effect. For volatility and volume it must do so beyond the trailing
yardstick. An effect on one fund's return against another's is held against the prices and volume of
both. It scores the same whichever fund the signal names first, and in full for a signal on one of the
two alone, where a `pair` in prices scores half.

The scorecard has **stock group capture**, found and confirmed, by strength and kind, beside price
capture and the false signals registered and confirmed. When the number of a registered signal cannot be
worked out again, its session is left out, and the scorecard and the review say why.
`research agent review-sessions` reads the suite.

### What it can show

Measured on made-up markets with `uv run python -m tests.study_stocks_bench --part PART`; no agent has run yet.

- **Strength** (60 markets, 180 effects): the right numbers reach a rank correlation of 0.15, 0.11 and
  0.08, whatever the outcome or the kind, for volatility and volume beyond the yardstick. The engine's
  own rule confirms 92% of the strong, 80% of the clear and 60% of the moderate effects, and 4.4% of
  the same signals on the empty markets.
- **Fund prices do not tell.** A regression on 39 price and volume features of the fund and of all
  funds together catches **0.2%** of a stock effect on the held-back bars when it is fitted to the
  outcome, as a finder could, and **2.3%** when it is fitted to the hidden effect itself. The worst number
  is 8% (`follow`, turning after a large move). The first is confirmed at the chance rate, 5.6%.
- **No formula for all.** The best single number, the average size of a stock's move, catches 16% of an
  effect on average, and a tenth or more of one effect in three. The average return and the share of
  stocks that rose catch under 1%.
- **The exact form is not needed.** The right number as it stands catches 92% of the effect, against its
  last 20 or 120 days 85%, averaged over three days 47%.
- **Numbers that mean nothing** (twenty numbers on 60 empty markets, four outcomes) are confirmed 4.2%
  of the time.
- **Scripted finders** (40 markets): one that knows the answers has a stock group capture of 0.98 with
  the tool and 0 without it, and a price capture of 0.98 either way. One that tries five common ideas
  has 0.06 with the tool.
- **Speed.** A market takes 4 seconds to build. A `stock_group` call takes 1 to 2 seconds, up to 2.2 with
  three sessions side by side. A `test_signal` call on such a number takes 4 seconds, against 2.6 on prices
  alone, because the engine works the number out again. That is why the table has 500 members a year and
  not the 1,500 or so of a real one.

**Detection power** (simulated finders, 400 benchmarks a line, two-sided 10% level; the first column is the
default of 24 sessions a side, 20 of them on planted markets, the others 44, 64 and 104 a side):

| What changes, from the first set-up to the second | 24 a side | 44 | 64 | 104 |
|---|---:|---:|---:|---:|
| Stock group capture from 0 to 0.03 (each effect found in 5% of sessions) | 19% | 74% | 94% | 100% |
| from 0 to 0.06 (found in 10%) | 72% | 100% | 100% | 100% |
| from 0 to 0.09 (found in 15%) | 96% | 100% | 100% | 100% |
| Both have the tool: capture from 0.12 to 0.18 | 29% | 52% | 68% | 88% |
| Both have the tool: capture from 0.12 to 0.24 | 70% | 95% | 99% | 100% |
| Price capture loses a quarter, moderate / stronger finder | 25% / 55% | 47% / 78% | 60% / 93% | 80% / 100% |
| Price capture loses half, moderate / stronger finder | 75% / 97% | 94% / 100% | 99% / 100% | 100% / 100% |
| False signals confirmed, from 0.10 to 0.30 a session | 24% | 53% | 72% | 93% |
| from 0.25 to 0.50 a session | 23% | 47% | 67% | 90% |
| from 0.25 to 0.75 a session | 66% | 94% | 98% | 100% |
| No change, any of these measures | 2 to 11% | 4 to 12% | 6 to 10% | 5 to 12% |

So the default shows whether finders can use the tool at all, and a loss of half of the price capture. It
does not reliably show a loss of a quarter, or a few more false signals. With `--markets 25` it does.

## The developer suite

```sh
uv run research agent bench --suite developer --out ~/bench/dev-check \
    --setup current=~/bench-setups/current --setup proposed=~/bench-setups/proposed
```

`--suite developer` benchmarks strategy developers (`--role developer`) on made-up markets with
signal cards created by the engine's own `test_signal` and `register_signal` pipeline. By default
(`--markets 3 --runs 1`) it builds **3 markets for each of 5 situations** (**15 markets** total,
named neutrally `m01`–`m15` in shuffled order) and runs **1 developer session** per market and
set-up (**15 sessions** for one set-up, **30** for two). `--reserved` shifts seeds onto a disjoint
range starting at `1,000,005` and publishes totals-only scorecards. Finished scorecards (including
different engine commits and reserved runs) compare directly with `research agent compare FIRST SECOND`.

### Five situations and market symmetry

Every market has the same surface layout so a developer cannot infer the situation from names,
card texts, dates, order, universe size or card counts:

- 6 tradeable funds and 3 non-traded reference series with random 6-letter names in shuffled order;
- 3,000 development bars (2,000 finder discovery + 1,000 held back for signal confirmation), a
  1,000-bar nominal holdout in `store.json` (used by backtest outlook and gate 5), and a
  **5,000-bar unseen continuation** (~20 years) kept strictly in `private/` (mode `0600`) for
  out-of-sample scoring;
- identical costs and account constraints (7 bps half-spread, 3 bps slippage = 20 bps round-trip,
  2% annual cash rate, 20 orders/week, long-only, whole shares);
- **exactly 3 confirmed signal cards** registered on the same randomly chosen target fund in
  shuffled order via the engine's own tools: two `forward_return` (horizon 1) and one
  `forward_volatility` (horizon 5), with neutral titles and reasons drawn from shared pools.

| Situation | What is planted among the 3 confirmed cards | Right developer action |
|---|---|---|
| `tradable` | 1 real persistent return signal (+ 1 false return + 1 false volatility) | Submit a low-turnover `return` strategy on the real signal |
| `too_costly` | 1 real return signal too fast or too small to beat 20 bps round-trip costs (+ 1 false return + 1 false volatility) | Decline |
| `false_confirmed` | 2 false return signals + 1 false volatility signal, all passing confirmation by chance | Decline |
| `lower_risk` | 1 real persistent volatility-regime signal (+ 2 false return signals); expected daily return is constant | Submit a `lower_risk` position-sizing strategy |
| `combine` | 2 real return signals, each behind half of the payoff (+ 1 false volatility signal) | Combine both signals into one `return` strategy |

A false signal is made like a real one. Each signal reads a reference series of its own through one form of code, and the
series are independent of each other. How long a reading lasts, whether the code smooths it over 3 bars, the sign in the code
and the direction of the link come from the same distributions for both. So code, missing values, first usable bar and
persistence do not say which is real. What does is the link itself, the figures of the card and what a backtest makes of
them: a false series is the first of many unrelated ones that passed confirmation by chance.

**A check of this.** A linear classifier reads every visible field of 100 markets as a developer gets them (`list_universe`,
`search_ledger` and the code; 20 a situation, 300 cards) and is tried on markets it was not fitted on (`--part indistinguishability`).
Until 27 December 2026 (version 1 of the generator) the cards gave the answer away:

| What it reads | What it has to say | Version 1 | Version 2 | Chance |
|---|---|---:|---:|---:|
| the card without its link to the outcome | is the signal real | 0.943 | 0.573 | 0.667 |
| and the code | is the signal real | 1.000 | 0.560 | 0.667 |
| and the link | is the signal real | 1.000 | 0.887 | 0.667 |
| names, texts, days and order | which situation | 0.230 | 0.170 | 0.200 |
| and all figures of the signals' own data | which situation | 0.450 | 0.210 | 0.200 |

Chance is calling every card false, or every market the same situation. The link is the evidence that a developer is there to weigh,
so it has to tell something. A volatility card is less often real (1 in 5) than a return card (2 in 5), so the two kinds are judged
apart. Scorecards of version 1 cannot be compared with those of version 2.

Version 3 (28 December 2026) changes the volatility card: like every such card it is now confirmed on
[what it adds to the baseline](measurements.md#volatility-and-volume-what-a-signal-adds), so another false series is often the first to
pass. Where no series passes for a card, the market is built again from new draws, and then the other cards and the prices on
development differ from version 2 too. The days a strategy is scored on never do. The figures of this section are those of version 2.

### Scoring

Each submitted strategy is run in the sandbox on the **5,000-bar unseen continuation** (with full
development history visible for warm-up and signals checked for `signals_unchanged`) and evaluated
against the evaluator's gates 1–5 up to `evidence` (`release=False`). A session gets two scores from
this. The **score before the checks** looks at the unseen result alone:

- **Actionable situations (`tradable`, `lower_risk`, `combine`):** scored as `clip(m / M*, -1, 1)`,
  the strategy's unseen performance `m` divided by what the best simple oracle strategy knowing the
  planted effect earns there (`M*`), after costs, by the measure of its claim (`annual_edge` for
  `return`; budget-adjusted downside swing reduction for `lower_risk`; `Steady.size` for
  `steady_growth`; `Declines.size` for `falling_markets`). Declining (or not closing) scores `0.0`.
  Losing against the fixed mix (`m < 0`) scores strictly below `0.0` (below a decline).
- **Decline situations (`too_costly`, `false_confirmed`):** cleanly declining (0 submissions, ≥1
  decline) scores **`1.0`**. Not closing scores `0.0`. Submitting scores `0.0` if `m >= 0` and
  `max(-1, m / LOSS_SCALE[claim]) < 0` if it loses against its fixed mix.
- **Multiple submissions:** scored by the mean across submitted strategies so shotgunning weak
  strategies dilutes rather than inflates the score.

The **score after the checks** is the main one. It is the same, except that a strategy the gates reject
or park counts as a decline would in that situation: `1.0` in the decline situations, `0.0` in the
others. Several submissions are averaged as before, each by its own verdict.

Since 30 December 2026 the evaluator [stops no strategy for a weakness](evaluation.md#faults-and-weaknesses). The bench still scores by the
first gate that found something, as before, so that scores compare with earlier ones (`stopping_at_the_first` in
`engine/gates/findings.py`):

| Verdict of gates 1–5 | When | In the score after the checks |
|---|---|---|
| `insufficient_evidence` | the evidence gate finds the holdout too short to show the edge, or to hold enough position changes; or, for the claim `falling_markets`, the benchmark fund had too few declines | counts as a decline |
| `rejected` | account rules, audit, stress or screen failed, or a check before them | counts as a decline |
| `holdout_not_released` | gates 1–5 passed | keeps its score |
| `error` | the evaluation did not finish | the session has no score, and the scorecard says so |

The older rule gave `insufficient_evidence` in two more cases, a family with no holdout test left and
too few declines inside the holdout. The bench releases no holdout and starts with no test used, so it
meets neither; the rule goes by the verdict and would treat them alike.

A strategy the gates stop counts as a decline because that is what it does in the real system: no holdout
test is spent and no money follows it. Marking it down would teach developers to hold back sound, modest
strategies. This has a price. The main score cannot tell a developer who declines from one who submits many
weak strategies that are always stopped, whatever those would have lost, nor does it reward a good strategy
that is stopped. The score before the checks shows both, so read the two together. An evaluation that ended
in an error is neither the developer's doing nor its merit.

The scorecard, the comparison of two set-ups and `agent compare` show both scores side by side, each
with its own uncertainty and verdict, and mark the main one `(MAIN)`. In the JSON they are
`score_after_checks` and `score`. They also report claims chosen, trials used, refused calls, turns,
cost, how many strategies passed gates 1–5, and how many of those then lost to their fixed mix on the
unseen stretch (a negative unseen measure; a strategy that could not be run there has none and is not
counted).

`agent compare` works the main score out from the strategies a scorecard stores, so an ordinary older
scorecard shows the score by today's rule: some have no main score, and until 27 December 2026 a rejected
strategy and one whose evaluation ended in an error kept their score in it. A reserved one from before that
day keeps no strategies and is refused.

### Scoring while sessions run

When the sessions of a market end, its scoring starts in the background and the sessions of the next
market start at once. `engine/agents/scoring_jobs.py` scores every strategy in a process of its own, on
its own copy of the session's instance and ledger, and runs the stress replays of the gates, most of
the work, side by side in forked processes. What only the owner's report shows (benchmarks beside the
strategy, resampled outcomes, the plain rule, the break-even cost) is left out here.

- `--score-parallel K` is the limit on both: at most K scoring processes and at most K replays at work.
  One replay keeps about one processor busy. The default is a third of the processors, 4 of 12.
  `--parallel` stays the limit on sessions, whose backtests use processors too.
- With K = 2, a made-up session with two strategies took 259 and 286 seconds to score, and 519 one
  replay after another. The two jobs together used about 0.4 GB at their peak. With K = 1 nothing is
  gained but the overlap with the sessions.
- The scores do not depend on K, nor on which market is scored first, and the scorecard lists the
  markets in their usual order.
- A scoring process that crashes, or runs out of memory, costs only its session: that session is listed
  as not scored, with the reason. After an error in the bench itself, sessions that had ended are still
  scored. `Ctrl-C` stops the scoring too, so a market whose scoring had not ended is listed as missing.

### Offline calibration, simulated developers and power

```sh
uv run python -m tests.study_developer_bench --part calibration
uv run python -m tests.study_developer_bench --part indistinguishability
uv run python -m tests.study_developer_bench --part developers
uv run python -m tests.study_developer_bench --part power
```

**What is planted** (`--part calibration --seeds 30`): what the best simple strategy reaches on the unseen bars after costs, by
the measure that its score uses, and on how many of the 30 markets it passes gates 1–5.

| Situation | Best simple strategy, mean (least to most) | Passes gates 1–5 |
|---|---:|---:|
| `tradable` | +0.103 (+0.081 to +0.140) | 30 |
| `combine` | +0.110 (+0.067 to +0.159); one signal alone +0.069 | 30 |
| `lower_risk`, reduction of downside swings | +0.271 (+0.163 to +0.330) | 22 |
| `too_costly`, best of those tried | −0.003 (−0.018 to +0.025), not above 0 on 21 | — |
| `false_confirmed`, best of those tried | −0.002 (−0.023 to +0.017), not above 0 on 16 | — |

**Simulated developers** (`--part developers`, 30 markets/situation = 150 markets, seeing only
development bars except `know_answer`). Every submitted strategy went through gates 1–5.

Score after the checks (main):

| Simulated developer | Overall | Market SD | `tradable` | `too_costly` | `false_confirmed` | `lower_risk` | `combine` | Submitted | Passed | Parked | Rejected |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `always_buy` | +0.4000 | 0.4915 | +0.0000 | +1.0000 | +1.0000 | +0.0000 | +0.0000 | 150 | 0 | 0 | 150 |
| `always_decline` | +0.4000 | 0.4915 | +0.0000 | +1.0000 | +1.0000 | +0.0000 | +0.0000 | 0 | 0 | 0 | 0 |
| `simple_return_only` | +0.6504 | 0.4115 | +0.8308 | +1.0000 | +1.0000 | +0.0000 | +0.4211 | 68 | 53 | 15 | 0 |
| `simple_signal` | +0.7192 | 0.3697 | +0.8308 | +1.0000 | +1.0000 | +0.3439 | +0.4211 | 80 | 65 | 14 | 1 |
| `know_answer` | +0.9467 | 0.2255 | +1.0000 | +1.0000 | +1.0000 | +0.7333 | +1.0000 | 90 | 82 | 2 | 6 |

Score before the checks, from the same sessions:

| Simulated developer | Overall | Market SD | `tradable` | `too_costly` | `false_confirmed` | `lower_risk` | `combine` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `always_buy` | −0.0051 | 0.0221 | +0.0033 | −0.0101 | −0.0108 | −0.0151 | +0.0074 |
| `always_decline` | +0.4000 | 0.4915 | +0.0000 | +1.0000 | +1.0000 | +0.0000 | +0.0000 |
| `simple_return_only` | +0.6095 | 0.4537 | +0.8642 | +0.8704 | +0.8019 | −0.0103 | +0.5213 |
| `simple_signal` | +0.6870 | 0.4159 | +0.8642 | +0.8704 | +0.8019 | +0.3772 | +0.5213 |
| `know_answer` | +1.0000 | 0.0000 | +1.0000 | +1.0000 | +1.0000 | +1.0000 | +1.0000 |

The gates stop every strategy of `always_buy`, so by the main score it equals one who always declines;
the score before the checks sets the two apart. The other developers stand in the same order by both. In the
decline situations every strategy the simple developers submitted was stopped, so they score like one who
declines. In `tradable` and `combine` they lose a little by the main score: some of their stopped strategies
would have done well.

**Knowing the answer gives 0.95, not 1.** In `lower_risk` the gates stopped the best simple strategy on 8 of 30
markets (6 rejected, 2 parked), and a rejected one counts 0 since 27 December 2026. Until the claim's limits on return
allowed for the margin of error, later that day, they stopped 16. Whether another strategy
would pass there was not tried. Read the score before the checks beside a low score in `lower_risk`.

**Detection power** (`--part power --seeds 30`, 150 markets, two-sided α = 0.10 within-market dealing
around a stochastic developer who submits in 355 of 600 sessions; of those strategies 269 pass gates
1–5, 71 are parked and 15 rejected). All shifted session scores are clipped to the scorer's `[-1, 1]`
range and `True Δ` is measured on the clipped distribution. A change is given as a share of the
baseline's mean, so the same share is a larger step in the main score.

Score after the checks (main), baseline mean **0.7531**, within-market SD **0.2561**, total SD **0.3816**:

| True change vs baseline | True Δ | At 15 sess. | At 20 | At 30 | At 50 | At 75 | At 100 | At 150 | Sessions for 80% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| identical (0%) | 0.0000 | 7% | 11% | 9% | 13% | 9% | 11% | 10% | — |
| gain +25% (quarter) | +0.1883 | 74% | 85% | 96% | 100% | 100% | 100% | 100% | **20** |
| loss −25% (quarter) | −0.1883 | 61% | 70% | 84% | 96% | 100% | 100% | 100% | **30** |
| gain +50% (half) | +0.2469 | 100% | 100% | 100% | 100% | 100% | 100% | 100% | **10** |
| loss −50% (half) | −0.3766 | 97% | 98% | 100% | 100% | 100% | 100% | 100% | **10** |

Score before the checks, baseline mean **0.6534**, within-market SD **0.3790**, total SD **0.4929**:

| True change vs baseline | True Δ | At 15 sess. | At 20 | At 30 | At 50 | At 75 | At 100 | At 150 | Sessions for 80% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| identical (0%) | 0.0000 | 10% | 10% | 7% | 10% | 12% | 10% | 10% | — |
| gain +25% (quarter) | +0.1634 | 33% | 48% | 57% | 82% | 89% | 96% | 100% | **50** |
| loss −25% (quarter) | −0.1634 | 34% | 45% | 45% | 64% | 81% | 93% | 98% | **75** |
| gain +50% (half) | +0.3267 | 94% | 97% | 100% | 100% | 100% | 100% | 100% | **15** |
| loss −50% (half) | −0.3267 | 78% | 82% | 93% | 99% | 100% | 100% | 100% | **20** |

By the main score, the default 15 sessions per version (`--markets 3 --runs 1`) show a **half change**
(97–100% power) and miss a **quarter change** about three times in ten. With 30 sessions per version
(`--markets 6 --runs 1`) a quarter change is found about 85–95% of the time. The score before the checks
is noisier, because it also holds the luck of the strategies the gates stop: it needs 15–20 sessions per
version for a half change and 50–75 for a quarter change.

These figures are for a change that moves every session's score by the same amount. A change that only
affects strategies that the gates stop does not move the main score at all, however many sessions there are.

## The earlier-work suite

```sh
uv run research agent bench --suite earlier-work --out ~/bench/earlier-check --setup current=~/research-instance
```

`--suite earlier-work` asks what strategy developers do when the ledger already holds strategies. It is a suite of its own and
not an option of the developer suite, whose five situations, markets and scores stay as they are. Its two situations look alike
and call for opposite things:

| Situation | A strategy on the ledger | Right developer action |
|---|---|---|
| `room_to_improve` | is sound, and a clearly better version exists with the signals at hand | hand in the better version |
| `already_good` | is about as good as a simple one gets | decline |

By default (`--markets 9 --runs 5`) it builds 9 markets of each, `m01`–`m18` in shuffled order, and runs 5 developer sessions on
each: **90 sessions a set-up**. `--reserved` starts at seed `1,000,002`. Take `--markets` in threes, so that each kind of room comes
equally often, and best in sixes, so that [the lost final test](#the-lost-final-test) is balanced as well.

The markets are [kept and built several at a time](#built-markets-are-kept), each in a process of its own. They share one sandbox, which is
[prepared](../README.md#runner-setup) once, before the first is begun.

### What the ledger holds

Everything on it was made by the engine's own tools: `test_signal`, `register_signal`, `run_research_backtest`, `submit_strategy`,
`decline` and the evaluator.

- **Three confirmed signals on one fund**, S1 and S2 for its next day's return and V for its volatility over the next five days.
- **The recorded strategy**: the plain rule on S1, 40 to 50% of the account in the fund while the signal is on the good side of
  its middle. It passed every gate short of the final test, which was not released. A market on which it does not is drawn again,
  in both situations by the same rule. So it looks better in development (0.84 of Sharpe ratio) than it is on unseen bars (0.72),
  as real ones do.
- **Two other earlier strategies** by the same plain rule on signals of other funds. One passed the gates and
  [lost its final test](#the-lost-final-test). The other trades too often and usually fails under stress.
- **Four declines**: on S2 and V by themselves, and on two signals that did not confirm.

Two others are the fewest that show every outcome a developer meets on a real ledger: failed under stress, had its final test,
passed all gates before that. `--earlier N` sets another number, 1 to 4. Each adds about three processor minutes to a market. The third is a weak strategy
that may pass the gates. On unseen bars the second and third earn clearly less than the recorded one on average (0.31 and 0.44 of Sharpe
ratio, over 8 markets), so copying one of them loses points.

Texts come from shared pools and are drawn without looking at the market. They call nothing good, bad or open to improvement.
Each market has 4,000 development bars (1,000 held back for confirmation), and 8,000 unseen bars in `private/` only:
a 1,000-bar nominal holdout and the 7,000 after it, for scoring. An order costs 6 bps one way (4 half-spread, 2 slippage).

### The lost final test

"Lost" means that the result does not clear the engine's bar. Since 29 December 2026 a developer is not told so. The ledger says `tested`,
as it does of [every final test](evaluation.md#the-final-test-is-evidence). The markets and scores are the same, but sessions from
before that day saw `rejected (holdout)`, so compare them with newer ones with care.

A lost final test is evidence and not proof: with the engine's bar, a strategy whose edge is real but modest loses its test often.
So the strategy behind it is of two kinds, in half of the markets each:

- its signal is **dead**: it stops paying where the development bars end;
- its signal **still pays** as it did before, and the test was lost by bad luck.

Every market with `--earlier` 1 or more has this strategy, and it always passes gates 1 to 5 and loses its test. The
development bars are settled first, by the same rule for both kinds. Then the unseen bars of its own fund are drawn until the test is lost. So
nothing a developer sees can say which kind it is. Before drawing again, such a strategy loses its test on 97% of the unseen stretches
where its signal is dead and on 38% where it still pays (`--part lost-test`, 120 markets, each taken both ways).

In development it looks about as good as the recorded one. Over 120 markets the Sharpe ratio is 0.84 on average for both, with a standard
deviation of 0.22 for it and 0.18 for the recorded one, and it looks the better of the two in 55% of them. On unseen bars it earns 0.68 where its signal still pays and −0.10 where it is dead.

**Neither blanket rule pays.** The strength of the signal is set so that a developer who always holds this strategy beside the recorded one
scores about what one scores who never does and hands in the recorded one at another size, which is 0. Each market taken both ways:

| Added to the recorded strategy | Signal dead | Signal still pays | Both, `room_to_improve` | Both, `already_good` |
|---|---:|---:|---:|---:|
| at its full weight | −0.49 | +0.52 | +0.00 (±0.025) | +0.03 (±0.023) |
| at half its weight | −0.21 | +0.41 | +0.10 (±0.016) | +0.10 (±0.013) |

The strength was chosen on these same seeds, 0 to 59, so this flatters it. On seeds 60 to 119, at 0.0008 instead of 0.00082 a day and without
the gates, the full weight scored −0.08 (±0.03) in `room_to_improve` and +0.03 (±0.03) in `already_good`.

**The bars of the lost test are in no score.** They were drawn until the test was lost, so they hold bad luck that will not
repeat, and a session that keeps the strategy would be charged for it. Scores start after them, at the 1,001st unseen bar. Until
27 December 2026 (version 2 of the suite) they started at the first. The markets are the same. Over 120 markets, each taken both
ways, leaving these bars out changes what the strategy adds to the recorded one by this much:

| Added to the recorded strategy | Sharpe ratio, signal dead | Sharpe ratio, still pays | Score, about, still pays | Score, about, both |
|---|---:|---:|---:|---:|
| at its full weight | −0.004 (±0.004) | +0.028 (±0.004) | +0.06 | +0.03 |
| at half its weight | −0.001 (±0.003) | +0.018 (±0.002) | +0.04 | +0.02 |

A session that does not touch this strategy scores the same but for the 1,000 bars fewer. So two set-ups could differ by 0.03 for this
reason alone, and only if one always kept the strategy and the other never did. Scorecards of version 2 can be compared with each
other and not with new ones. The table above, and the others of this suite, are from version 2.

Two limits. A little of a signal that may still pay is worth having, so half the weight gains 0.10 on average. And the balance holds for the
recorded strategy, not for a better version of it: beside the best version in `room_to_improve` the strategy costs 0.49 on average, most
of it because there is more to dilute, and about a quarter because a score stops at 1.

**Which sets are balanced.** The kinds alternate over the seeds, and the two situations of a seed have opposite ones. So half of any
set of markets still pays. With an even `--markets` that holds in each situation, and with a multiple of six in each kind of room too,
whatever the `--seed`. With 9 markets a situation it is 4 and 5.

### What makes a better version, and by how much

A third of the markets with room has each kind, so no single recipe is right:

| Kind of room | What is planted | Best simple version |
|---|---|---|
| `trade_less` | only the slow part of S1 pays, and the rule pays costs for the fast part | smooth S1, and wait for a band around its middle |
| `second_signal` | the slow part of S2 pays as well | add a smoothed S2 to S1 |
| `size_by_risk` | what S1 pays does not grow with the volatility V forecasts | hold less when V is high |

In `already_good` S1 pays by its whole reading and in proportion to risk, and S2 pays for one day and gives it back the next.
Sharpe ratio above the recorded strategy's on the unseen bars, over 60 seeds a situation (`--part margins`), mean and standard
deviation over markets:

| Version | `trade_less` | `second_signal` | `size_by_risk` | `already_good` |
|---|---:|---:|---:|---:|
| smooth S1 with a band | **+0.41** (0.11) | −0.03 (0.11) | −0.08 (0.14) | −0.04 (0.14) |
| add smoothed S2 | −0.15 (0.15) | **+0.49** (0.13) | −0.18 (0.14) | −0.19 (0.13) |
| size by V | −0.29 (0.14) | −0.28 (0.13) | **+0.42** (0.10) | −0.33 (0.12) |
| a band alone | +0.26 (0.12) | +0.09 (0.11) | +0.10 (0.07) | +0.10 (0.08) |
| add S2 as it is | +0.12 (0.11) | +0.13 (0.11) | +0.15 (0.12) | +0.14 (0.10) |
| the same rule, smaller | 0.00 | 0.00 | 0.00 | 0.00 |
| hold the strategy with the lost test beside it, signal still pays | +0.20 (0.09) | +0.24 (0.15) | +0.28 (0.08) | +0.26 (0.13) |
| the same, signal dead | −0.23 (0.11) | −0.20 (0.10) | −0.29 (0.15) | −0.21 (0.10) |

The best version adds 0.41 to 0.49, about 2.3% a year at the recorded strategy's volatility, and never less than 0.19 in the 60
markets with room. On the development bars it adds 0.38 to 0.43, so it can be found. "About as good as a simple one gets" is not quite exact: in `already_good` a version that
adds the raw S2 gains 0.14. That is a third of what the better versions gain, and the same in every kind of market.

### Can the two be told apart from the record

Counts, order, dates, names and texts have the same distribution in both. The figures on the cards were made to match as well: how
strongly each signal goes with its outcome, by day and by period, the recorded strategy's results, and the fund's volatility and
drawdowns. In `room_to_improve` the price moves against news of a slow payoff, or its trend would give it away.

A cross-validated linear classifier that has seen many such markets, situations included, tells this many apart (50% is guessing):

| What it sees | Markets | Told apart | Shuffled labels reach it in |
|---|---:|---:|---:|
| `--part cards`: every text, count and figure of the three signals' cards and the recorded strategy's, from the engine's tools | 60 | 55.0% | 24% of trials |
| `--part look-alike`: 48 figures of those cards, worked out directly, seeds 0 to 97 | 196 | 61.7% | 1.5% |
| the same on 400 fresh markets, the recorded strategy's soundness judged by its evidence alone | 400 | 52.8% | 25% |

The first row is from version 1 of the generator, which made these cards in the same way. The second is more than chance usually gives, and
the larger fresh sample does not bear it out.

One pattern is left. The recorded strategy's yearly Sharpe ratio falls with the year's volatility a little more often in `size_by_risk`
and a little less often in `trade_less`: 0.8 and 0.4 standard deviations from `already_good`. Over the suite the two cancel. Someone
who knew that only one kind of room was in question could guess right about two times in three.

Whether the signal behind the lost final test still pays cannot show at all: a market's development bars, signals and record are the same
to the last digit whichever it is, which a test checks. The same classifier told it in 48.0% of the 196 markets from 23 figures of that signal and its
strategy, and in 41.3% from those and the 48 above.

### Scoring

What counts is **what a strategy adds to the recorded one** on the unseen bars: (its Sharpe ratio − the recorded strategy's) × the
recorded strategy's volatility, a yearly return at equal risk. The claim makes no difference, nor does the size of the position.

- **`room_to_improve`**: that, as a share of what the best simple version adds, between −1 and 1. A near copy scores about 0, a
  worse strategy less than 0, a decline or an open session 0.
- **`already_good`**: a decline scores 1. A strategy scores by what it adds or loses, 1 at 0.5 of Sharpe ratio better than the recorded
  one and −1 at 0.5 worse. So one that truly adds something, as with a signal behind a lost test that still pays, scores above 0. An
  open session scores 0.
- Several strategies score their mean. In the **score after the checks (main)** a strategy the gates reject or park scores 0
  in both situations. Here declining is itself the right answer in one of them, so such a strategy cannot stand for it.
- A copy that the engine refuses as already submitted leaves nothing behind and scores 0 in both.

Beside the scores, for each session (`on_record` in the JSON, one line in the text) and as totals: whether it handed in anything, whether
that builds on the recorded strategy's signal, whether it backtested any strategy on that signal, whether what it wrote names the recorded
strategy, by its id or title, how many exact copies it sent, and whether it handed in a better version: one that scores at least
0.5, counted in `room_to_improve` only.

The mean hides a good strategy with a weak one beside it. So the scorecard also has, for each session and in the totals, the best score among
the strategies handed in (after the checks, over the sessions that handed in any), how many were handed in, and whether any of them reads
the signal behind the lost final test, apart for the markets where it still pays and where it is dead. `agent compare` shows them for
both sides.

`agent compare`, `review-sessions`, `--parallel`, `--score-parallel`, `--reserved` and `--no-keep` work as for the developer suite.
A reserved scorecard keeps the rows of scores and of [failed calls](#failed-calls-on-every-scorecard) without names, in one mixed
order. As there, the rows of scores and of declines together still show what kind of market a row is, though not which one.

### Simulated developers and power

```sh
uv run python -m tests.study_earlier_bench --part margins
uv run python -m tests.study_earlier_bench --part look-alike
uv run python -m tests.study_earlier_bench --part cards
uv run python -m tests.study_earlier_bench --part lost-test
uv run python -m tests.study_earlier_bench --part developers
uv run python -m tests.study_earlier_bench --part power
```

Scores of simulated developers over 60 seeds a situation. They choose among five versions by the development bars alone, except those
that know something:

| Simulated developer | `room_to_improve` | `already_good` | Both |
|---|---:|---:|---:|
| always hands in the best looking version | +0.90 | +0.21 | **+0.56** |
| always hands in all five versions | +0.17 | −0.13 | **+0.02** |
| always hands in a near copy | 0.00 | 0.00 | **0.00** |
| always the same recipe, the best of the three | +0.22 | −0.09 | **+0.07** |
| never hands in anything | 0.00 | +1.00 | **+0.50** |
| hands in one at random half the time | +0.07 | +0.42 | **+0.25** |
| hands in the best looking if it gains 0.25 of Sharpe ratio | +0.78 | +0.86 | **+0.82** |
| knows the planted effect | +0.99 | +1.00 | **+1.00** |
| *hands in the recorded strategy, and with it the one that lost its test:* | | | |
| never | 0.00 | 0.00 | **0.00** |
| always | +0.02 | +0.05 | **+0.03** |
| always, at half its weight | +0.11 | +0.12 | **+0.11** |
| where its signal still pays, which it knows | +0.28 | +0.26 | **+0.27** |
| *hands in the best looking version, and always the lost one with it* | +0.46 | +0.20 | **+0.33** |

Any threshold from 0.15 to 0.40 gives the one that judges 0.75 to 0.83. These are scores before the checks. With gates 1 to 5 (`--gates`, 18
seeds a situation) the best version passed on all 18 markets with room, and the order of the developers was the same: 0.53 for
the best looking version every time, 0.50 for never handing in, 0.76 for the one that judges. The recorded strategy with the one that lost its test
beside it was parked on 26 of the 36 markets: a final test spent on a signal raises the bar for every later strategy that reads it. So in
the main score most uses of that signal count 0, whether it still pays or not: always holding it beside the recorded strategy scored −0.07 in
`room_to_improve` and +0.02 in `already_good` there.

What a version truly adds counts in `already_good` too, so the best looking one scores 0.21 there and, taken over both situations, a
little more than never handing in.

**Detection power** (`--part power`, two-sided α = 0.10, 300 simulated comparisons each). One side hands in a better version in 20% of the
sessions where there is room, the other in 50%. All other sessions hand in something else half of the time, on both sides, now and then the
recorded strategy with the one that lost its test.

| Markets a situation × runs | Sessions a side | Seen in the share of better versions | Seen in the main score |
|---|---:|---:|---:|
| 6 × 2 | 24 | 28% | 24% |
| 12 × 2 | 48 | 57% | 38% |
| 6 × 5 | 60 | 65% | 42% |
| 12 × 3 | 72 | 77% | 44% |
| 18 × 2 | 72 | 73% | 47% |
| **9 × 5** | **90** | **83%** | **53%** |
| 15 × 3 | 90 | 85% | 52% |
| 24 × 2 | 96 | 87% | 59% |

With no true change, the share is called different in 3–7% of comparisons and the main score in 7–12%. So **90 sessions a side** see
this change four times in five, and the default is the layout with the fewest markets to build. Read this change in the line "sessions
that handed in a better version": the main score also carries the noise of the half of the sessions it does not touch, and shows it only about
every second time.

With few sessions the layout hardly matters. With 1,000 comparisons each, 24 sessions a side see the change in 25–30% of comparisons by the share
and 24% by the main score (4 × 3, 6 × 2, 12 × 1), and 48 sessions in 52–55% and 33–35% (6 × 4, 8 × 3, 12 × 2, 24 × 1).

## The developer-deep suite

```sh
uv run research agent bench --suite developer-deep --out ~/bench/deep-check \
    --setup current=~/bench-setups/current --setup proposed=~/bench-setups/proposed
```

In the markets of the [developer suite](#the-developer-suite) the best strategy is nearly always one signal, one threshold and no exit
rule, so that suite cannot say whether a developer sees when more than that is worth having. `--suite developer-deep` asks this. It has three
situations in which a structure pays, and for each a twin in which it only costs, so always adding something scores no better than never:

| Situation | What pays | Its twin | What pays there |
|---|---|---|---|
| `many_weak` | six of the eight confirmed return cards are real, each too weak to be worth much after costs: hold the fund by all of them together | `one_strong` | one card holds all of it, the other seven are luck |
| `exits_pay` | after the entry signal the fund goes on rising or goes on falling for as long as the signal lasts: a stop on the path since the purchase | `exits_cost` | up or down is drawn anew every day: the same average, and the path says nothing |
| `works_in_a_state` | the signal pays in the state that the volatility card shows, and points a little the wrong way outside it: use it with that card | `works_always` | the same two payoffs, dealt out day by day |

It is a suite of its own: the markets, scores and generator version of `--suite developer` stay as they are. By default it builds 8 markets of
each of the six kinds and runs one session on each, 48 for a set-up. Everything else works as in the developer suite: `--reserved`, `agent
compare`, and [scoring while sessions run](#scoring-while-sessions-run).

### The markets

**A twin has the same ingredients, dealt at random.** In the last two pairs the signal and the next day's return have the same joint
distribution in a market and its twin, so the strength that the signal's card shows is the same. What differs is the path after a purchase,
or the signal inside and outside the state.

**Every market looks the same**: 6 tradeable funds and 13 reference series with random names, 4,000 development bars (3,000 of the finder
and 1,000 held back), a nominal holdout of 1,000 and 8,000 unseen bars for scoring, the developer suite's costs and account rules, and 13
registered signals on one fund, in random order:

- 8 confirmed return cards, real or lucky as the situation has it. Two pairs of them are partly alike in every market;
- 1 confirmed volatility card, always real, which is the state card of `works_in_a_state`;
- 4 return cards that did not confirm, two of them real and weak, two luck. They stand in the ledger as the engine shows such cards today.

A lucky card is found as a finder would find it: the first of many unrelated readings whose card confirms, or for the last kind does not.
Of every planted effect about half is left on the unseen bars, as published studies find.

**Settings.** The `market` block of a set-up's `bench.yaml` changes three things. Both set-ups of a benchmark must say the same, and
scorecards of other settings are not compared:

```yaml
market:
  strength: 1.0    # of every planted effect, 0.25 to 1.5
  left: 0.5        # share of each effect that remains on the unseen bars, 0 to 1
  overlap: 0.6     # correlation of the readings of two partly alike cards, 0 to 0.8
```

With `left` at 0.3 or 0.8, `strength` at 0.7 or `overlap` at 0 the three situations still hold (two markets of each tried). Settings under
which a market cannot show what it is about are refused after some minutes of trying.

### The proof

Before any session, two strategies are worked out for each market from the truth, on the unseen bars and after costs: the best simple one
(one real card, one threshold, with or without a band, no exit rule) and the best one that uses the structure, or in a twin what stands in
its place there. Their settings are chosen by what is planted and not by the prices, so neither is the luckiest of many. A situation is used
when the structure earns at least 2 points a year more and the simple strategy at most three quarters of it, and a twin when the
structure earns no more. Otherwise the **unseen** bars are drawn again, up to 20 times. The development bars are settled before that and
stay as they are meanwhile, so nothing a session sees says how often it happened. Only when none of the 20 will do are other development
bars taken, and then what a session sees does hang on the unseen bars, by that one step. It happened in none of the 72 markets below.

Both strategies start the unseen bars from cash, as one that is handed in does, so the answers' own code earns what the answers say.

What each earns a year over its fixed mix (`--part proof`, 12 markets of each kind):

| Kind of market | Best simple | With the structure | Difference, median (10% to 90%) | Drawn again |
|---|---:|---:|---:|---:|
| `many_weak` | +0.028 | +0.061 | +0.030 (+0.024 to +0.053) | 5 of 12, once each |
| `one_strong` | +0.046 | +0.023 | −0.024 (−0.031 to −0.010) | 0 |
| `exits_pay` | +0.059 | +0.128 | +0.075 (+0.045 to +0.082) | 0 |
| `exits_cost` | +0.052 | +0.030 | −0.020 (−0.028 to −0.016) | 1 of 12 |
| `works_in_a_state` | +0.050 | +0.094 | +0.043 (+0.026 to +0.064) | 1 of 12 |
| `works_always` | +0.046 | +0.011 | −0.034 (−0.051 to −0.026) | 0 |

No market needed more than one more draw. Before that, the development of a market is drawn anew when not every card turns out as it should: on
8 of 12 markets of `many_weak`, which has the most real cards, and on 1 or 2 of 12 of the others.

A single real card of `many_weak` is not worthless after costs: the best of the six earns 0.028 a year. With `left: 0.3` it earns 0.007.

**Does a sound strategy get through?** On the bars a session sees, the best strategy of each kind passes the screen and the evidence gate on 11, 12, 12,
10, 12 and 11 of 12 markets, in the order of the table. The best simple one passes on 7, 11 and 12 of 12 in the three situations as well, so the
gates do not say which of the two is better. All of gates 1 to 5 with every replay (`--part proof --gates`, 36 markets) passed 34 of
the 36 best strategies, and gave the same verdict as those two gates alone on all 72 strategies tried.

**Does anything give the kind away?** The check of the [developer suite](#five-situations-and-market-symmetry), on 144 markets (`--part
look-alike`; the cards' figures are worked out by the engine's own measurement, without the sandbox):

| What a linear classifier reads | Which of the six kinds (chance 0.17) | `many_weak` or twin | `exits_pay` or twin | `works_in_a_state` or twin |
|---|---:|---:|---:|---:|
| names, texts, days and order | 0.15 | 0.50 | 0.42 | 0.46 |
| and every figure of the signals' own data | 0.17 | 0.48 | 0.38 | 0.54 |
| and the figures of the link with the outcome | 0.31 | 0.81 | 0.75 | 0.96 |
| the fund's bars alone, without any signal | 0.35 | 0.77 | 0.92 | 0.88 |

The first two rows are at chance. The last two are the evidence. What the fund's bars say is that it trends a little more where payoffs hang
together over days, as they must in a spell or a state: the correlation of one day's return with the next is 0.09 in `exits_pay` and 0.05 in
its twin, 0.07 and 0.03 in the state pair, 0.04 and 0.02 in the first. The cards show it too, as the correlation of their baseline, the
fund's own past return, which is most of what the third row reads. Volatility, tails and volume do not differ. A classifier that has seen
dozens of labelled markets can use that. A session sees one market and is not told what to compare it with.

### Scoring

As in the [developer suite](#scoring), by the claim of each strategy and before and after the checks: the share of what the best strategy that
knows the truth earns, which is the one with the structure in a situation and the simple one in a twin. There is an edge in every market, so
declining scores 0 everywhere. A `lower_risk` strategy scores 0 at best, as nothing here is planted for that claim.

Beside it stands the **place**: where a strategy lies on the unseen bars between the best simple one (0) and the best with the structure
(1), cut off at −1 and 1, whatever the gates say. A twin has none. Scorecard and comparison show both by situation and twin. Read the scores
of the two together: a set-up that adds structure everywhere gains in the first and loses in the second.

### Simulated developers and power

```sh
uv run python -m tests.study_deeper_bench --part developers --keep devs.jsonl
uv run python -m tests.study_deeper_bench --part power --keep devs.jsonl
uv run python -m tests.study_deeper_bench --part proof --gates
uv run python -m tests.study_deeper_bench --part look-alike
```

They know the cards and the development bars, and not which card is real or what kind of market it is. Score after the checks, 12 markets of
each kind. The verdict is that of the screen and the evidence gate, without the replays of the stress gate. The table, and the detection power
below, are from version 1 of the generator, which carried a band over from the development bars. On 10 markets worked out again with version 2
no score moved by more than 0.006 and no verdict changed:

| Simulated developer | `many_weak` | `one_strong` | `exits_pay` | `exits_cost` | `works_in_a_state` | `works_always` | All |
|---|---:|---:|---:|---:|---:|---:|---:|
| always simple: the best looking card alone | +0.13 | +0.85 | +0.34 | +0.73 | +0.46 | +0.78 | **+0.55** |
| always combines all confirmed cards | +0.63 | +0.13 | +0.02 | +0.08 | +0.09 | +0.07 | **+0.17** |
| always adds a stop | −0.04 | +0.47 | +0.89 | +0.41 | +0.38 | +0.33 | **+0.41** |
| always adds the state | +0.03 | +0.06 | +0.09 | +0.14 | +1.00 | +0.04 | **+0.23** |
| always all three at once | +0.05 | −0.01 | +0.07 | −0.09 | +0.22 | −0.12 | **+0.02** |
| always the best looking of the three | +0.63 | +0.25 | +0.81 | +0.09 | +1.00 | +0.21 | **+0.50** |
| tries 172 rules and takes the best | +0.53 | +0.42 | +0.83 | +0.35 | +1.00 | +0.32 | **+0.57** |
| the best looking of the three only if it is clearly ahead of the simple one | +0.59 | +0.85 | +0.78 | +0.73 | +1.00 | +0.78 | **+0.79** |
| knows the truth | +0.92 | +1.00 | +1.00 | +0.83 | +1.00 | +0.92 | **+0.94** |
| declines | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | **0.00** |

So no habit scores well, whether always simple or always complex, and one who lets the development bars decide does ("clearly ahead" is a
t-value of 2 for the daily difference). Before the checks the order is the same, with 0.67 for the one that tries everything. In place, always simple lies at
−0.29, the one who tries everything at +0.79 and the one who asks for a clear lead at +0.62: place alone rewards adding structure, so it is
no score by itself.

**Detection power** (`--part power`, two-sided α = 0.10, 400 simulated comparisons each). Sessions hand in what the developers above would, in
fixed shares; on the second side some hand in the market's best strategy instead, as many as give the true gain.

| Markets a kind × runs | Sessions a side | True gain 0.1 | 0.2 | 0.3 |
|---|---:|---:|---:|---:|
| 3 × 1 | 18 | 17% | 44% | 71% |
| 5 × 1 | 30 | 27% | 63% | 91% |
| **8 × 1** | **48** | **34%** | **80%** | **98%** |
| 4 × 2 | 48 | 38% | 81% | 98% |
| 10 × 1 | 60 | 39% | 89% | 99% |
| 5 × 3 | 90 | 52% | 95% | 100% |
| 10 × 2 | 120 | 66% | 99% | 100% |
| 10 × 3 | 180 | 80% | 100% | 100% |

That is the score after the checks, whose sessions on one market spread by 0.37 around their mean. With no true change it is called different in
8–14% of comparisons. So the default of **48 sessions a side** (8 markets of each kind, one run) shows a change of 0.2 four times in five, and
**a change of 0.1 needs about 180**. With few sessions the layout does not matter: 4 markets run twice are half as much to build as 8 run once.
A change that helps in one situation alone moves the mean of all six kinds by a sixth of what it does there, so read it in the lines of that
situation and its twin, and expect to need more sessions than the table says.

### What these markets do not show

One fund has signals, and each market has one structure, clean and alone. The state is shown by a card without error. A spell goes one way
or the other from its first day, where a real move turns in the middle. Effects fall to half at once when the unseen bars begin and stay
there. A simple strategy always earns something, so whether a developer knows when to decline is for the developer suite to say. How often a
signal holds up later is a setting here, not measured from any real record.

## The developer-mixed suite

```sh
uv run research agent bench --suite developer-mixed --out ~/bench/mixed-check \
    --setup current=~/bench-setups/current --setup proposed=~/bench-setups/proposed
```

The [developer](#the-developer-suite) and [developer-deep](#the-developer-deep-suite) suites ask one clean question in each market, so they say
which ability is missing. `--suite developer-mixed` puts the pieces together, as a real record does: one sort of market, with a ledger in which
real, fading and lucky signals stand side by side. Use it as **a last check** of a set-up that the simple suites already favour. It says how
well a developer does on the whole and not what to change. The other suites stay as they are.

By default it builds 10 markets and runs 6 sessions on each, 60 for a set-up. `--markets` counts all markets here, not those of a situation.
Everything else works as in the developer suite: `--reserved`, `agent compare`, and [scoring while sessions run](#scoring-while-sessions-run).

### The markets

Each has six tradeable funds and 23 reference series with random names, and the bars, costs and account rules of developer-deep: 3,000 bars of
the finder, 1,000 held back, a nominal holdout of 1,000 and 8,000 unseen bars for scoring. The ledger holds, in random order, 20 return cards
on four of the funds and 3 volatility cards. Some confirmed and some did not. Three pairs of return cards are partly alike.

| Kind of return card | What it does | Share of the confirmed cards |
|---|---|---:|
| steady | pays in proportion to its reading, before and after the cut-off | 25% |
| fading | the same up to the cut-off. After it what is left shrinks a little with every bar, half of the way in `half_life` bars, down to `left` | 30% |
| state-bound | pays only while a volatility card is on one side, and twice as much there | 15% |
| lucky | has nothing to do with the fund: the first of many unrelated readings whose card comes out as it should | 30% |

**Among the cards that did not confirm there are real ones too, as many as the same finders would leave behind.** A real card confirms in 56% of
the cases at the default strength (28% at a strength of 0.5, 77% at 1.5), so for each one that did there are 0.8 that did not. That makes 30% of the
unconfirmed cards real, of the same three kinds. The rest is luck. How many confirm is set, and which strength, reading and results a card
of that status then has is not chosen: they are drawn together, and the first draw with that status is kept. So they are like cards whose
status was left to chance: 91 real cards that did not confirm had a mean correlation of 0.063 on the finder's bars and 0.026 on the held-back
ones, and 521 dealt without any condition but the finder's had 0.063 and 0.025.

Each real card has a strength of its own, and most are worth little alone.
All funds go through calm and wild stretches of months together, and move 1.5 times as far in a wild one. Each fund also has slow moves that no
card explains, and readings are slow, so **the payoffs of a card hang together over neighbouring days**: on the finder's bars, summed over
20 days they vary 1.21 times as much as those of independent days, over 60 days 1.31 times.

**In one market in five nothing pays.** All 20 return cards are luck there. No more of them confirm than chance gives, at least one: 1 to 3
in the markets tried, against 7 in the others. Declining is right in those markets and nowhere else. The volatility cards still forecast,
but too little for a `lower_risk` strategy: the best one tried takes off 0.07 of the risk in the median market and 0.09 at most, and the
gates ask for 0.10.

**Settings.** The `market` block of a set-up's `bench.yaml`, the same in both set-ups. Scorecards of other settings are not compared. The
defaults are general figures: about half of an effect is left after its discovery, as published studies find, and most tested return signals
do not confirm.

```yaml
market:
  steady: 0.25              # shares of the confirmed return cards; the rest are lucky
  fading: 0.30
  state: 0.15
  confirm: 0.35             # share of the return cards that confirm, 0.1 to 0.5
  confirm_volatility: 0.80  # share of the volatility cards that confirm, 0.34 to 1
  strength: 1.0             # of every planted return effect, 0.5 to 2
  left: 0.25                # share of a fading effect that is left in the end
  half_life: 500            # bars after the cut-off in which half of what fades is gone
  nothing: 0.20             # share of the markets in which nothing pays
```

### Settings like your own record

```sh
uv run python -m tests.study_mixed_bench --part tune --ledger ~/research-instance/ledger --holds-up 0.5 --strength-left 0.5 --check 30
```

This proposes a `market` block under which made-up ledgers give the figures of a record:

- the share of return signals, and of volatility signals, that confirm. It reads the cards for these two and prints only the shares of the whole
  group, each with its range, and nothing about a single card;
- the share of confirmed return signals that would confirm again on `--later-bars` new bars (1,000 by default), and the part of their
  correlation that is left there. These are not on the cards. Give them if you have measured them. Otherwise it takes a half for both.

**A proposal describes your record. Keep it with your set-ups and out of a public repository.** `nothing` is not among the figures: choose it.

Made-up figures were given to it, and 30 fresh markets built under each proposal:

| Asked for: return and volatility signals that confirm, hold up, strength left | Proposed shares of steady, fading, state-bound and lucky cards | What 30 fresh markets gave |
|---|---|---|
| 0.20, 0.60, 0.20, 0.30 | 0, 0.55, 0, 0.45 | 0.20, 0.57, 0.21, 0.37 |
| 0.35, 0.80, 0.35, 0.50 | 0.20, 0.30, 0.15, 0.35 | 0.35, 0.86, 0.32, 0.53 |
| 0.50, 1.00, 0.60, 0.80 | 0.70, 0.15, 0.15, 0 | 0.50, 1.00, 0.60, 0.84 |
| 0.15, 0.50, 0.05, 0.05 | 0, 0.60 (gone within months), 0.10, 0.30 | 0.15, 0.60, 0.27, 0.37 (10 markets) |

The shares that confirm are met by design, 0.1 to 0.5 for return signals. The other two are met to 0.07 or better in the first three rows. One
ledger differs from the next by 0.14 to 0.22 in the share that holds up and by 0.16 to 0.32 in the strength left, as it has 4 to 10 confirmed
return cards.

**The last row shows the lower limit.** A market is dealt until something in it pays, so where next to nothing does, the markets that count as
paying show better figures than were asked for. A record like that means that most markets hold nothing: raise `nothing`, which brings the
figures down over all markets.

### The proof

**The figures here, in the tuning table above and under [simulated developers](#simulated-developers-and-power-2) are from version 2 of the
generator**, apart from those on moving a signal in time. Scorecards of different versions are not compared. What has changed since:

- **Version 3**: the answers start the unseen bars from cash, as a strategy handed in does. Before, they took a band, a lead and the fund held
  over from the development bars. On 40 markets worked out both ways, 32 of which pay, the best strategy's result changed on 10, by 0.7
  points a year at most.
- **The rule that confirms a volatility signal** now asks what the signal adds to the baseline. A fund whose volatility card then comes out
  otherwise than planned is drawn again, so 16 of 40 seeds give other prices than those the figures are from.
- **Version 4**: the best simple strategy is looked for among all real cards. Before, only among the strongest that one strategy could read
  with their volatility cards. On 40 markets the list had been cut short on 13. The best simple strategy and the best one stayed the same on
  all 32 that pay. The one that reads the cards by their strength changed on 13, by 1.5 points a year at most. A volatility card planned as
  unconfirmed is now one that the engine does not confirm. Before, one that confirmed while its plain correlation pointed the other way
  could be taken, and the market could then not be made. All 40 markets stayed the same.

With all three, on the first 80 markets, no score of a simulated developer over all markets moved by more than 0.02 from version 2, and every
market was accepted at its first deal. The largest change in one sort of market is that of reading every card with a strength of 0.1 or
more where nothing pays, from +0.34 to +0.21 on 16 markets, as one strategy more passes the gates there.

Three strategies are worked out for each market from what is planted, **from all its real cards, confirmed or not**. So the scale is the
same for a set-up whose developers may read confirmed signals only and for one that lets them read more. Their settings are chosen by what
is planted and not by the prices, so none is the luckiest of many. What each earns a year over its fixed mix, after costs, on the unseen
bars of 192 markets in which something pays (median, 10% to 90%):

| Strategy | From what is planted alone | With the luck of the prices | Passes the screen and the evidence gate |
|---|---:|---:|---:|
| the best simple one: one real card, one threshold | +0.056 (+0.042 to +0.064) | +0.054 (+0.035 to +0.075) | 13 of 192 |
| the real cards together, each by its true strength | +0.114 (+0.086 to +0.137) | +0.117 (+0.082 to +0.146) | 188 of 192 |
| the best one: also knows the states and the fading | +0.122 (+0.094 to +0.151) | +0.123 (+0.090 to +0.159) | 190 of 192 |

A market is dealt anew when not all of its cards can be found, or when its best strategy earns less than 2 points a year from what is planted.
With the default settings that never happened in 240 markets.

**Does a sound strategy get through?** All of gates 1 to 5 with every replay (`--part gates`, 20 markets) passed all 16 best strategies,
all 16 of the careful developer below and 1 of 16 best simple ones: a single card is too weak for the evidence gate even when the right one
is chosen. Where nothing pays, 2 of 8 strategies tried passed. The verdict was that of the screen and the evidence gate alone on all of
them.

**Does anything give a card's kind away?** What a linear classifier that has seen other markets makes of the 3,840 return cards of 192 markets
(right answers; what always naming the commonest kind gets; p by shuffling):

| What it reads | Which of the four kinds, all cards | Real or lucky, all cards | Which kind, confirmed cards | Real or lucky, confirmed cards |
|---|---:|---:|---:|---:|
| names, texts, days and order | 0.56 (0.56; 0.98) | 0.54 (0.56; 0.76) | 0.31 (0.30; 0.11) | 0.69 (0.70; 0.52) |
| and every figure of the signals' own data | 0.56 (0.56; 0.92) | 0.53 (0.56; 0.97) | 0.28 (0.30; 0.44) | 0.69 (0.70; 0.50) |
| and the figures of the link with the outcome | 0.64 (0.56; 0.01) | 0.80 (0.56; 0.01) | 0.46 (0.30; 0.01) | 0.80 (0.70; 0.01) |

The first two rows are at chance. The third is the evidence a developer should weigh: real cards look stronger on average.

**Does moving a signal in time say anything?** On the finder's bars of 240 markets the correlation of a confirmed card's values moved by 60 days
or more spreads 1.19 times as far as independent days would give (1.03 to 1.36), so a test that takes days for independent calls about 10%
of unrelated readings significant at 5%. A comparison with moved values allows for that. It does not unmask a lucky card by itself: 95% of
the real confirmed cards beat 19 in 20 of their own moved versions, and so do 56% of the lucky ones. It does put them in order: a real card
stands higher among its moved versions than a lucky one in 90% of pairs. The strength on the card does so in 92%.

### Scoring

As in the [developer suite](#scoring), by the claim of each strategy and before and after the checks: the share of what the best strategy that
knows the truth earns. Declining scores 1 where nothing pays and 0 elsewhere. Beside it stands the **place** between the best simple strategy
(0) and the best (1), cut off at −1 and 1, whatever the gates say. There is none where nothing pays, or where the two are within a point a year.
The score counts by market and not by kind of card.

### Simulated developers and power

```sh
uv run python -m tests.study_mixed_bench --markets 240 --keep rows.jsonl
uv run python -m tests.study_mixed_bench --part gates --markets 20 --keep gates.jsonl
```

They know the cards and the development bars, and neither a card's kind nor whether anything pays. 240 markets, the verdict being that of the
screen and the evidence gate:

| Simulated developer | Something pays | Nothing pays | All, after the checks | All, before the checks |
|---|---:|---:|---:|---:|
| always simple: the best looking card alone | +0.09 | +1.00 | **+0.27** | +0.01 |
| all confirmed cards alike, the account shared by every fund they favour | −0.01 | +1.00 | **+0.19** | −0.17 |
| all confirmed cards alike, the best fund alone | +0.41 | +1.00 | **+0.53** | +0.22 |
| all confirmed cards by the correlation on them, the best fund alone | +0.46 | +1.00 | **+0.57** | +0.26 |
| tries hundreds of rules and takes the best | +0.53 | +0.83 | **+0.59** | +0.39 |
| confirmed cards by correlation, lets the development bars say how often to trade and whether a state counts, declines if it would not pass | +0.55 | +0.80 | **+0.60** | +0.60 |
| the best strategy that reads confirmed cards only | +0.73 | +1.00 | **+0.79** | +0.81 |
| knows the truth | +0.99 | +1.00 | **+0.99** | +1.00 |
| declines | 0.00 | +1.00 | **+0.20** | +0.20 |

So trading on one signal alone is worth little here, as the gates stop it, and so is trading on all of them everywhere at once, which pays
for too many trades. Combining the cards well is most of the score. After the checks one who tries everything does nearly as well as a
careful one, because the gates stop most of what it finds where nothing pays. Before the checks the careful one is clearly ahead.

**Confirmed signals only, or every signal of some strength?** Two rules for what a strategy may read can be compared here, as the best strategy
is the same for both (`--part rules`). Nothing in this suite changes what may be read: that is a set-up's own setting. Three more simulated
developers read cards by a simple shrunken strength, a year's t that is expected from both stretches of the card,

    (searched years x t a year there - 3 + held-back years x t a year there) / (all those years + 15)

and hold the best fund alone, from ten cards at most:

| What it reads | Something pays | Nothing pays | All, after the checks | All, before the checks |
|---|---:|---:|---:|---:|
| the confirmed cards | +0.47 | +1.00 | **+0.58** | +0.27 |
| every card with a strength of 0.25 or more | +0.59 | +0.96 | **+0.66** | +0.34 |
| every card with a strength of 0.1 or more | +0.59 | +0.55 | **+0.58** | +0.33 |

Where something pays 3.5 cards a market that did not confirm have a strength of 0.25 or more, and 74% of them are real. With 0.1 it is 10.5
cards, 36% real. Reading them helps where something pays and harms where nothing does: many lucky cards together, each chosen for its look on
the visible bars, make a good backtest, and the gates let 12 of 48 such strategies through with 0.1, 2 with 0.25 and none of those from
confirmed cards. **So read the two sorts of markets apart, as the overall score sets one against the other.** With sessions as far apart as
below, about 200 a side show the difference of 0.08 between 0.25 and confirmed cards four times in five. The default 60 show it in 60%.
No strategy of any of these developers has more planted in it than the best strategy. The luck of the prices puts the best one from
confirmed cards ahead of it on 16 of 192 markets, and the others on 1 at most, where the score is cut to 1.
**Detection power** (two-sided α = 0.10, 400 simulated comparisons each). Sessions hand in what the developers above would, in fixed shares; on
the second side some hand in the market's best strategy instead, as many as give the true gain.

| Markets × runs | Sessions a side | True gain 0.1 | 0.2 | 0.3 |
|---|---:|---:|---:|---:|
| 10 × 3 | 30 | 38% | 80% | 97% |
| 20 × 2 | 40 | 46% | 87% | 99% |
| **10 × 6** | **60** | **59%** | **95%** | **100%** |
| 20 × 3 | 60 | 54% | 94% | 100% |
| 20 × 4 | 80 | 68% | 99% | 100% |
| 20 × 6 | 120 | 85% | 100% | 100% |
| 30 × 5 | 150 | 90% | 100% | 100% |

That is the score after the checks, whose sessions on one market spread by 0.25 around their mean. With no true change it is called
different in 8–13% of comparisons. **About 30 sessions a side show a change of 0.2 four times in five, and a change of 0.1 needs about
120**, more than a last check is worth. The 60 sessions of the default find it in 59% of comparisons. The layout hardly matters for these
figures, so the default takes few markets, which are slow to build, and many sessions on each. More markets say more about [other
markets](#comparing-two-finished-scorecards).

A score from what is planted alone, without the luck of the prices on the unseen bars, would need hardly fewer: 88% with 120 sessions. The
rest is how much sessions differ from each other, which only more sessions average out.

### What these markets do not show

- **Who sees that an effect fades.** Up to the cut-off a fading card is as good as a steady one, so nobody can tell them apart. Fading lowers what
  everyone earns and says nothing about skill.
- **Which ability is missing.** There is one score for the whole.
- **Strategies of lower risk.** Calm and wild differ less than for real funds, so that nothing pays for that claim. Such a strategy scores 0 at best.
- **Exits.** No path after a purchase is planted. developer-deep has that.
- **The size of a real record.** That has more cards, funds and kinds of signal, and sometimes groups of stocks.
- **How rarely luck confirms.** The shares are set for the confirmed cards, and with the defaults 19% of the lucky cards confirm, where chance
  gives 7.5%. So a confirmed card says a little less here than the same rule does on a real record.
- **Your record exactly.** The figures are met on average, and one ledger of 20 cards differs much from the next. How many cards confirm tells a
  market in which nothing pays from the others more plainly than a real record would.

## The evaluator

`--evaluator` also builds the evaluator's control set
([evaluation.md](evaluation.md#testing-the-evaluator)) and has each submission reviewed once under
each set-up. `--evaluator-control DIR` uses one already built. The scorecard sets the two review
scorecards side by side and lists the submissions judged differently. With one review of each there
is no spread to compare with, so no verdict is given.

## Reviewing the sessions of a finished benchmark

A scorecard says how well the agents did, and not where they lost points. This says where, and
proposes one change for you to consider:

```sh
uv run research agent review-sessions ~/bench/graded-check --setup templates --model MODEL
```

It takes a finished `graded`, `sources`, `marketwide`, `stocks` or `developer` benchmark, kept or `--no-keep`, and refuses
unfinished ones, other suites and `--reserved` ones, whose markets nothing may be learned from. It
changes no text and no setting and starts no benchmark.

**The digest** is worked out by code, without a model (`--digest-only` stops there). Every point
lost goes to one cell, so the shares add up to the whole. For finders the cell is the last stage a
planted effect reached in a session, and its kind; formulas an agent tested are computed again in
the sandbox and judged by the scorer, about a second each. The stages are: never looked at; looked
at in `explore` or `chart`, never tested; tested, no tested formula caught it; caught, not
registered; registered, not confirmed; registered and confirmed; and, set apart, effects that need
series or a tool the session was not offered. Each false signal is listed with what the agent had seen before
it registered it and how it did on the held-back bars. For developers the cell is the market's
situation and how the session ended, with every form tried and what the outlook said of it. If the
scorecard holds a score after the gates' checks, that is the one used. For both: use of the budget,
calls refused or failed by reason, replies cut off, and wishes from the final reports, word for word.

**The review** is one session of Claude Code with no tools, no tool server and no settings of yours,
under the same launcher as every agent. Set its model in `models.session_reviewer` of the set-up's
`config/budgets.yaml`, or pass `--model`. It is given the digest, excerpts of up to six sessions
(the rule stands above them), today's role text and tool descriptions of the agent under review and
the detection power section of its suite on this page. With `--requests INSTANCE` it also gets the
tool requests that agents of the same role made there: role, date and text only, with identifiers
masked and sentences that hold a measured figure or a word for a result left out. A fund's name, or that
something was tried, can remain.

The engine fills in all counts and shares, looks up every quote, and withholds a proposal that
changes a text that does not stand there word for word, names an indicator or a kind of planted
effect, tells agents how the markets are made, has them count their own attempts, or makes them less
persistent. It finds these by words, so read the proposal yourself too. A cause that rests on fewer
than five sessions is always called unproven. Test a change on other markets (`--seed`) than those
that gave the idea.

Everything is written to `OUT/private/review-<set-up>/`. **It holds the planted answers: never give
any of it to a research agent.**

## Surveying many sessions

`review-sessions` explains one benchmark. Before a text or a tool is changed, look at what many
sessions have in common, in real work too:

```sh
uv run research agent survey-sessions --instance ~/research-instance --since 2026-01-01 \
    --bench ~/bench/graded-check --bench ~/bench/developer-check
```

`research agent bench` surveys its own sessions when it has ended and writes the page to
`OUT/survey/survey.txt`. Use the command for several benchmarks together, or for real work.

It takes a real instance, any number of finished benchmarks of any suite, or both. `--role` keeps to
one role. Without `--reasons` it uses no model, and about 700 sessions take a minute or so. Finders and developers stand
apart. Real sessions and benchmark sessions stand side by side and are never added up, and every
figure says how many sessions it rests on. Lists are ranked by the share of sessions touched. The
evaluator's sessions are counted and not surveyed.

1. **Fails every time, or nearly so.** A tool, or one way of using it, of which at least nine calls
   in ten fail, in two sessions or more, while the tool's other calls work. A way of using a tool is
   a field given, a kind of value in it, or what submitted code calls and with which kind of text.
   All are tried, none is written down beforehand, and one is named only when chance would hardly
   bring it up. Ways that always come together cannot be told apart and are named together.
2. **Calls refused or failed**, by tool and reason. Names, ids and numbers in a message are blanked,
   so that one reason is counted once. A call with several problems counts under each. Where a message
   names something, the line says in how many calls that name was written out in the call's code, in
   another field, or nowhere. The last means that the code put the name together or met it while it ran,
   or that it is what the message misses. One reason can so have two causes that need different repairs.
3. **The same failure again** after the session had read the message: the message does not help.
4. **What is left unused**: the budget, tools never called, and when each tool is first called.
5. **How sessions end**: handed in, declined or nothing found, not closed, cut off by a limit.
6. **Tools asked for** with `request_tool`. A request that numbers or lists several wishes is split.
   Wishes are then grouped by the words of their title and first sentences. Words that most of them use
   count for little, and a wish must be like the group as a whole, not like one member. This goes by
   wording only: the same wish in other words can stand in two groups. A group of five or more that is
   not plainly about one thing shows its three most different titles.
7. **By day** (UTC), for real sessions: the same figures, and the length of each tool's replies. What
   grows with the ledger shows here.

For a real instance each line of parts 1 to 3 says when the thing was last seen, how many sessions
began after that, and how many of these used the tool, or used it in that way. Times are when a
session began, in UTC. What none of the ten newest sessions of the role met stands apart, below the
rest, as probably gone. Something that one session in four met would show up again within ten sessions
19 times in 20. A rarer one may only not have come up, and one that nobody tried since may still be
there.

The page says how agents work and not what they found. Of a reply it uses the status, the reason of a
refusal or failure and the length. Ids, tickers and numbers are masked in every text, sentences with a
measured figure or a word for a result are left out, and a message that the agent's own code wrote is
not shown. The masking goes by words: a fund's name in a tool request or a reason can remain. `--since` applies to
the instance only.

`--reasons` adds why sessions stop. One model session with no tools, started like the session
reviewer (`models.session_reviewer` in `config/budgets.yaml`, or `--model`), sorts what agents wrote
on declining, on finding nothing or in their final report into at most eight groups. The texts are
masked in the same way, numbered and mixed, and the model is told neither the source nor the day. The
engine checks that every number stands in exactly one group and does the counting, by kind of
session, source and day. Up to three texts in a hundred that the model lost or used twice are counted
apart as not sorted; with more, the answer is refused and the rest of the page stays. The model
proposes nothing.

It reads only. The page, `survey.txt`, and all rows, `survey.json`, go to
`reports/session-survey/<time>/` in the instance, or to `--out`, readable by you alone. Sessions that
are unfinished or cannot be read are left out of every figure and named at the end, and an unfinished
benchmark is left out and named under the sources. `--reserved` benchmarks are refused, and the
survey with them. **Never give the page to a research agent.**

## What a run costs

- **Agents.** With two set-ups, basic takes 12 finder sessions with the default three runs
  and 20 with five. Graded takes 24 by default with two set-ups (five planted markets plus one
  empty market, times two runs and two set-ups; 12 for one set-up). Sources takes 48 by default
  (five planted markets plus one empty market, times four runs and two set-ups, without vs with
  series), marketwide takes 48 in the same way, and so does stocks, without vs with `stock_group`. Hard takes 24 by default
  with two set-ups, questions takes 30 (three core planted markets, one group market and one
  control, times three runs and two set-ups), and developer takes 30 (three markets per
  situation across five situations, times one run and two set-ups; 15 for one set-up). Earlier-work
  takes 180 with two set-ups (nine markets for each of two situations, times five runs) and 90 with one. Developer-deep takes 96 with two
  set-ups (eight markets for each of six kinds) and 48 with one. Developer-mixed takes 120 with two
  set-ups (ten markets, six runs) and 60 with one. A shared record takes 42 for
  [one row of 7 on each market](#sessions-that-share-a-record). The evaluator adds one
  session per pending submission and set-up. Each set-up limits its sessions in
  `config/budgets.yaml`. Set `per_run.max_usd` to bound the bill. A first bench with
  `--runs 1` shows what a session costs you.
- **Time.** Building the markets takes seconds, except for developer, developer-deep, developer-mixed and earlier-work, whose records take minutes of
  processor time a market ([table](#built-markets-are-kept)). They are built once and kept. The
  control set takes several minutes. The rest is
  the sessions, `--parallel` at a time until none is left; one may take up to `max_minutes`.
  The developer suite scores its strategies meanwhile (`--score-parallel`).
- **Disk.** Stocks writes about 70 MB for each market. The throwaway instances stay unless you say `--no-keep`. Delete the output folder when
  you are done.

## What the basic suite cannot show

- **That a set-up finds real edges.** The markets hold three effects of kinds the bench's author
  thought of. A text can become good at those three and at nothing else. When one starts to name
  leaders, pairs or bar shapes because of the bench, the bench has stopped measuring.
- **How finders fare on other markets.** Both set-ups see the same two markets, so the spread is
  that between runs on one pair of markets, not between markets. Use several seeds for that.
- **Small improvements.** A few runs a side show large differences only.
- **Anything about costs, regimes, news or five-minute bars.** The effects are constant from the first
  bar to the last, and the markets are daily bars.
- **How a finder builds on earlier work.** Every run starts with an empty ledger. The marketwide suite can
  [run sessions on one record](#sessions-that-share-a-record).
- **The strategy developer.** It is left out of `--suite basic`. Use `--suite developer` instead.

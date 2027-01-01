# Assignments and rounds

An assignment decides where an agent looks. Given one open text, agents crowd together: finders go to the same easy forecasts, developers to the same signal. So a round of sessions is put together from building blocks, and drawn so that the sessions spread out.

- **The frame** is one fixed text for each kind of session.
- **The factors** are the points an assignment can fix, such as which funds, how long to hold, or where to begin. Each has its **blocks**: a few choices, in words.
- **An assignment fixes only a few of the factors**, and they take turns. It says nothing of the others, so the agent keeps room of its own.

The draw uses the sets, the number of sessions and a seed. It reads no ledger: no signal, strategy or result shapes a round.

## Making a round

1. **Look at a round** without writing anything:
   ```sh
   uv run research draw-assignments --role developer --sessions 24 --dry-run
   ```
   This prints the list of the round and the first text and, for each [set](#the-sets-that-come-with-the-engine) in it, how often each block comes up, how many pairs of blocks never meet and how many sessions would be enough for all of them (a few seconds of work).
2. **Write it**: the same command with the seed that was shown and without `--dry-run`.
   ```sh
   uv run research draw-assignments --role developer --sessions 24 --seed 4711
   ```
   The texts go into the instance's `assignments/` as `round_developer_4711_01.md` and so on, beside [the list](#the-list) `round_developer_4711.csv`. No file is ever overwritten.
3. **Run it**, one session after the other:
   ```sh
   tail -n +2 "$RESEARCH_INSTANCE/assignments/round_developer_4711.csv" |
   while IFS=, read -r order file role store rest; do
     uv run research agent run --role "$role" --store "$store" --assignment "$file" </dev/null
   done
   ```
4. **Keep some sessions on the open texts**, such as `finder_open.md` and `developer_open.md`, in every round. The blocks lead only to what somebody thought of naming. An open session can go where no block points.

The same settings, data, number and seed always give the same round. Every factor is fixed about equally often, and every block of a factor comes up about equally often. Every pair of blocks of two factors meets at least once if the round is large enough. A smaller round is still spread widely, and the next one, with another seed, brings other pairs.

### Daily and five-minute bars

A round for a role draws by itself which sessions work on daily and which on five-minute bars. The shares are under `rounds` in `config/assignment_sets.yaml`, a quarter on five-minute bars unless you change them. They hold for the round to within one session, and both kinds are spread over the whole of it. Everything else about a session comes from its own set.

The shares of a role add up to 1, and a share of 0 leaves a set out. Without five-minute bars, or for a made-up market, the round is on daily bars only. In the same way a set is left out where every one of its assignments needs data that the instance lacks. The other sets then share the round, and the command says so. `--set developers_daily` in place of `--role developer` draws from that set alone, and its files begin with the name of the set.

### The list

One line for each session, in the order to run: `order`, `file`, `role`, `store`, `set`, `seed`, `sha256` (the checksum of the text), then a column for each factor with the block that was fixed, empty where the factor was not, and `n/a` where the session's set has no such factor. So the choices behind a text can be found again from its file name or its checksum. Keep the lists. (Where signals are chosen by strength, developer texts are reworded as a session starts, so the checksum in a run's summary is another one. Go by the file name there.)

### What is kept of each session

So that models, assignments and ways of searching can be compared once there are enough sessions, the run's record in the ledger (`runs/<run>.json`) says where every result comes from. Signals, strategies, declines and reports each name their run.

- `round`: for a drawn text, its `set`, `list` and `seed`, and under `factors` every factor of the set with the block that was fixed, or `null`. A factor that the store could not offer, such as the funds on a made-up market, is not in it. A text that was changed after the draw has none. A list of your own in the same form counts too.
- `model`, `effort`, `web`, `fresh_eyes`, `features` (what a developer session [drew](simulator.md#features-for-a-share-of-the-sessions)) and the `assignment` with its whole text.
- `measured_with`: the commit of the engine (`engine_commit`) and whether its files were changed (`engine_modified`). Both are `null` without git.
- `session`, written as the run closes: how it `ended` (`finished`, a limit, or `error`), whether it was lost to the provider (`null` where that is not known), its list price or plan credits, turns, minutes and the role text's checksum.
- `totals`: tool calls and tests. `assignment_closed`: a decline or a report that nothing was found.

No agent is shown `round` or `session`. Records from before 30 December 2026 lack them, and a run that was ended by hand has no `session`.

## The sets that come with the engine

| Set | For | Each assignment fixes | Sessions before every pair of blocks comes up |
|---|---|---|---|
| `developers_daily` | strategies on daily bars | the job, and 2 or 3 of: funds, holding time, where to begin, what the signals decide, how many funds | about 80 |
| `developers_five_minute` | strategies on five-minute bars | 3 of the same five; no job, because the checks of that track judge return only | about 65 |
| `finders_daily` | signals on daily bars | 3 of: what to predict, funds, kind of data, how far ahead, where to begin | about 125, or 80 without the data that not every instance has. With single stocks, which take a fifth, about 160 |
| `finders_five_minute` | signals on five-minute bars | 3 of the same five | about 110, or 80 without that data |

So do not expect every pair of a round of 24: it leaves out about half of them. They come together over several rounds.

Developers need confirmed signals to build on, so begin with finder rounds. The block `adds` of `begin`, in both finder sets, asks for something new about an outcome that already has signals. It needs a store with several registered ones, and nothing checks that: take it out for the first rounds on a store.

`finders_five_minute` offers what the tools of that track offer: up to a session's length of bars, the rest of the session or the night; and, of other data, series with one value a day. It has no ranking of a group and no groups of stocks.

## Your own words, and what a block needs

The sets and the shares are in `config/assignment_sets.yaml`, which explains each setting. An instance made before that file uses the template's. `research upgrade-instance --apply` copies it in, and leaves the sets of an instance that has the file alone. So a block that is new in the template, such as `published`, or a new set has to be copied in by hand. The shares are added where a file has none yet.

- **Funds by their kind.** The blocks of `funds` say "international shares" and never name a fund, so the same words fit another universe. If yours holds none of a kind, such as no bonds, take that block out.
- **Blocks that do not go together** are listed under `leave_out`, such as a ranking and a kind with few funds. These rules fit the template's funds. Look at them when your universe is another one.
- **What not every store has.** A block or a whole factor can say what it needs: `cboe`, `events`, `orats`, `treasury`, `prices`, `auctions`, `foreign_holidays`, `stress` ([series](series.md)), `stock_groups` ([stock groups](series.md#stock-groups)), `stock_ranking` ([single stocks](stock-ranking.md), only for a block called `single_stocks`) or `real_market`. Where sessions would not be offered that, the draw leaves the block out and says so. A source under [`more_series`](series.md#more-series-for-a-share-of-the-sessions) counts only if every session of the set's role has that setting: a share of 1, or no share and the line in `research.yaml`.
- **How far ahead.** `finders_daily` asks for up to 60 trading days, so `max_horizon` in `config/research.yaml` has to be 60 or more, as in the template. Otherwise `test_signal` refuses the longer ones.
- **A share for one block.** The blocks of a factor take turns. `share` in a block gives it a share of its set's sessions of its own, rounded up or down so that many small rounds keep it too, and the other blocks of the factor share the rest evenly. It must stay below the share of the sessions that fix the factor at all (0.6 in `finders_daily`). `single_stocks` in `funds` has `share: 0.2`. Where the instance [turns it on](stock-ranking.md#turning-it-on), a fifth of the set's sessions are on single stocks, and each of the six kinds of funds comes up in 1 session in 15 instead of 1 in 10. Elsewhere the block and its share do not count. Nothing changes for the other factors, whose blocks still take turns over the whole round.
- **Other words beside one block.** `rewords` in a block says what blocks of other factors say in an assignment that holds it. Beside `single_stocks`, "the return of one fund" becomes "the returns of the stocks at the top of your order". Two blocks then ask for something else than their name says: `falls` for how far prices swing, and `ranking` for how much is traded.
- **Web access and the record.** A block's words may hold the marks `{needs_web}` and `{needs_record}`, as a whole assignment may. They stay in the drawn file and are taken out before the agent reads the text. The session then always has [web access](web-access.md), or always sees [earlier work](fresh-eyes.md). The block `published` of `begin`, in all four sets, has the first: a developer looks up how others trade effects of the kind that its signals show, and a finder rebuilds what others have published. The block `adds` of the finder sets has the second. `published` needs `real_market`, since no other market ever has web access. Such a session is refused before it starts where web access is not possible, such as with Codex and `web_tools: claude`.
- **Good blocks** say where to look and never what will be found there. Name no signal, no strategy and no result.

**For a made-up market**, add `--store disguised`. Its funds have invented names and no kinds, and its days are numbered and not dated. So the round comes from the same set without the factor `funds` and without the blocks on the calendar and on published work (`real_market`).

## General finder assignments

Five texts in `assignments/` have a wider subject than a few fixed points. Run them by name, like the open texts.

| Text | Subject | What it needs |
|---|---|---|
| `finder_returns.md` | anything that predicts a return | nothing more |
| `finder_adds.md` | something that adds to the signals already registered for one outcome | several registered signals |
| `finder_rates.md` | what interest rates say | `treasury` series |
| `finder_implied_volatility.md` | what option prices say about returns | `orats` series |
| `finder_events.md` | dates that are known in advance | `events` series |

**Nothing checks the last column.** The last three texts tell the agent that `list_universe` offers this data. Without it the session has nothing to work on, so run them only once the data is there: listed under `series` in `config/universe.yaml`, downloaded and built ([series](series.md#turning-series-on)).

`finder_returns.md` and `finder_adds.md` hold the line `{needs_record}`, which is taken out before the agent reads the text. Their sessions always see what earlier ones registered, also where a share of the sessions works [without it](fresh-eyes.md).

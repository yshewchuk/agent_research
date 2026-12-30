# Assignments and rounds

An assignment decides where an agent looks. Given one open text, agents crowd together: finders go to the same easy forecasts, developers to the same signal. So a round of sessions is put together from building blocks, and drawn so that the sessions spread out.

- **The frame** is one fixed text for each kind of session.
- **The factors** are the points an assignment can fix, such as which funds, how long to hold, or where to begin. Each has its **blocks**: a few choices, in words.
- **An assignment fixes only a few of the factors**, and they take turns. It says nothing of the others, so the agent keeps room of its own.

The draw uses the set, the number of sessions and a seed. It reads no ledger: no signal, strategy or result shapes a round.

## Making a round

1. **Look at a round** without writing anything:
   ```sh
   uv run research draw-assignments --set developers_daily --sessions 24 --dry-run
   ```
   This prints the list of the round, how often each block comes up, how many pairs of blocks never meet and how many sessions would be enough for all of them (a few seconds of work), and the first text.
2. **Write it**: the same command with the seed that was shown and without `--dry-run`.
   ```sh
   uv run research draw-assignments --set developers_daily --sessions 24 --seed 4711
   ```
   The texts go into the instance's `assignments/` as `developers_daily_4711_01.md` and so on, beside [the list](#the-list) `developers_daily_4711.csv`. No file is ever overwritten.
3. **Run it**, one session after the other:
   ```sh
   tail -n +2 "$RESEARCH_INSTANCE/assignments/developers_daily_4711.csv" |
   while IFS=, read -r order file role store rest; do
     uv run research agent run --role "$role" --store "$store" --assignment "$file" </dev/null
   done
   ```
4. **Keep some sessions on the open texts**, such as `finder_open.md` and `developer_open.md`, in every round. The blocks lead only to what somebody thought of naming. An open session can go where no block points.

The same settings, data, number and seed always give the same round. Every factor is fixed about equally often, and every block of a factor comes up about equally often. Every pair of blocks of two factors meets at least once if the round is large enough. A smaller round is still spread widely, and the next one, with another seed, brings other pairs.

### The list

One line for each session, in the order to run: `order`, `file`, `role`, `store`, `set`, `sha256` (the checksum of the text), then a column for each factor of the set with the block that was fixed, empty where the factor was not. So the choices behind a text can be found again from its file name or its checksum. Keep the lists. (With `strategy_signals: strength`, developer texts are reworded as a session starts, so the checksum in a run's summary is another one. Go by the file name there.)

## The sets that come with the engine

| Set | For | Each assignment fixes | Sessions before every pair of blocks comes up |
|---|---|---|---|
| `developers_daily` | strategies on daily bars | the job, and 2 or 3 of: funds, holding time, where to begin, what the signals decide, how many funds | about 70 |
| `developers_five_minute` | strategies on five-minute bars | 3 of the same five; no job, because the checks of that track judge return only | about 50 |
| `finders_daily` | signals on daily bars | 3 of: what to predict, funds, kind of data, how far ahead | about 110, or 55 without the data that not every instance has |

So do not expect every pair of a round of 24: it leaves out between a third and two thirds of them. They come together over several rounds.

Developers need confirmed signals to build on, so begin with finder rounds.

## Your own funds and words

The sets are in `config/assignment_sets.yaml`, which explains each setting. An instance made before that file uses the template's. `research upgrade-instance --apply` copies it in, and leaves sets that you have changed alone.

- **Other funds.** Change the blocks of `funds` to the funds in your `config/universe.yaml`. A set that names a fund you do not have is refused. Every word of two or more capitals counts as a fund; list those that are none, such as `US`, under `not_funds`. A fund you add to the universe is in no assignment until a block names it.
- **Blocks that do not go together** are listed under `leave_out`, such as a ranking and a group of two funds. Look at these when you change a group.
- **Data that not every instance has.** A block can say what it needs: `cboe`, `events`, `orats`, `treasury` ([series](series.md)) or `stock_groups` ([stock groups](series.md#stock-groups)). Where sessions of your instance would not be offered that data, the draw leaves the block out and says so.
- **Good blocks** say where to look and never what will be found there. Name no signal, no strategy and no result.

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

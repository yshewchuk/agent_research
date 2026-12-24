# Paper trading

A strategy that passes the evaluator goes on paper automatically. The engine records what it would have held and traded, one session at a time. The owner can also follow an untested strategy in a separate section of the page. Neither account places orders.

```sh
uv run research paper update    # record the sessions that are missing
uv run research paper show      # holdings, the trades for the next open and the result, on one page
```

The page goes to `reports/paper/latest.md` in the instance, and to the screen.

## Which strategies, and from when

- **Only strategies whose latest evaluation passed** appear in the approved accounts and next-open trade lists.
- **Nothing is refitted.** The frozen code, parameters and signals run as they are, after the evaluator's own check of their checksums. A strategy that fails the check is reported and not run.
- **The usual approved start** is the first session after both the day the specification was fixed (New York time) and the last day of the evaluation's holdout. The account starts in cash. Earlier bars serve as history only.
- **The settings** (starting cash, costs, account rules, funds) are the instance's on the day the account opens, and it keeps them. The page says so if the instance's have changed since.
- **Daily bars only.** A five-minute strategy is refused with a message.

The account is the evaluator's: the same loading, signals, sandbox and simulator. Started on the holdout's first day, it gives the evaluator's holdout result to the cent (`tests/test_paper_sandboxed.py`).

## Following a strategy without approving it

Only the owner can start and stop following a strategy. Give a reason each time.

```sh
uv run research paper follow str-0001 --reason "Check how often the signal changes in practice"
uv run research paper unfollow str-0001 --reason "Finished observing this rule"
```

Use `paper update` and `paper show` as usual. The **Forward tracking** section has no trades to place. It shows separate results, how many sessions were recorded in time and how long it might take to distinguish a return edge from zero. That estimate uses the development run, even before the first observation. For a lower-risk claim the page instead gives the share of resampled development histories that met the rules over the planned number of sessions. A good record cannot approve a strategy, change a verdict, release a holdout or give a family another test.

The latest evaluation must have passed all five gates through evidence, with the holdout still unused. This covers `holdout_not_released` and a family with `no_tests_left`. Falling short at the evidence gate does not qualify. A release recorded for the same checksum counts even if the evaluation never finished.

The first decision is on the first exchange session **after both** the day following began in New York and the evaluation's last holdout day. It starts in cash. Earlier prices are available as history. The engine makes no earlier decisions, computes no earlier account results and takes the comparison weights from the development audit. Forward failures omit raw strategy and signal messages because those can echo earlier data.

Stopping leaves the record as it stands. Starting again opens a fresh account and never fills the gap. A new evaluation or a recorded holdout release also ends an observation. If a later holdout overlaps the period, the page withholds that history. A new period can still start after the latest end date reserved by any evaluation. If the strategy passes, its approved account starts in cash after approval and after its last followed day, subject to the usual start rule. The earlier observations stay separate.

## Each day

Run this after 20:00 New York time, or the next morning before the open:

```sh
uv run research ingest funds --refresh-reference
uv run research ingest cboe          # and `ingest orats`, if a strategy reads those series
uv run research ingest treasury      # if a strategy reads the Treasury's rates
uv run research build-curated
uv run research paper update
uv run research paper show
```

- `paper update` downloads nothing. It prints the day the data ends on, and these steps when a session is missing.
- `ingest` asks for bars up to yesterday in UTC, which is the last session from 20:00 New York on. Do not ask for a day before the vendor has it: Massive's downloads go on from the last day asked for, so a day that came back empty is not asked for again.
- On the session after a day only the bond market was closed (Columbus Day, Veterans Day), the Treasury's rates have no new value. For a strategy that reads them, that session is recorded one session later.
- `--refresh-reference` matters with Massive: without it, splits and dividends are fetched only once. Yahoo sends them with the bars.
- `paper update` ends with exit code 1 when a strategy failed or was reported, and 0 otherwise.
- Nothing is scheduled. If you miss some days, the next update records them, marked as written late.

When the data does not include the last completed session, or the next open has passed, the page lists no trades and says why.

## What is recorded

The instance's ledger is its own private git repository. Approved accounts use `paper/<strategy id>/`. Each forward period uses `paper/forward/<strategy id>/<n>/`, with a `follow.json` and, on an owner stop, an `unfollow.json`. Each decision records the time, reason, strategy id, checksum and evaluation id. Both kinds of account keep the following records.

| File | What it holds |
| --- | --- |
| `account.json` | The start, the funds and the settings the account opened with. |
| `days/<day>.json` | One session: fills with prices and costs, holdings, cash and equity at the close, the decision and the share orders for the next open, the same account with every fill one session late, the equity of the evaluator's benchmarks, the prices and signal values of the day, the strategy's checksum, a fingerprint of all bars and signal values up to that day, when it was written, and whether that was before the next open (`in_time`). |
| `notes/<n>.json` | Data revised under recorded sessions, and what kept a session from being recorded. |

A file is created whole, once, and never written again. A second update at the same time waits for the first, and then finds nothing to add. A killed update leaves whole records or none. If a file is changed afterwards, the ledger's history shows it: the strategy is reported, and nothing more is added to it. That protects against accidents and quiet edits, not against someone who rewrites the git history; push the ledger to a private remote if that matters to you.

A session is recorded only when its data looks complete:

- a session missing for every fund stops the record before it;
- when a fund of the universe that traded the day before has no bar on the newest day, or a daily series the strategy's signals read has no value yet, that day waits until it arrives or the next session's data does. Then it is recorded without it, as the simulator handles it. A day that waited past the next open is not recorded in time, so download everything before you update.

A strategy that fails keeps the days before the failure. The failure is noted and shown, the other strategies go on, and the next update tries again.

No agent tool reads any of this. Paper results lie after every agent's data cap, so keep them out of assignments too.

## When the data is revised

Vendors correct prices, and a split or dividend can arrive late. Each update compares the prices, events, signal values and decisions of every recorded session with what today's data gives. A difference above one part in a million is noted: the session, what changed, and the equity as recorded, as corrected, and as it would be had the strategy decided every day afresh. The records stay as written.

**The account then goes on with the trades it recorded, at the corrected prices.** The first new session starts from the corrected equity, and its record states the step (`adjustment`). This is what would happen to a real account: the orders were placed and cannot be taken back, while a wrong price in a file never was the price paid. Keeping the wrong prices would leave a late split in the account as a loss for good. Deciding again with the corrected data would swap the trades made for better-informed ones.

Splits and dividends that arrive on time change no recorded value, because the engine's adjusted prices are anchored at each fund's first bar.

The page's returns include the corrections, and it states their size. The largest fall is measured on the equity as recorded, so after a late split it can show a fall that never happened; the page says when that is possible.

## What counts as evidence

Every total is given twice: for all sessions, and for those **recorded in time**. A session counts as recorded in time when the trades it rests on were written down before they could be filled, that is, when the record of the session before it was written before its open. Sessions filled in later come out the same, but nobody can show that they were not looked at first. Only the second column is evidence.

Even that column says little for a long time. These figures are for made-up strategies (`tests/study_paper.py`). The ratio is a strategy's yearly lead over the fair benchmark divided by the yearly spread of that lead; 1 is very good, and the true ratio is usually well below the measured one.

Share of strategies that are ahead of the fair benchmark:

| True ratio | 20 sessions | 60 sessions | 1 year | 3 years | 5 years |
| --- | --- | --- | --- | --- | --- |
| 0 (empty) | 51% | 50% | 50% | 50% | 50% |
| 0.5 | 60% | 64% | 72% | 82% | 88% |
| 1 | 67% | 75% | 87% | 96% | 98% |
| 2 | 79% | 88% | 97% | 100% | 100% |

A test that is wrong one time in twenty and finds four working strategies in five needs about 25 years at a ratio of 0.5, 6 years at 1 and a year and a half at 2.

The page puts the strategy's own figures beside the result: the range its return should fall in nine times in ten, and the range of its lead over the fair benchmark if it keeps the share of its measured edge the evaluator assumes (`evidence.edge_share`), and if it has none.

What a few weeks can show is whether the machinery holds: signals that come out the same, trades that can be placed in time, few revisions, and a result that does not depend on filling at the very next open. That is why the page also shows the account with every fill one session late.

How long a strategy stays on paper, what moves it to a small live size and what retires it is the owner's decision. Nothing here changes a strategy's status, its size or the evaluator's gates.

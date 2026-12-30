# Copies of the ledger

The ledger holds every signal, strategy, evaluation and paper account, and it lies on one disk. So `research daily` ends with a copy of it in the instance's storage, beside the data. You can make one at any time.

```sh
uv run research ledger-copies make                    # copy now, then tidy older copies
uv run research ledger-copies list                    # every copy in the storage, the oldest first
uv run research ledger-copies unpack NAME ~/restored  # into an empty folder, or a new one
```

## What a copy is

A copy is one packed file, `ledger_copies/<mark>-<time>.tar.gz` in the lake folder. The time is in UTC. The mark is the instance's own, so instances that share a storage never write over or tidy away each other's copies. It comes from a random value in `config/copies_mark` and the instance's path, so an instance that moves to another folder gets a new mark, and so does a duplicate of the whole folder. Only a duplicate at the same path on another machine keeps it: delete its `config/copies_mark`.

**A copy counts only once it has been checked.** After the upload the whole file is read back, and its size and checksum are compared. Then a small note with both is written beside it (`.json`). A packed file without a note that can be read does not count, and `list` says so.

`research daily` says when the last good copy was made and how many are kept. A copy that fails is listed under "Needs attention", and the update itself goes on. With `backend: local` the copies lie in the local lake folder, and the report says that they are on this machine. They then help against a mistake, not against a lost disk.

## Settings

In `config/storage.yaml`:

```yaml
ledger_copies:
  folders: [ledger]
  keep_daily: 14
  keep_monthly: 12
```

- **`folders`** are folders of the instance, by name. `ledger` must be among them. `secrets`, `.env`, `cache` and the lake are refused, also through a link, and so is a link that leads out of the instance. `config`, `roles` and `assignments` can be added: they are not in a copy otherwise. Only the ledger is locked while it is packed.
- **`keep_daily`** keeps the newest good copy of each of the last 14 days that have one, and **`keep_monthly`** the newest of each of the last 12 months. Days are in UTC, so an evening's copy in New York gives way to the next morning's.

Older copies are removed only after a new one has been checked. The newest good copy always stays, and so does any file that this feature did not write.

## While agents are at work

The ledger is packed under the lock that its writers use, so a copy never holds half a write. It can be read and written like the ledger itself. Reading goes on meanwhile. A tool call that writes waits until the packing is over: seconds as a rule, a little over a minute for 600 MB in 30,000 files on a busy machine. The upload holds nobody up. S3 takes a file of up to 5 GB in one piece; a larger copy fails, and the report says so.

A copy taken during a session lacks what the session wrote after the packing began: later calls in the trial log, a signal registered a minute later, the end of the run. The run is in the copy as `open`.

A copy never holds what is not in the ledger, such as the sessions' transcripts and the pages under `reports/`.

## Going on from a copy

`unpack` checks the file against its note once more. It refuses a folder that is not empty or that lies inside the instance, so it never writes over a ledger. It works in `.unpacking` inside the folder you name, and a second unpacking into the same folder is refused. If it was killed, delete that folder and start again. To put an unpacked ledger to use:

1. If the instance is lost, create a new one with `research init` and fill in `.env` and `config/storage.yaml` with the same storage as before.
2. Run `research ledger-copies list` and unpack the copy you want. Copies of the lost instance are marked as another instance's.
3. Stop the daily update and all sessions. Move the instance's `ledger` folder aside, then move `~/restored/ledger` into its place. Keep the old folder until you are sure.
4. Run `research run list`. Close each run that was open when the copy was made with `research run end RUN`.
5. Run `research daily`. It catches up the paper accounts. Sessions that the copy lacks are recorded as written late.

A new instance has a new mark. The copies of the lost one stay in the storage until you delete them there by hand.

Without the engine, `tar -xzf` unpacks the file. The folder `ledger` in it is an ordinary git repository.

## Deleting the data

`research purge-data --yes` empties the lake folder and leaves the copies, because they hold measurements and not market data. With `--ledger-copies` it removes this instance's copies too, unless a daily update or a copy is at work: then it says so and removes nothing. Those of other instances always stay.

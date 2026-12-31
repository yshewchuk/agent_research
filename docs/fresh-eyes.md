# Finder sessions without earlier work

Every finder sees the record of the store it works on. That avoids repeats, but it may also narrow what a session looks
for. To find out, a share of the finder sessions can work without the record. What they register goes through the same
checks into the same record, so no session is wasted.

**Setting it.** `fresh_eyes_share` in `config/agents.yaml`, from 0 to 1. At 0, the default, nothing changes. Otherwise
`research agent run` draws for each finder session as it starts. `--fresh-eyes` and `--no-fresh-eyes` set it for one
session, and the record then says `set` and not `drawn`. Trials and benchmarks never draw. ([Web access](web-access.md) and
[developer features](simulator.md#features-for-a-share-of-the-sessions) are drawn in the same way, each apart from the others.) The first session on a store
always sees the record, since there is nothing to leave out yet.

**What such a session sees.** Its own work, through the same tools: `search_ledger` lists only its own signals,
`data.signal(...)` reads only those, and a signal is compared only with those in what `test_signal` and
`register_signal` say. Another session's id is refused in the words used for an unknown one. Its prompt says so after
the assignment, in two sentences: earlier sessions have worked on the store, and it does not see their work. One
thing shows: signals are numbered through, so the id of its first signal tells roughly how many there are. Where
[`held_up_shown`](ranking.md#what-finders-are-told-of-earlier-signals) is on, such a session is also told how many earlier signals of
a kind held up. That names no fund, theme or signal.

**Assignments that need the record.** One that asks for signals to add to known ones holds the line `{needs_record}`.
The line is taken out before the agent reads the text. With `--fresh-eyes` such an assignment is refused before anything
starts. With a drawn share its session sees the record and is left out of the comparison.

**What the owner gets.** The run record, the session's summary and each card have `fresh_eyes`: whether the session saw
the record and how that was decided. No agent is shown it. The card is compared with all earlier signals as always
(`status`, `duplicate_of`, `most_similar`, the family), and `told` holds what the session was told instead.

**Copies.** A near-copy of an earlier signal is registered, measured and marked a duplicate as always.

- A near-copy of a signal registered under the other claim would be refused in any other session. Here it is
  registered as a duplicate, with `second_claim`, and its measurement on the held-back bars is not kept, so it stays
  unconfirmed. Later sessions are not held to its claim.
- A developer is not offered a copy that such a session made of another session's signal: it is not listed, and its
  name is answered with the signal it copies.
- The copy joins the family of what it copies, so it brings no final test of its own.

**The report.** `research agent fresh-eyes` compares the sessions that were drawn, by model. For each session it counts
the signals registered, those confirmed on the bars held back, those of them that are new, and those of the new ones
that are unlike every earlier signal. New means no near-copy, by `duplicate_threshold`, of a signal registered before
the session began. As for duplicates, the same formula asked about another fund or horizon is new, which a session
that sees the record may avoid; the fourth row leaves those out. A signal that could not be compared with every earlier
one, because the code of one no longer runs, is not counted as new; a last row then says how many there are. A near-copy
of the session's own signal counts once. The 90% range comes from drawing the sessions of each side again. Until there
are 50 sessions on each side only their numbers are shown, so that nobody stops on a lucky start. `--early` shows the
result anyway and says so. Sessions that failed are left out and counted.

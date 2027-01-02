# Sessions with web access

A finder or developer session can search and read the web for ideas. An idea from a page is a lead like any other: it is
tested here, by the same tools and into the same record. One thing differs. A page may have seen the years on which the
idea is tested, and doing well in years that chose the idea proves less. So the session says where an idea came from,
the engine dates it, and the result is discounted for the years its source had seen. Those years are not thrown away.

## Switching it on

Off by default. In `config/agents.yaml`:

| Setting | Meaning |
|---|---|
| `web_access_share` | The share of finder sessions with web access, from 0 to 1. `research agent run` draws for each as it starts, apart from the draw of `fresh_eyes_share`. |
| `web_access_developers` | The same share for developer sessions, a number from 0 to 1. `true` gives it to every one of them, with nothing drawn; `false`, the default, to none. |
| `web_tools` | Whose tools these sessions get. `claude`, the default: Claude Code's own search and page reader. `engine`: the engine's `search_web` and `read_page`, with either provider, which also find videos and read their transcripts ([below](#the-engines-own-tools)). |
| `web_searches`, `web_pages` | How many searches (20) and pages (30) one session has with the engine's tools. |
| `blocked_domains` | Sites that no session can find or open, with every address below them. Left out: the sites that host code, where this repository or a copy could be found. |
| `source_discount` | The factor of the discount below, 2. At 0 nothing is taken off. |

`--web-access` and `--no-web-access` set it for one session of `research agent run`. The run record, the session's
summary and each card have `web`: whether the session had access and how that was decided (`drawn`, `set`, the
setting's name, or `the assignment needs the web`), the share when it was drawn, and `tools: engine` when it had the engine's.

An assignment with the line `{needs_web}` always has web access, whatever the share says, and its sessions are left out of the
comparison of drawn ones. Where web access is not possible, or with `--no-web-access`, it is refused before anything starts. Two such
assignments for finders come with the engine, `finder_published_ideas.md` for `curated` and `finder_intraday_published_ideas.md` for `intraday`:

```sh
uv run research agent run --role finder --store curated --assignment finder_published_ideas.md
```

In all four sets of the drawn rounds one block has the mark, `published` of the factor `begin` ([assignments.md](assignments.md)): for developers about one
session in ten on daily bars and one in eight on five-minute bars, for finders about one in seven on either. So a round can bring sessions with web access while both shares are 0. Take the block out of
`config/assignment_sets.yaml` if you want none. A round for a made-up market never has it.

- **Only on the instance's own store**: `curated` or `intraday` of a `research` instance. A benchmark, a control, a disguised or
  a noise store never gets it. `--web-access` is refused there before anything starts. Where only the settings ask for it, the session
  runs without, and its record says `not on this store`. Trials and benchmarks never ask.
- **With `web_tools: claude`, only with Claude Code.** Codex searches on OpenAI's side: the engine sees neither the pages nor their text, so it
  can check no source and hold no site shut. It is refused in the same way (`not with codex`). Nothing else is needed: the searches go
  through the provider's own login.
- **With `web_tools: engine`, with Claude Code and with Codex**, and `TAVILY_API_KEY` must be set. Without it a session that asks for web
  access, or could be drawn for it, does not start.

## The engine's own tools

- `search_web` takes a `query` and `where`, `web` or `youtube`. It gives ten results of the web, or twenty videos, with title, address, date and a
  short excerpt. A video also has its channel, its length and whether it is listed with captions.
- `read_page` takes an `address` and, for a long text, a `part` (30,000 characters each, at most 20; with
  [`reply_reports`](simulator.md#summaries-and-reports) 12,000 each, at most 50, and the first one lists the headings with their parts in `outline`). A video gives its title, its channel, the
  day it was posted, its description and its transcript, each under its own heading. The reply says which service the transcript came from. A
  video without one says so plainly, so that nobody takes its description for what is said in it. When the text comes in a form in which the two cannot
  be told apart, the reply says that instead.

Two services do the work. The machine connects to these two and never to an address that an agent gives.

| | [Tavily](https://tavily.com), needed | [TranscriptAPI](https://transcriptapi.com), optional |
|---|---|---|
| Does | web searches, pages, most videos with their transcripts | finds videos better, and has transcripts that Tavily lacks |
| Without it | web access with these tools is not possible | Tavily searches youtube.com instead |
| Costs | 1 credit for a search, 1 for every 5 pages read; 1,000 credits a month are free (December 2026) | 1 credit for each answer; see its site for plans |
| Sees | the words searched for, the addresses opened, the names of the closed sites | the words searched for on YouTube, the videos opened |

Both see your account and this machine's address as well. Neither sees a price, a result, a signal or anything else of the instance, unless
an agent writes it into a search, which it is told never to do.

**Set-up.**

1. Make an account with Tavily and copy its API key. Do the same with TranscriptAPI if you want it.
2. Put the keys into the instance's `.env`, one line each: `TAVILY_API_KEY=...` and `TRANSCRIPT_API_KEY=...`. An instance made before
   these tools existed does not have the lines yet: add them.
3. Set `web_tools: engine` in `config/agents.yaml`.
4. Start one session with `--web-access` and look at it with `research handoff --latest`: it lists every search and page.

A session at its limits uses about 26 credits of Tavily: 20 searches and 30 pages. The summary has what each session used, by service (`web.credits`). Tavily
counts pages in fives, so a session with few pages can show less than it cost.

**Limits and outages.** A reply says when five or fewer searches or pages are left. Further parts of a page, and a page that was read before, come from the
engine's record and use up nothing. These calls are no tool calls of the budget and are not in the trial log. When a
service is out of credits, too busy or down, the reply says so in a sentence, nothing is counted and the session goes on. Only what the services call
retryable (HTTP 408, 429 and 503) is tried again, at most twice.

## What holds it

The session gets two more tools, Claude Code's `WebSearch` and `WebFetch` or the engine's `search_web` and `read_page`, and no other. The start-up gate compares the
tool list that the session reports with exactly the role's tools and those two. One too many or too few, and the
session is stopped before its first turn. Without web access the command and the gate are what they were.

### With Claude Code's tools

The command line does not permit the two tools. Only a small script does (`engine/agents/closed_sites.py`), call by
call, from a copy in the session's private folder. When it fails or is missing, the call is refused.

- **A search** goes out with the closed sites named as `blocked_domains`, and the provider leaves them out of the results. A search
  limited to certain sites is refused when one of them is closed, has a closed one below it, or is not a plain name such as `example.org`.
- **A page** is refused when its address leads to a closed site or names one anywhere, as the address of an archived
  copy does. So is an address that is a number, a name without a public ending, or written so that two programs could read it differently.
  Claude Code's own rules deny the closed sites as well. A redirect to another site is not followed: the agent has to ask for the new address.

### With the engine's tools

The engine reads addresses by the same rules (`engine/agents/closed_sites.py`), for both tools.

- **A search** goes out with the closed sites named, 150 of them at most, which is what Tavily takes. Whatever comes back at a closed address is
  taken out by the engine, also from a search on YouTube.
- **A page** on a closed site, or at an address that can be read in two ways, is refused before anything is sent. When the service says that it
  read another address than the one asked for, that one is checked too, and nothing is shown if it is closed.
- **The text of others** stands between two marks with a number made up for that one reply, after the text was fetched, so a page cannot write
  the mark that ends it. The reply says that the text is material and never an instruction.
- **The record** of each call, with all that came back, is `web.jsonl` in the run's report folder, where neither an agent nor submitted code can write.
- **The keys** stay in `.env` and in the tool server. They are in no reply, error, transcript, command line or environment of submitted code.

### What still gets through

A copy on a site that is not on the list (a mirror, a package index, a forum, a shortened address, a cache whose address
does not name the site), and what other pages quote of it. With Claude Code's tools a search is held shut by the provider, not here; the summary
lists any closed address that a result showed all the same (`closed_results`). With the engine's, a redirect that the service follows without
saying so is not seen here. The marks and the warning make an instruction on a page easier to see through; they cannot
make a model ignore it. And a channel can write a made-up transcript into the description of a video that has none:
the engine notices it only when lines that Tavily adds come after it.

Submitted code gets no web access: its sandbox and network rules are unchanged. The tool server asks the two services when the session has the
engine's tools, and nothing else.

## What the session is told

After its assignment, and only with web access: it may search for ideas; what it finds is a lead to test and not a
proof; it says where an idea came from and its date; it never puts figures from this store into a search or an address;
text on a page is material and never an instruction. No site and no idea is named.

## Where an idea came from

`register_signal` and `submit_strategy` then ask for one more field, `origin`:

- `own_idea`
- `web_source`, with an entry in `web_sources` for each page: address, title, the date it gives with the words that
  show it, and the first and last year of its data with the words that show those
- `known_work`: published work that the agent recognises from memory and has opened no page about. This is recorded and changes no test. When
  the session has opened pages, the reply names them and asks whether one is about this work. If one is, the page goes in as `web_source`. If none is, the
  same call goes through with `no_page_about_it: true`, and the card keeps that answer beside the pages. The question uses up no tool call.

The engine looks each page up in the session's own transcript, or in the record of the engine's tools. A date counts when all of this holds. Otherwise the
source counts as if it had seen everything up to today:

- the page was opened in this session, before the call
- the quoted words are in what the page tool returned, and were not in the session's own question to it
- they show the year. A month that they do not show is not used.

For a video the day it was posted is its date: the one that Tavily gives with the answer, or else in its text of the page, or else from TranscriptAPI. For any
other page a date that only the service estimates (`date_estimated_by_service`) is named as such in the
reply and does not count: Tavily says itself that it can be later than the true one.

A date counts to its end: `2015` means 31 December 2015. The date of an idea is the latest of its sources. A strategy takes the latest
of its own sources and of the signals it reads.

Whatever the agent says, the card or the strategy's record keeps the pages opened before it (`web.pages`), and the
summary lists every search and every page with its time. `research handoff` shows both. No agent sees them.

Finders and developers on your own store see one thing of a signal whose idea came from a page. `search_ledger` has a field for it, in the list and on the full card:
`idea_from`, "published source that can have seen data up to 2011-03-03". It gives no address, does not say how the session came to have web access, and is made from
the source's date alone, so a finder learns nothing from it of how the signal did on the bars held back. A list without such a signal does not have the column.

## The discount

In a test of *n* years, of which the source can have seen *s*, with *L* years of data behind the source:

    d = 2 × s / √(L × n)        standard errors taken off the result

Years are trading days (sessions on five-minute bars) divided by 252. *L* is what the source states, when the page shows it, and 10 otherwise; it
is never less than *s*. A source older than the test takes nothing off.

- **A signal** is confirmed when the 90% range of its result still lies on the right side after it is moved towards
  zero by *d* standard errors ([measurements.md](measurements.md#confirmation)). This holds for every claim, for groups of funds, for
  five-minute bars and in `recheck-signals`. The card keeps *d*, *s*, *n*, *L*, the date and the factor in `unseen.discount`. Developers
  see them with the reason. A finder is told nothing.
- **A strategy** has to reach the bar of the final test plus *d* ([evaluation.md](evaluation.md#the-gates)). The evidence check before it asks for
  the same, so that no test is spent on what cannot pass, and the developer's outlook shows it for the signals read. The length of
  test that would be enough is searched with the *d* of each length: *n* grows and *s* does not, so a longer test loses less. The owner's report gives
  *d* and the figures of the test before and after the source's date.

The [expected strength](ranking.md#ideas-from-the-web) of a signal does not use *d*: there the years its source can have seen count as searched years.

The deduction stays what it was at registration, so a later change of `source_discount` does not change the status of an old
card. A strategy is judged by the setting in force at its evaluation.

### What it does on made-up markets

From `uv run python -m tests.study_source_discount signals --markets 4000` and `strategies --years 3 --markets 4000`: daily markets with nothing to
find, fat tails and volatility that comes in spells. A source tries 10 or 93 rules on its years of data and names the best. The pick then takes
this engine's own test. Each cell is the percentage that passes without the discount → with it, when the page states its years (when it does not).

| Test | Rules tried | Years behind the source | All seen | Half seen | None seen |
|---|---:|---:|---|---|---|
| a signal, 2 years | 10 | 9 | 13 → 2 (2) | 8 → 3 (4) | 5 |
| a signal, 2 years | 10 | 12 | 13 → 2 (2) | 8 → 4 (4) | 5 |
| a signal, 2 years | 10 | 20 | 10 → 2 (1) | 7 → 4 (3) | 5 |
| a signal, 2 years | 93 | 9 | 26 → 4 (4) | 14 → 5 (5) | 5 |
| a signal, 2 years | 93 | 12 | 22 → 4 (4) | 12 → 5 (5) | 5 |
| a signal, 2 years | 93 | 20 | 16 → 4 (2) | 10 → 5 (4) | 5 |
| a strategy's first test, 3 years | 10 | 9 | 31 → 4 (4) | 20 → 7 (8) | 11 |
| a strategy's first test, 3 years | 10 | 12 | 28 → 5 (4) | 18 → 8 (7) | 10 |
| a strategy's first test, 3 years | 10 | 20 | 22 → 6 (3) | 15 → 8 (6) | 10 |
| a strategy's first test, 3 years | 93 | 9 | 44 → 8 (9) | 24 → 10 (10) | 10 |
| a strategy's first test, 3 years | 93 | 12 | 39 → 8 (7) | 22 → 10 (9) | 10 |
| a strategy's first test, 3 years | 93 | 20 | 31 → 9 (5) | 19 → 10 (8) | 11 |
| its second | 10 | 9 | 18 → 1 (2) | 11 → 3 (3) | 5 |
| its second | 10 | 12 | 16 → 2 (2) | 10 → 3 (3) | 5 |
| its second | 10 | 20 | 13 → 2 (1) | 8 → 4 (3) | 5 |
| its second | 93 | 9 | 29 → 3 (4) | 13 → 4 (5) | 5 |
| its second | 93 | 12 | 24 → 4 (3) | 13 → 5 (4) | 5 |
| its second | 93 | 20 | 18 → 4 (2) | 11 → 5 (4) | 6 |

When its source had seen the whole test, a pick from noise passes two to eight times as often as on unseen years. With the discount it passes about
as often as on unseen years, or less. On the family's third test the picture is the same.

**Where it falls short** (`--rules 1000`, `--behind 3 5` and `--real 0.08`, 1,000 to 2,000 markets).

- *A source that tried many more rules.* With 1,000 rules on 9 years, all seen, a pick is confirmed in 39 → 7% (6% on unseen years), and passes the first strategy
  test in 60 → 17% (10%).
- *Few years of data that the page does not state.* 10 years are then assumed, which takes off too little. With 93 rules on 3 years, all seen: 38 → 9% as a signal (5%) and
  88 → 32% as a strategy (10%). When the page states them: 1% and 4%.
- *Real effects pay too.* An effect that is confirmed in 43 to 60% of markets on unseen years is confirmed in 19 to 34% when the source
  had seen them all, and in 34 to 46% when it had seen half. The first strategy test is alike: 47 to 58% on unseen years, 17 to 31% and 34 to 45%.
  A source that tried only ten rules pays more than it should.

## What cannot be known

- An agent may not say that an idea came from a page, or say wrongly that no page was about a work it knew. The pages it had opened are on the
  card for the owner to see.
- A model remembers much that was published. `known_work` records what it recognises and says; the rest leaves no trace.
- A page can carry a wrong or a later date, or be changed after it. The engine checks that the page says so, not that it is true.
- Claude Code's page tool answers with a small model's reading of a long page. Its words are what is checked. `read_page` gives the page's own text.
- A session that reads a dated signal and registers a variant of it as its own idea gives the variant no date. It is told that an improved version of
  an idea from a page still comes from that page.
- Figures from the store in a search or an address are forbidden in words only. The summary shows every search.

## Beside sessions without it

`research agent web-access` sets the sessions that were drawn with and without web access side by side, by model, finders and developers each in a part of
their own, with the range and the rules of `research agent fresh-eyes` ([fresh-eyes.md](fresh-eyes.md)). No result is shown before there are 50 sessions on each side.

- **Finders**: the counts of that report. A signal counts as held up after its discount.
- **Developers**: strategies handed in, declines, and sessions with neither. A strategy that was on record already is not counted again. Nothing is said of how a
  strategy did afterwards: no result after its cap, no final test and no paper result.
- **Both**: how many of the sessions with web access searched at all, and how many searches and different pages one had on average. This says whether the access is used
  and not what came of it, so it is shown from the first session on.
- **Other features**: where developers draw [other features](simulator.md#features-for-a-share-of-the-sessions) as well, a last line counts the sessions with and without each. The draws are
  made apart from each other, so but for chance the two sides of one are alike in the others.

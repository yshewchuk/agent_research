"""Where a signal or a strategy came from, for sessions that can read the web, and what that takes off its result.

A page may have seen the very years that a signal or a strategy is tested on. Doing well there then proves less, so the
result is discounted and not thrown away (docs/web-access.md). Four steps:

- the session declares where an idea came from (`take_origin`), and names each page with its date and the page's words
- the engine reads what the session did on the web (`read_web`), from its transcript or from the engine's own record of
  search_web and read_page (tools/web.py), and checks that the page was opened and says so (`checked`)
- the sources give the idea its date (`label`): the end of the period that they can have seen
- the days of a test up to that date give the deduction (`discount`), in standard errors of the result

A signal without a web source has no label, and nothing here touches it.
"""
from __future__ import annotations

import calendar
import json
import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit

from .config import ConfigError, Instance

SEARCH, FETCH = WEB_TOOLS = ("WebSearch", "WebFetch")       # Claude Code's own, and all that web access adds
ENGINE, ENGINE_WEB_TOOLS = "engine", ("search_web", "read_page")     # ours, in their place where `web_tools` says so (tools/web.py)
TRANSCRIPT_FILE = "transcript.jsonl"      # below reports/runs/<run>/, written by the launcher as the session goes
WEB_FILE = "web.jsonl"                    # beside it, written by the engine: each call of ours, what was asked and what came back
ORIGINS = ("own_idea", "web_source", "known_work")
MAX_SOURCES = 10
MAX_URL, MAX_TITLE, MAX_QUOTE = 2000, 300, 400
SOURCE_FIELDS = ("url", "title", "published", "date_quote", "data_from", "data_to", "data_quote")
YEAR_OF_DAYS = 252
UNSTATED_YEARS = 10.0                     # years of data taken for a source that states none
DEFAULT_FACTOR = 2.0                      # `source_discount` in config/agents.yaml
PUBLISHED = re.compile(r"(\d{4})(?:-(\d{2})(?:-(\d{2}))?)?")
VIDEO = re.compile(r"https?://(?:www\.|m\.|music\.)?(?:youtube\.com/(?:watch/?\?(?:[^#\s]*&)?v=|(?:shorts|live|embed)/)|youtu\.be/)([\w-]{11})(?![\w-])",
                   re.IGNORECASE | re.ASCII)
MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december")


def has_web(run: Mapping) -> bool:
    return bool((run.get("web") or {}).get("access"))


def engine_web(run: Mapping) -> bool:
    """Whether a session with web access has the engine's own two tools and not Claude Code's."""
    return has_web(run) and run["web"].get("tools") == ENGINE


def real_store(inst: Instance, store: str) -> bool:
    """Whether a store holds the owner's data. Every benchmark, control and made-up market is a `calibration` instance,
    whatever its store is called."""
    return store in ("curated", "intraday") and inst.kind == "research"


def discount_factor(inst: Instance) -> float:
    """`source_discount` in config/agents.yaml: how many standard errors a source is worth that saw the whole of a
    test as long as its own data."""
    value = (inst.load_config("agents") if (inst.config_dir / "agents.yaml").is_file() else {}).get("source_discount")
    if value is None:
        return DEFAULT_FACTOR
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value < math.inf:
        raise ConfigError("config/agents.yaml: source_discount must be a number of at least 0")
    return float(value)


# ---------- what the session did on the web ----------

def _text(content) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(b["text"] for b in content or () if isinstance(b, dict) and isinstance(b.get("text"), str))


def read_calls(file: Path) -> list[dict]:
    """The calls of search_web and read_page that the engine wrote down (tools/web.py), in order, each put together from its lines."""
    calls: dict[int, dict] = {}
    for line in file.read_text(encoding="utf-8").splitlines() if file.is_file() else ():
        try:
            step = json.loads(line)
        except ValueError:                        # the line being written now, or cut off when a session was stopped
            continue
        calls.setdefault(step["call"], {}).update(step)
    return list(calls.values())


def _engine_calls(calls: list[dict]) -> dict:
    texts = {c["call"]: c["parts"] for c in calls if "parts" in c}
    searches, pages = [], []
    for c in calls:
        asked, parts = c["asked"], texts.get(c.get("copy_of", c["call"]), [])
        if c["tool"] == "search_web":
            searches.append({"query": asked["query"], "time": c["time"], "links": c.get("links", [])})
        else:
            opened = asked["part"] <= len(parts)
            pages.append({"url": asked["url"], "time": c["time"], "opened": opened, "asked": "", "text": parts[asked["part"] - 1] if opened else ""})
    return {"searches": searches, "pages": pages}


def web_credits(path: Path) -> dict[str, int]:
    """What the calls of search_web and read_page beside a transcript cost, by service, in its own credits."""
    spent: Counter = Counter()
    for call in read_calls(path.with_name(WEB_FILE)):
        spent.update(call.get("credits") or {})
    return dict(spent)


def read_web(path: Path) -> dict:
    """The searches and pages of a session, in order: {"searches": [{"query", "time", "links"}], "pages": [{"url",
    "time", "opened", "asked", "text"}]}. A page is opened when its text, or a reading of it, came back. `path` is the
    session's transcript. With the engine's own tools their record beside it counts, which has the same words and does not wait for the launcher."""
    if (own := path.with_name(WEB_FILE)).is_file():
        return _engine_calls(read_calls(own))
    calls: dict[str, dict] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    for line in lines:
        if not any(name in line for name in WEB_TOOLS) and "tool_result" not in line:
            continue
        try:
            event = json.loads(line)
        except ValueError:                        # the line being written now
            continue
        message = event.get("message")
        for block in (message.get("content") if isinstance(message, dict) else None) or ():
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_use" and block.get("name") in WEB_TOOLS:
                asked = block.get("input") if isinstance(block.get("input"), dict) else {}
                calls[block.get("id")] = {"tool": block["name"], "asked": asked, "time": event.get("received"), "ok": False,
                                          "text": "", "result": {}}
            elif block.get("type") == "tool_result" and block.get("tool_use_id") in calls:
                call, result = calls[block["tool_use_id"]], event.get("tool_use_result")
                result = result if isinstance(result, dict) else {}
                # a page that has moved or is missing comes back as a note with its status, and no error
                call.update(ok=not block.get("is_error") and result.get("code", 200) == 200, text=_text(block.get("content")),
                            time=event.get("received"), result=result)
    return {"searches": [{"query": str(c["asked"].get("query") or "")[:MAX_URL], "time": c["time"], "links": _links(c["result"])}
                         for c in calls.values() if c["tool"] == SEARCH],
            "pages": [{"url": str(c["asked"].get("url") or "")[:MAX_URL], "time": c["time"], "opened": c["ok"],
                       "asked": str(c["asked"].get("prompt") or ""), "text": c["text"]}
                      for c in calls.values() if c["tool"] == FETCH]}


def _links(result: Mapping) -> list[str]:
    return [str(link["url"]) for part in result.get("results") or () if isinstance(part, dict)
            for link in part.get("content") or () if isinstance(link, dict) and link.get("url")]


def opened_before(web: Mapping) -> list[dict]:
    """What a card or a strategy's record keeps of the pages: address and time."""
    return [{"url": p["url"], "time": p["time"]} for p in web["pages"] if p["opened"]]


# ---------- what the session says ----------

def take_origin(inp, args: Mapping) -> dict:
    """The fields `origin`, `known_work`, `web_sources` and `no_page_about_it` of a call, each problem noted on `inp` (tools/common.py)."""
    origin = args.get("origin")
    if origin not in ORIGINS:
        inp.problem(f"origin is required: one of {', '.join(ORIGINS)}")
    work = inp.text("known_work", MAX_TITLE, required=origin == "known_work")
    given = args.get("web_sources") or []
    if not isinstance(given, list) or len(given) > MAX_SOURCES or not all(isinstance(s, dict) for s in given):
        inp.problem(f"web_sources must be a list of at most {MAX_SOURCES} objects with {', '.join(SOURCE_FIELDS)}")
        given = []
    if origin == "web_source" and not given:
        inp.problem("web_sources is required when origin is web_source: one entry for each page")
    none = args.get("no_page_about_it")
    if none is not None and not isinstance(none, bool):
        inp.problem("no_page_about_it must be true or false")
    return {"origin": origin, "known_work": work, "sources": [_source(inp, s, i) for i, s in enumerate(given, 1)],
            **({"no_page_about_it": True} if none and origin == "known_work" else {})}


def pages_in_question(origin: Mapping, web: Mapping) -> str | None:
    """What an agent is asked that names a work it knew before, with no page, in a session that has opened some: a work
    whose page was opened is a web source. None once it has said that none of them is about the work."""
    if origin["origin"] != "known_work" or origin["sources"] or origin.get("no_page_about_it"):
        return None
    opened = {address_key(p["url"]): p["url"] for p in web["pages"] if p["opened"]}
    return None if not opened else (
        f"This session opened {len(opened)} page(s) before this call: {', '.join(opened.values())}. Is one of them about this work? Then the "
        "idea counts as coming from that page, also when you knew the work before: send the call again with origin web_source and "
        "the page in web_sources. If none of them is, send the same call again with no_page_about_it true. Nothing is recorded yet, and nothing is lost.")


def _source(inp, given: Mapping, number: int) -> dict:
    where, out = f"web_sources entry {number}", {}
    if unknown := sorted(str(k)[:40] for k in set(given) - set(SOURCE_FIELDS)):
        inp.problem(f"{where}: unknown field(s) {', '.join(unknown)}; it takes {', '.join(SOURCE_FIELDS)}")
    for key, limit in (("url", MAX_URL), ("title", MAX_TITLE), ("date_quote", MAX_QUOTE), ("data_quote", MAX_QUOTE)):
        value = given.get(key)
        if value is not None and (not isinstance(value, str) or len(value) > limit):
            inp.problem(f"{where}: {key} must be text of at most {limit} characters")
        elif value and value.strip():
            out[key] = value.strip()
        elif key in ("url", "title"):
            inp.problem(f"{where}: {key} is required")
    if given.get("published") is not None:
        if _end_of(given["published"]) is None:
            inp.problem(f"{where}: published must be a date as YYYY, YYYY-MM or YYYY-MM-DD; leave it out when the page gives none")
        else:
            out["published"] = given["published"]
    for key in ("data_from", "data_to"):
        value = given.get(key)
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or not 1500 <= value <= 2500):
            inp.problem(f"{where}: {key} must be a year, such as 1990")
        elif value is not None:
            out[key] = value
    return out


def _end_of(published) -> date | None:
    """The last day of the year, month or day that a date names."""
    found = PUBLISHED.fullmatch(published) if isinstance(published, str) else None
    if not found:
        return None
    year, month, day = (None if v is None else int(v) for v in found.groups())
    month = 12 if month is None else month       # a month or a day of 0 is no date
    try:
        return date(year, month, calendar.monthrange(year, month)[1] if day is None else day)
    except (ValueError, calendar.IllegalMonthError):
        return None


# ---------- whether the page says so ----------

def _plain(text: str) -> str:
    """Text without case, marks of Markdown and differences in spaces, dashes and quotation marks."""
    text = re.sub(r"[‐-―−]", "-", re.sub(r"[‘’“”\"'`*_#>\\\[\]|]", "", text.lower()))
    return " ".join(text.split())


def video_in(url: str) -> str | None:
    """The YouTube video that an address leads to, in any of the forms such addresses have."""
    found = VIDEO.match(url if "//" in url else "https://" + url)
    return found[1] if found else None


def address_key(url: str) -> str:
    """An address without what does not change the page: how it is reached, `www.`, a last slash and a place on the page."""
    if video := video_in(url):
        return "youtube.com/watch?v=" + video
    parts = urlsplit(url if "//" in url else "//" + url)
    host = (parts.hostname or "").rstrip(".").removeprefix("www.")
    try:
        host += f":{parts.port}" if parts.port not in (None, 80, 443) else ""       # another port is another server
    except ValueError:                                                              # no port at all, so nothing was read there
        pass
    return host + parts.path.rstrip("/") + (f"?{parts.query}" if parts.query else "")


def _year_in(year: int, text: str) -> bool:
    return re.search(rf"(?<!\d){year}(?!\d)", text) is not None


def _shown(published: str, quote: str) -> date | None:
    """The end of the date as far as the quoted words show it: the year they must, a month that they do not is not used."""
    year, month = int(published[:4]), int(published[5:7] or 0)
    if not _year_in(year, quote):
        return None
    if month and not re.search(rf"\b({MONTHS[month - 1]}|{MONTHS[month - 1][:3]}|{MONTHS[month - 1][:4]})\b|(?<!\d)0?{month}(?!\d)", quote):
        published = published[:4]
    return _end_of(published)


def checked(sources: Iterable[dict], web: Mapping, today: str) -> list[dict]:
    """Each source with what the engine found: `date`, the end of the period it can have seen; `dated`, whether that
    is a date the page shows, with the reason when it is not and today counts; `source_years`, the years of data it
    states, or None. Words count only when the page tool returned them and the session had not put them in its own question."""
    out = []
    for source in sources:
        pages = [p for p in web["pages"] if p["opened"] and address_key(p["url"]) == address_key(source["url"])]

        def on_page(quote: str | None) -> str | None:
            plain = _plain(quote or "")
            return plain if plain and any(plain in _plain(p["text"]) and plain not in _plain(p["asked"]) for p in pages) else None

        end, why, words = None, None, on_page(source.get("date_quote"))
        if not pages:
            why = "the page was not opened in this session"
        elif not source.get("published"):
            why = "no date was given"
        elif words is None:
            why = "the words said to show the date are not in what the page tool returned"
        elif (end := _shown(source["published"], words)) is None:
            why = "the words said to show the date do not hold its year"
        elif source["published"] > today[:len(source["published"])]:
            end, why = None, "the date lies in the future"
        years, first, last = None, source.get("data_from"), source.get("data_to")
        if first is not None and last is not None and first <= last and (words := on_page(source.get("data_quote"))):
            if _year_in(first, words) and _year_in(last, words):
                years = float(last - first + 1)
        out.append({**source, "opened": bool(pages), "date": min(end.isoformat(), today) if end else today, "dated": end is not None,
                    **({"undated_because": why} if why else {}), "source_years": years})
    return out


# ---------- the date of an idea, and what it takes off ----------

def latest(labels: Iterable[dict | None]) -> dict | None:
    """Of several labels the one with the latest date; of those the one with the fewest years of data behind it."""
    found = [x for x in labels if x]
    return max(found, key=lambda x: (x["date"], -(x["source_years"] or UNSTATED_YEARS)), default=None)


def label(sources: Iterable[dict]) -> dict | None:
    """The date of an idea from its checked sources: {"date", "dated", "source_years", "from"}. None without a source."""
    return latest({"date": s["date"], "dated": s["dated"], "source_years": s["source_years"], "from": s["url"]} for s in sources)


def idea_behind(spec: Mapping, cards: Iterable[Mapping]) -> dict | None:
    """The date of a strategy's idea: the latest of its own sources and of the signals it reads, so that none is lost."""
    return latest([spec.get("idea"), *(card.get("idea") for card in cards)])


def discount(idea: Mapping, seen_days: int, days: int, factor: float) -> dict:
    """What a label takes off the result of a test of `days` trading days, of which `seen_days` lie on or before its date:
    d = factor x s / sqrt(L x n) standard errors, all in years, L being at least s."""
    seen, years = seen_days / YEAR_OF_DAYS, days / YEAR_OF_DAYS
    behind = max(idea["source_years"] or UNSTATED_YEARS, seen)
    d = factor * seen / math.sqrt(behind * years) if seen else 0.0
    return {"d": d, "seen_years": seen, "years": years, "source_years": behind, "source_years_stated": idea["source_years"] is not None,
            "date": idea["date"], "dated": idea["dated"], "factor": factor, "why": (
                f"The idea came from a web source that can have seen data up to {idea['date']}"
                + ("" if idea["dated"] else " (it has no date that could be checked)")
                + f": {seen:.1f} of the {years:.1f} years of this test. Doing well there proves less, so {d:.2f} standard errors are "
                  "taken off the result.")}

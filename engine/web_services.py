"""The two services behind search_web and read_page (tools/web.py): Tavily searches the web and reads pages, TranscriptAPI
finds videos and has their transcripts. This machine connects to these two and to nothing else: an address that an agent
gives travels as a value inside a request, and a redirect is not followed.

Everything that comes back passes `_ask`. It takes the key out of it, should a service repeat it, and turns every
failure into a `ServiceError` in our own words: what a service says in an error is not passed on.
"""
from __future__ import annotations

import json
import re
import time
from collections import Counter
from collections.abc import Iterable, Mapping
from email.utils import parsedate_to_datetime

import httpx2

TAVILY, TRANSCRIPTS = "Tavily", "TranscriptAPI"
ROOTS = {TAVILY: "https://api.tavily.com", TRANSCRIPTS: "https://transcriptapi.com/api/v2"}
KEYS = {TAVILY: "TAVILY_API_KEY", TRANSCRIPTS: "TRANSCRIPT_API_KEY"}      # in the instance's .env; the second may be missing
RETRYABLE, NO_CREDITS, NO_ACCESS = (408, 429, 503), (402, 432, 433), (401, 403)      # as the services document them
PAUSES = (2.0, 4.0)            # seconds before each of the at most two further tries
LONGEST_WAIT = 30.0            # a service that asks for more is out for longer than a call should stand still
TIMEOUT = 60.0
MAX_RESULTS = 10               # of a web search; videos come twenty at a time
MAX_CLOSED = 150               # sites that one search of Tavily can leave out
MAX_LINE, MAX_EXCERPT = 300, 500
WATCH = "https://www.youtube.com/watch?v="
# Tavily changes how it writes a video from one hour to the next, with and without marks of Markdown. Only the first of
# these has to be there. Its own lines about the video stand above the description or below it.
SPOKEN = re.compile(r"^[ \t#*]*Transcript[ \t#*:]*$", re.MULTILINE)
RELATED = re.compile(r"^[ \t#*]*Related[ \t#*:]*(?:\n\s*(?:- )?<?https?://\S+)*\s*\Z", re.MULTILINE)      # links after the end
ABOVE = re.compile(r"^Description\n(?:[^\n]* views?\n)?Posted: (\d{4}-\d\d-\d\d)$", re.MULTILINE)
BELOW = re.compile(r"^(?:- \*\*)?(?:Published|View count|Chapters):(?:\*\*)?[ \t]*(\d{4}-\d\d-\d\d)?.*$", re.MULTILINE)
CHANNEL = re.compile(r"^(?:- \*\*Author:\*\*|Author:|Channel:)[ \t]+(\S.*)$", re.MULTILINE)
TRANSPORT = None               # the tests put a stand-in here


class ServiceError(Exception):
    """A service gave no answer that can be used. The text is for the agent: one sentence without anything the service said."""


def _without(key: str, value):
    """What a service sent, with the key out of every text and every name in it."""
    if isinstance(value, str):
        return value.replace(key, "[hidden]")
    if isinstance(value, list):
        return [_without(key, v) for v in value]
    return {_without(key, k): _without(key, v) for k, v in value.items()} if isinstance(value, dict) else value


def _line(value) -> str:
    return " ".join(str(value or "").split())[:MAX_LINE]


def _rows(doc: Mapping | None) -> list[dict]:
    return [r for r in (doc or {}).get("results") or () if isinstance(r, dict)]


class Services:
    """The services with one instance's keys. `credits`: what the calls so far cost, by service, in its own credits."""

    def __init__(self, env: Mapping[str, str]):
        self._keys = {name: env.get(key) for name, key in KEYS.items()}
        self.credits: Counter = Counter()

    def _ask(self, name: str, method: str, path: str, nothing: Iterable[int] = (), **sent) -> dict | None:
        """The answer to one request. None for a status in `nothing`: the service works and has nothing there."""
        if not (key := self._keys[name]):
            raise ServiceError(f"{name} is not set up here.")
        for pause in (*PAUSES, None):
            try:
                with httpx2.Client(transport=TRANSPORT, follow_redirects=False, trust_env=False, timeout=TIMEOUT) as http:
                    reply = http.request(method, ROOTS[name] + path, headers={"Authorization": f"Bearer {key}"}, **sent)
            except httpx2.HTTPError:
                raise ServiceError(f"{name} cannot be reached at the moment.") from None
            status, wait = reply.status_code, reply.headers.get("Retry-After", "")
            if status == 200:
                try:
                    doc = _without(key, json.loads(reply.text))           # once decoded: JSON can spell a key in other ways
                except ValueError:
                    doc = None
                if not isinstance(doc, dict):
                    raise ServiceError(f"{name} gave an answer that cannot be read.")
                self.credits[name] += (doc.get("usage") or {}).get("credits") or 0 if name == TAVILY else 1
                return doc
            if status in nothing:
                return None
            if status in NO_CREDITS:
                raise ServiceError(f"{name} has no credits left.")
            if status in NO_ACCESS:
                raise ServiceError(f"{name} does not accept the key it was given.")
            if status not in RETRYABLE:
                raise ServiceError(f"{name} had a failure (HTTP {status}).")
            wait = max(float(wait), pause or 0) if wait.isdecimal() else pause
            if pause is None or wait > LONGEST_WAIT:
                raise ServiceError(f"{name} is too busy at the moment.")
            time.sleep(wait)

    # ----- searches: a list of results, each with its `address` -----

    def search(self, query: str, closed: Iterable[str] = (), only: Iterable[str] = ()) -> list[dict]:
        """A web search that leaves out the `closed` sites, or stays on `only` these."""
        where = {"include_domains": list(only)} if only else {"exclude_domains": list(closed)[:MAX_CLOSED]}
        doc = self._ask(TAVILY, "POST", "/search", json={"query": query, "max_results": MAX_RESULTS, "include_published_date": True,
                                                         "include_usage": True, **where})
        return [{"title": _line(r.get("title")), "address": str(r.get("url")), "date_estimated_by_service": r.get("published_date"),
                 "excerpt": str(r.get("content") or "")[:MAX_EXCERPT]} for r in _rows(doc)]

    def videos(self, query: str) -> list[dict]:
        """A search for videos on YouTube: with TranscriptAPI, or with Tavily where that has no key, no credits or a failure."""
        try:
            doc = self._ask(TRANSCRIPTS, "GET", "/youtube/search", params={"q": query, "type": "video"})
        except ServiceError:
            return self.search(query, only=["youtube.com"])
        return [{"title": _line(r.get("title")), "address": WATCH + str(r.get("videoId")), "posted": r.get("publishedTimeText"),
                 "channel": _line(r.get("channelTitle")), "length": r.get("lengthText"), "captions": r.get("hasCaptions"),
                 "excerpt": str(r.get("descriptionSnippet") or "")[:MAX_EXCERPT]} for r in _rows(doc)]

    # ----- pages -----

    def page(self, address: str) -> dict | None:
        """{"read": the address the service says it read, "title", "text", "date": its guess}. None: it got no text there."""
        doc = self._ask(TAVILY, "POST", "/extract", nothing=(400, 422), json={"urls": [address], "include_published_date": True,
                                                                               "include_usage": True})
        for r in _rows(doc):
            if str(r.get("raw_content") or "").strip():
                return {"read": str(r.get("url")), "title": _line(r.get("title")), "text": str(r["raw_content"]), "date": r.get("published_date")}
        return None

    def video(self, video: str) -> dict | None:
        """{"read", "title", "channel", "posted", "description", "transcript", "transcript_from"}, each empty when nobody has
        it, "unsplit" when a transcript may stand in the description, and "trouble" when TranscriptAPI could not be asked
        for what was missing. None: there is no such video to be had."""
        about, trouble = {}, None
        try:
            if page := self.page(WATCH + video):
                about = {"read": page["read"], "transcript_from": TAVILY, **_parsed(page["text"], page["title"], _day(page["date"]))}
        except ServiceError as e:
            trouble = e
        try:
            if not about.get("transcript"):
                said = self._ask(TRANSCRIPTS, "GET", "/youtube/transcript", nothing=(400, 404, 422),
                                 params={"video_url": video, "format": "text", "include_timestamp": False})
                if said and said.get("video_id") == video:
                    about.update(transcript=str(said.get("transcript") or ""), transcript_from=TRANSCRIPTS)
            if not about.get("posted"):
                more = self._ask(TRANSCRIPTS, "GET", "/youtube/video/metadata", nothing=(400, 404, 422), params={"video_url": video})
                if more and more.get("videoId") == video:
                    known = {"title": _line(more.get("title")), "channel": _line((more.get("channel") or {}).get("name")),
                             "posted": _line(more.get("publishDate")), "description": str(more.get("description") or "")}
                    about = {**known, **{k: v for k, v in about.items() if v}}
        except ServiceError as e:
            about["trouble"] = str(e)
            trouble = trouble or (e if self._keys[TRANSCRIPTS] else None)       # without a second key there is nobody else to ask
        if not any(about.get(k) for k in ("title", "description", "transcript")):
            if trouble:
                raise trouble
            return None
        return about


def _day(value) -> str:
    """A date that Tavily gives, such as "Mon, 26 Jan 2026 00:00:00 GMT", as 2026-01-26. Empty when it is none."""
    try:
        return parsedate_to_datetime(str(value)).date().isoformat()
    except ValueError:
        found = re.match(r"\d{4}-\d\d-\d\d", str(value or ""))
        return found[0] if found else ""


def _parsed(text: str, title: str, day: str) -> dict:
    """The parts of a video's page: after its last heading "Transcript" stands what is said, and before it the description,
    with Tavily's lines about the video. `day`: the date in Tavily's answer, which goes before one in the text, where a
    channel can write what it likes. "unsplit": no transcript was found, and this is no layout that is known to do without."""
    headings = list(SPOKEN.finditer(text))
    before, said = (text[:headings[-1].start()], RELATED.sub("", text[headings[-1].end():]).strip()) if headings else (text, "")
    if BELOW.search(said):                       # Tavily's lines come after the description, so that heading is the channel's own
        before, said = text, ""
    before = RELATED.sub("", before).strip()
    above, below, channel = ABOVE.search(before), list(BELOW.finditer(before)), CHANNEL.findall(before)
    ends = above or below and not before[below[-1].end():].strip()
    return {"title": title, "channel": _line(channel[-1]) if channel else "", "description": before, "transcript": said,
            "posted": day or (above[1] if above else next((m[1] for m in reversed(below) if m[1]), "")),
            **({} if said or ends else {"unsplit": True})}

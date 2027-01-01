"""Series: data that can be read and never held.

A series is one number per day that is not a fund's bar: a volatility index, a fund's implied
volatility, the trading days to the next option expiry. Every source comes in through one door:

- one curated dataset, `series_daily`, with a row per series and day: `ticker` (the series'
  name), `date` (the day the value describes), `known_date` (the day from which a run may read
  it: when a value for that day is known once the series is published) and `value`. It lives in the same index as the bars and is cut by the same
  working-copy filter, on `known_date`;
- a catalogue in the store's `index.json`, under `series`: for each name what it is, its unit,
  its source, its first and last day, when its values become known and, where the publisher
  computed early values after the fact, the day publication began;
- `series:` in config/universe.yaml, beside `non_traded`: the series a run of this instance may
  read, as names (`VIX`) or whole sources (SOURCES). `more_series:` beside it, in the same form, is
  offered only to the runs that have the setting `more_series` (config/research.yaml, or drawn for a
  share of the sessions: engine/agents/features.py). The others hold those series for the code of
  registered signals alone (`for_signals` in the run's record) and are told nothing of them.

Values from before publication began. Some publishers calculated early values afterwards, when
they launched a series. Those values keep the same rule, so they can be used, although nobody
could have read them on their `known_date`. The catalogue gives the day publication began, and
`list_universe` and a signal's card say in words which values are of that kind.

A series is not a symbol. It is never in `data.symbols`, has no prices, cannot be the fund of an
outcome and cannot be held: submitted code reads it with `data.ref(name)`, where each value sits
on the first bar on or after the day it became known (engine/sandbox/market.py).

Histories of unequal length. Each series enters with its own first day and nothing is cut to
the shortest. A series is offered to a run only if it covers the run's signal-test block: the
bars a finder never sees, on which a signal is measured once at registration. It must begin on
or before the finder's last day and reach the block's end (a few days short is allowed: `SLACK`).
One that does not is listed with the reason, and is not in the run's working copy at all. When
nothing is held back, a series is offered if it has a value on or before the cap.

A disguised or noise store built by `research build-calibration` holds no series: a volatility
index or an event calendar would give the hidden dates away. A made-up store written by a test
may hold made-up series, with day numbers.
"""
from __future__ import annotations

import re
from datetime import date, timedelta

DATASET = "series_daily"
SOURCES = ("cboe", "events", "orats", "treasury", "prices", "auctions", "foreign_holidays", "stress")
COMPUTED = ("events", "foreign_holidays")     # built with the curated zone, when their line in data.yaml says true
MORE = "more_series"                          # the list in universe.yaml, and the setting of a run that is offered it
# a series' name: capitals, digits, dot, dash and underscore, up to 24 characters. A source's
# name is lower case, so the two cannot be confused in config/universe.yaml.
NAME_RE = re.compile(r"^[A-Z0-9][A-Z0-9._\-]{0,23}\Z")
SOURCE_RE = re.compile(r"^[a-z][a-z0-9_]{0,23}\Z")
CATALOGUE_FIELDS = ("what", "unit", "source", "first_day", "last_day", "known", "published_from", "note", "fund", "pauses")
SHOWN_FIELDS = ("what", "unit", "source", "first_day", "known", "published_from", "note")
SLACK = {"days": 7, "day_numbers": 5}       # how far short of the block's end a series may stop

SAME_DAY = "the same day, after the close"
HOW_TO_READ = ("data.ref(name, bars=None) gives a series' values indexed like data.days. Each value sits on the "
               "first bar on or after the day it became known, so it can be used on that bar like a close; a bar "
               "on which nothing new became known holds NaN (.ffill() carries the last value forward). In a "
               "signal write each name out in full, since its record lists what it reads. A series cannot be "
               "an outcome's fund and cannot be held.")


class SeriesError(Exception):
    pass


def check_name(name: str) -> str:
    if not isinstance(name, str) or not NAME_RE.match(name):
        raise SeriesError(f"{name!r} is not a series name: use capitals, digits, '.', '-' and '_', at most 24 characters")
    return name


def wanted(inst, key: str = "series") -> list[str]:
    """`series:` of config/universe.yaml, or `more_series:`: names and sources, as written. Absent or empty: none."""
    from .config import ConfigError

    given = inst.load_config("universe").get(key) or []
    if not isinstance(given, list) or not all(isinstance(x, str) for x in given):
        raise ConfigError(f"universe.yaml: '{key}' must be a list of series names or sources, e.g. [cboe, events]")
    bad = [x for x in given if not (NAME_RE.match(x) or SOURCE_RE.match(x))]
    if bad:
        raise ConfigError(f"universe.yaml: '{key}' holds {bad[0]!r}, which is neither a series name (capitals) "
                          "nor a source (lower case)")
    return list(dict.fromkeys(given))


def all_wanted(inst) -> list[str]:
    """What some run of this instance may read: `series` and then `more_series`."""
    return list(dict.fromkeys([*wanted(inst), *wanted(inst, MORE)]))


def series_settings(inst) -> dict:
    """`series` of config/data.yaml, checked: {source: its section, or true or false for one of COMPUTED}."""
    from .config import ConfigError

    section = inst.data_settings.get("series") or {}
    sections = [s for s in SOURCES if s not in COMPUTED]
    if not isinstance(section, dict) or any(not isinstance(section.get(k) or {}, dict) for k in sections):
        raise ConfigError(f"config/data.yaml: series must hold {' and '.join(f'`{k}`' for k in COMPUTED)}, and the sections "
                          + ", ".join(f"`{k}`" for k in sections))
    for key in COMPUTED:
        if not isinstance(section.get(key, False), bool):
            raise ConfigError(f"config/data.yaml: series.{key} must be true or false")
    return {k: section.get(k, False) if k in COMPUTED else section.get(k) or {} for k in SOURCES}


def catalogue(index: dict) -> dict[str, dict]:
    """The store's catalogue, from its index document: {name: entry}."""
    found = index.get("series") or {}
    return {name: dict(entry) for name, entry in found.items() if isinstance(entry, dict)}


def entry(what: str, unit: str, source: str, first_day, last_day, known: str = SAME_DAY, published_from=None,
          note: str | None = None, fund: str | None = None, pauses: bool = False) -> dict:
    """One catalogue entry. Days are 'YYYY-MM-DD', or day numbers in a made-up store. `pauses`: the series has no value on
    many sessions, as its definition says, so a gap is no fault; `last_day` is then the last day it was worked out for."""
    out = {"what": what, "unit": unit, "source": source, "first_day": _text(first_day), "last_day": _text(last_day),
           "known": known, "published_from": None if published_from is None else _text(published_from)}
    if note:
        out["note"] = note
    if fund:
        out["fund"] = fund
    if pauses:
        out["pauses"] = True
    return out


def _text(day):
    return day.isoformat() if isinstance(day, date) else day if isinstance(day, str) else int(day)


def shown(name: str, e: dict) -> dict:
    """A catalogue entry as list_universe and a signal's card show it."""
    out = {"name": name, **{k: e.get(k) for k in SHOWN_FIELDS if k != "note" or e.get("note")}}
    first, published = e.get("first_day"), e.get("published_from")
    if first is not None and published is not None and _same_kind(first, published) and first < published:
        out["calculated_afterwards"] = (f"values from {first} to the day before {published} were calculated by the "
                                        "publisher after the fact; they can be used here, but nobody could read them "
                                        "at the time")
    return out


def _before(day, days: int):
    if isinstance(day, str):
        return (date.fromisoformat(day) - timedelta(days=days)).isoformat()
    return int(day) - days


def _same_kind(a, b) -> bool:
    return isinstance(a, str) == isinstance(b, str)


def candidates(found: dict[str, dict], asked: list[str] | None, funds: list[str]) -> tuple[list[str], list[dict]]:
    """The series of the catalogue that the instance asks for, and those it asks for that the
    store does not hold. asked None: every series the store holds (a store that is not the real
    one has no list of its own). A source stands for all its series; of those that belong to one
    fund, only the funds of the universe."""
    if asked is None:
        return sorted(found), []
    names, missing = [], []
    for item in asked:
        if NAME_RE.match(item):
            if item in found:
                names.append(item)
            else:
                missing.append({"name": item, "reason": "the store holds no series of this name; ingest its source "
                                                        "and run `research build-curated`"})
            continue
        of_source = [n for n, e in sorted(found.items()) if e.get("source") == item
                     and (e.get("fund") is None or e.get("fund") in funds)]
        if of_source:
            names.extend(of_source)
        else:
            missing.append({"name": item, "reason": "the store holds no series from this source; ingest it and "
                                                    "run `research build-curated`"})
    return list(dict.fromkeys(names)), missing


def select(found: dict[str, dict], asked: list[str] | None, funds: list[str], cap, block: tuple | None) -> dict:
    """Which series a run is offered: {"offered": [...], "not_offered": [{"name", "reason"}]}.

    cap: the last day the run itself sees. block: (the finder's last day, the last day of the
    signal-test block), or None when no bars are held back. Days are 'YYYY-MM-DD' or day numbers,
    as the store has them."""
    names, missing = candidates(found, asked, funds)
    offered, refused = [], list(missing)
    for name in names:
        e = found[name]
        first, last = e.get("first_day"), e.get("last_day")
        if first is None or last is None or not _same_kind(first, cap):
            refused.append({"name": name, "reason": "its catalogue entry has no usable first and last day"})
        elif block is None:
            if first > cap:
                refused.append({"name": name, "reason": f"it begins on {first}, after this store's cap"})
            else:
                offered.append(shown(name, e))
        elif first > block[0]:
            refused.append({"name": name, "reason": f"it begins on {first}, after the last day a finder sees "
                                                    f"({block[0]}): it does not cover the signal-test block and "
                                                    "leaves nothing to search in"})
        elif last < _before(block[1], SLACK["days" if isinstance(last, str) else "day_numbers"]):
            refused.append({"name": name, "reason": f"it ends on {last}, before the signal-test block ends "
                                                    f"({block[1]}): refresh its source and rebuild the curated zone"})
        else:
            offered.append(shown(name, e))
    return {"offered": offered, "not_offered": refused}


def names_in_store(inst, storage, store: str) -> list[str] | None:
    """For code that rebuilds a run's data outside a run (the evaluation): every series a run of
    this instance in this store could have been offered, whatever block it had."""
    from .curated import load_index
    from .workingcopy import STORE_ROOTS

    found = catalogue(load_index(storage, STORE_ROOTS[store]))
    asked = all_wanted(inst) if store == "curated" else None
    return candidates(found, asked, inst.all_tickers)[0]

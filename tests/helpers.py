"""Shared test helpers: build a synthetic lake end to end through the fake transport."""
from __future__ import annotations

from datetime import date

from engine.cache import Cache
from engine.curated import build_curated
from engine.ingest.funds import ingest_funds
from engine.ingest.market_days import ingest_market_days
from engine.ingest.massive import MassiveClient
from engine.storage import LocalStorage
from tests.fakes import FakeMassive

TODAY = date(2022, 3, 1)
FUNDS = ["AAA", "BBB", "CCC"]


def populate(inst, root, fake=None, funds=FUNDS, start=date(2020, 1, 1), end=date(2021, 12, 31),
             market=(date(2021, 12, 20), date(2022, 1, 21))):
    fake = fake or FakeMassive()
    storage = LocalStorage(root)
    cache = Cache(inst)
    client = MassiveClient("test-key-not-real", fake, sleep=lambda s: None)
    ingest_funds(client, storage, cache, funds, start, end, today=TODAY)
    if market:
        ingest_market_days(client, storage, cache, market[0], market[1], today=TODAY)
    build_curated(storage)
    return storage

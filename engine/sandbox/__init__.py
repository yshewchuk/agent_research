"""The sandbox-side package: the shared data interface, the `ta` indicator library and the
entry point of the process that runs submitted code.

This package is copied on its own into the runner's runtime (`research setup-runner`), so it
must stay self-contained: it imports only the standard library, numpy and pandas, and
only itself by relative import. Nothing here touches storage, credentials or the ledger.
"""
from . import ta
from .market import FIELDS, DataView, MarketData, build_market, market_from_columns

__all__ = ["FIELDS", "DataView", "MarketData", "build_market", "market_from_columns", "ta"]

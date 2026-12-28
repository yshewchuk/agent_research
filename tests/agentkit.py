"""Shared helpers for the agent tests: a synthetic calibration instance, and the stub that
stands in for the `claude` executable."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from engine.agents import agent_tool_names
from engine.config import Instance
from engine.instance import init_instance
from tests import agent_stub
from tests.stores import set_config, write_store
from tests.synth import FIRST_DAY_NUMBER, bars_frame, dividends_frame, splits_frame

FINDER_TOOLS = agent_tool_names("finder")
MODEL = "stub-model-1"


def ledger_rows(listing: dict, group: str = "signals") -> dict[str, dict]:
    """The rows of one group in search_ledger's list, each under its id, by the names of its columns."""
    columns, rows = listing[group]["columns"], listing[group]["rows"]
    if group == "signals":                                   # listed under the kinds of outcome they predict
        rows = [row for of_a_kind in rows.values() for row in of_a_kind]
    assert all(len(row) == len(columns) for row in rows)
    return {row[0]: dict(zip(columns, row)) for row in rows}


def planted_market(n: int = 420, seed: int = 11):
    """Three made-up funds with two relationships planted in them. AAA and BBB follow one common
    path and differ by a spread that keeps returning to zero, so a stretched ratio between them
    predicts their relative return. CCC is unrelated to both, and its volatility moves slowly
    between calm and wild, so its recent volatility predicts its later volatility.
    Returns (bars, splits, dividends)."""
    rng = np.random.default_rng(seed)
    common = np.cumsum(rng.normal(0.0, 0.01, n))
    spread, log_vol = np.zeros(n), np.zeros(n)
    for i in range(1, n):
        spread[i] = 0.9 * spread[i - 1] + rng.normal(0.0, 0.012)
        log_vol[i] = 0.97 * log_vol[i - 1] + rng.normal(0.0, 0.2)
    closes = {"AAA": 40.0 * np.exp(common + spread / 2), "BBB": 25.0 * np.exp(common - spread / 2),
              "CCC": 60.0 * np.exp(np.cumsum(rng.normal(0.0, 1.0, n) * 0.01 * np.exp(log_vol)))}
    return bars_frame(closes, calendar=False), splits_frame(), dividends_frame()


def make_instance(folder: Path, store: str = "disguised", n: int = 420, cap_bars: int = 400, seed: int = 11) -> Instance:
    """A calibration instance holding one day-numbered store of `n` bars, capped after `cap_bars`."""
    inst = Instance(init_instance(folder, "calibration"))
    bars, splits, dividends = planted_market(n, seed)
    write_store(inst, store, bars, splits, dividends, cap=FIRST_DAY_NUMBER + cap_bars - 1,
                mapping={"SPY": "AAA", "QQQ": "BBB", "BIL": "CCC"})
    set_config(inst, "research", bootstrap_samples=100)
    return inst


def use_stub(inst: Instance, folder: Path, scenario: dict, work_dir: Path, **agents) -> Path:
    """Point the instance's agent settings at the stub, with its own folder for working
    directories, and set a model. Returns the stub's folder."""
    stub = agent_stub.install(folder, scenario)
    set_config(inst, "agents", command=str(stub), work_dir=str(work_dir), **agents)
    budgets = inst.load_config("budgets")
    budgets["models"]["signal_finder"] = MODEL
    set_config(inst, "budgets", **budgets)
    return folder


def set_budget(inst: Instance, **per_run) -> None:
    budgets = inst.load_config("budgets")
    budgets["per_run"].update(per_run)
    set_config(inst, "budgets", **budgets)


def holding(folder: Path, text: str) -> list[str]:
    """Every file below `folder` that has `text` in it."""
    return sorted(str(f.relative_to(folder)) for f in folder.rglob("*") if f.is_file() and text.encode() in f.read_bytes())

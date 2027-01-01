"""Is the measurement of a ranking of single stocks right? On made-up stocks alone, in parts of about a minute:

    uv run python -m tests.study_stock_ranking planted|movement|vanish|own_past|size
    uv run python -m tests.study_stock_ranking none SEED

`planted`: an order that holds. `none`: scores that know nothing, each test written as a line, so parts with other
seeds add up. `movement`: stocks that differ only in how far they move with a rising market. `vanish`: stocks that
disappear. `own_past`: how much of a stock's own past level is left in the outcomes that take it out. `size`: ten
years of 1,500 members out of 3,000 stocks, time and memory. `select` and `score` run in the sandbox, except in
`none` and `own_past`, which measure many scores on the same stocks.
"""
import json
import multiprocessing
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from engine import stock_ranking as ranking
from engine.curated import load_index_document
from engine.lookahead import test_bands
from engine.runner import Runner, RunnerConfig
from engine.storage import LocalStorage
from tests.stock_panels import made_up, persistent, sessions
from tests.test_stock_ranking import VOLUME, measured, scored

MOVES = "def select(s): return s.close > 0\ndef score(s): return std(s.close_return, 60)"
FALLEN = "def select(s): return s.close > 0\ndef score(s): return 0 - s.close / lag(s.close, 20)"


def told(name, out):
    def short(x):
        return [short(v) for v in x] if isinstance(x, list) else None if x is None else float(f"{x:.3g}")

    plain = out.get("without_market")
    print(f"{name}: {short(out['rank_correlation'])} {short(out['rank_correlation_range_90'])}, fifths {short(out['fifths'])}, "
          f"best 30 {short(out['best']['30'])}" + (f"; without the market {short(plain['rank_correlation'])} "
          f"{short(plain['rank_correlation_range_90'])}, best 30 {short(plain['best_30'])}" if plain else ""), flush=True)


def run(storage, days, code):
    runner = Runner(RunnerConfig(storage.root.parent / "jobs"))
    return ranking.compute_scores(storage, load_index_document(storage)[1], runner, "study", days.astype(np.int64), code, test_bands())[0]


def planted(storage):
    days = sessions(8)
    for edge in (0.0005, 0.0001):
        made_up(storage(edge), days, 400, 3, edge=edge, spread=0.3)
        for outcome, out in measured(storage(edge), run(storage(edge), days, VOLUME), ["return_5", "return_20", "volume_10"]).items():
            told(f"edge {edge}, {outcome}", out)


def movement(storage):
    days = sessions(8)
    made_up(storage("m"), days, 400, 5, spread=0.5, drift=0.0008, alike=True)
    for outcome, out in measured(storage("m"), run(storage("m"), days, MOVES), ["return_5", "return_20", "return_60"]).items():
        told(outcome, out)
        print("  best fifth and the rest:", out["best_fifth_and_rest"])


def vanish(storage):
    days = sessions(8)
    truth = made_up(storage("v"), days, 600, 9, vanish=0.0006, fall=0.6)
    print(f"{(truth['last'] < len(days)).sum()} of 600 stocks vanish")
    scores = run(storage("v"), days, FALLEN)
    for loss in (0.30, 0.0):
        out = measured(storage("v"), scores, ["return_20"], vanished_loss=loss)["return_20"]
        told(f"a further loss of {loss:.0%}", out)
        print("  took part:", out["took_part"])


def none(storage, seed):
    """Scores that stay, or move slowly or fast, on stocks that differ in how they move with the market."""
    days, rng = sessions(6), np.random.default_rng(1000 + seed)
    truth = made_up(storage("n"), days, 200, seed, spread=0.4, drift=0.0003)
    shape = len(days), 200
    spells = persistent(rng, (len(days), 1), 0.98)[:, 0] > 0.3
    for start in range(3):
        for kept in (0.0, 0.95, 0.995, 1.0):
            x = scored(storage("n"), days, truth, persistent(rng, shape, kept))
            for when in (None, spells.astype(float)):
                for outcome, out in measured(storage("n"), x, ["return_3", "return_20", "return_60", "volatility_20", "volume_20"], when).items():
                    for what, r in (("plain", out), ("without_market", out.get("without_market"))):
                        if r and r["rank_correlation_range_90"]:
                            low, high = r["rank_correlation_range_90"]
                            print(json.dumps({"outcome": outcome, "kept": kept, "when": when is not None, "what": what,
                                              "above": low > 0, "below": high < 0}), flush=True)


def own_past(storage):
    days = sessions(5)
    truth = made_up(storage("o"), days, 500, 1)
    rows = truth["rows"]
    daily = {"volatility": pd.DataFrame(np.nan_to_num(rows["close_return"])), "volume": pd.DataFrame(rows["volume"]),
             "range": pd.DataFrame(np.log(rows["high"] / rows["low"]))}
    for kind, outcome in (("volatility", "volatility"), ("range", "volatility"), ("volume", "volume")):
        for n in (1, 3, 10, 40, 120, 250):
            if kind == "volatility" and n == 1:
                continue
            past = daily[kind].rolling(n)
            x = scored(storage("o"), days, truth, (past.std() if kind == "volatility" else past.mean()).to_numpy())
            out = measured(storage("o"), x, [f"{outcome}_{h}" for h in (5, 20, 60)])
            print(f"own {kind} over {n}:", [round(o["rank_correlation"], 4) for o in out.values()], flush=True)


def make_ten_years(root):
    members = {y: np.isin(np.arange(3000), (np.arange(1500) + 375 * i) % 3000) for i, y in enumerate(range(2007, 2017))}
    made_up(LocalStorage(root), sessions(10, 2007), 3000, 2, edge=0.0002, spread=0.3, vanish=0.0001, fall=0.5, members=members)


def size(storage):
    """The stocks are made in a process of their own, which does not count."""
    place = storage("s").root
    making = multiprocessing.get_context("spawn").Process(target=make_ten_years, args=(place,))
    making.start()
    making.join()
    subprocess.run([sys.executable, "-m", "tests.study_stock_ranking", "measure_ten_years", str(place)], check=True)


def measure_ten_years(storage, place):
    storage, days = LocalStorage(place), sessions(10, 2007)
    start = time.monotonic()
    scores = run(storage, days, VOLUME)
    print(f"{len(days)} days, select and score: {time.monotonic() - start:.1f} s, {scores.values.nbytes / 2 ** 20:.0f} MiB of scores", flush=True)
    for outcomes in (["return_10"], ["volatility_10"], ["return_5", "return_20", "volatility_20", "volume_20"]):
        start = time.monotonic()
        measured(storage, scores, outcomes)
        peaks = [resource.getrusage(w).ru_maxrss // 1024 for w in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
        print(f"{', '.join(outcomes)}: {time.monotonic() - start:.1f} s, high water so far {peaks} MiB in parent and child", flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        PARTS = {f.__name__: f for f in (planted, movement, vanish, none, own_past, size, measure_ten_years)}
        PARTS[sys.argv[1]](lambda name: LocalStorage(Path(tmp) / str(name)), *(int(a) if a.isdigit() else a for a in sys.argv[2:]))

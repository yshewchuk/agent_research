"""The baseline forecast in `explore` and `chart` (`study.baseline`), and partial correlation's
uncertainty range and per-period stability in `test_signal`: exact agreement with registration,
no look-ahead (also where the finder's data ends), and zero leakage from held-back bars."""
from __future__ import annotations

import json
import math
from datetime import date

import numpy as np
import pandas as pd
import pytest

from engine import groups, measure, outcomes, tools
from engine.config import Instance
from engine.instance import init_instance
from engine.intraday_market import Fund, make_market, write_market
from engine.ledger import Ledger
from engine.lookahead import choose_cutoffs, registration_bands, same_bars, session_cutoffs, test_bands
from engine.runner import JobData, Limits, Runner, RunnerConfig
from engine.runs import end_run, open_run, start_run
from engine.sandbox import later, lockdown, study
from engine.storage import open_storage
from tests import study_luck as luck
from tests import study_yardstick as sy
from tests.stores import set_config, write_store
from tests.synth import FIRST_DAY_NUMBER, bars_frame, dividends_frame, splits_frame

needs_sandbox = pytest.mark.skipif(not lockdown.support()["ok"], reason="runner isolation is not available here")


def _gappy(m, seed=7):
    rng = np.random.default_rng(seed)
    for a in m.arrays.values():
        a[rng.random(len(m)) < 0.04, 1] = np.nan
    m.arrays["volume"][30:35, 0] = 0.0
    return m


DAILY = _gappy(luck.market(np.random.default_rng(11), 360, funds=6, late=(0.35,)))
FIVE = _gappy(luck.market(np.random.default_rng(12), funds=3, sessions=55))
MARKETS = {"1d": DAILY, "5m": FIVE}


def _menu_docs(interval: str):
    for kind in outcomes.outcome_menu(20, interval)["kinds"]:
        name = kind["kind"]
        if name == outcomes.GROUP_KIND:
            continue
        pair = {"symbol_b": "BBB"} if name == "forward_relative_return" else {}
        for window in kind.get("windows", [None]):
            horizons = ((1, 2, 5, 20) if interval == "1d" else (2, 3, 12, 78)) if window in (None, "bars") else (None,)
            for h in horizons:
                yield {"kind": name, "symbol": "AAA", **pair, **({"window": window} if window else {}),
                       **({"horizon": h} if h else {})}


# ---------- 1. exact agreement: study.baseline vs registration ----------

@pytest.mark.parametrize("interval", ["1d", "5m"])
def test_study_baseline_agrees_with_registration_for_every_outcome_in_the_menu(interval):
    m, seen = MARKETS[interval], set()
    for doc in _menu_docs(interval):
        for fund in m.symbols[:3]:
            d = {**doc, "symbol": fund, **({"symbol_b": "BBB" if fund != "BBB" else "AAA"} if "symbol_b" in doc else {})}
            spec = outcomes.parse_outcome(d, m.symbols, 78, interval)
            theirs = outcomes.baseline_values(m, spec)
            ours = study.baseline(m.view(), d)
            assert isinstance(ours, pd.Series) and ours.index.equals(m.view().days)
            theirs = np.where(np.isfinite(theirs), theirs, np.nan)
            assert np.array_equal(ours.to_numpy(), theirs, equal_nan=True), d
            seen.add(d["kind"])
    assert seen == set(outcomes.OUTCOME_KINDS) == set(later.KINDS)


def test_study_baseline_matches_registration_for_quick_entry_placement_delay_and_claims():
    m = FIVE
    for doc in ({"window": "bars", "horizon": 1}, {"window": "bars", "horizon": 6},
                {"window": "to_close"}, {"window": "overnight"}):
        d = {"kind": "forward_relative_return", "symbol": "AAA", "symbol_b": "BBB", "entry": "next_open", **doc}
        theirs = outcomes.baseline_values(m, outcomes.parse_outcome(d, m.symbols, 78, "5m"))
        ours = study.baseline(m.view(), d)
        assert np.array_equal(ours.to_numpy(), theirs, equal_nan=True) and ours.notna().any()
    # custom placement_bars is followed by both
    custom = type(m)(m.keys, m.calendar, m.symbols, m.arrays, m.store_kind, clock=m.clock, placement_bars=3)
    for d in ({"kind": "forward_return", "symbol": "AAA", "window": "to_close"},
              {"kind": "forward_return", "symbol": "AAA", "window": "bars", "horizon": 8}):
        theirs = outcomes.baseline_values(custom, outcomes.parse_outcome(d, custom.symbols, 78, "5m", placement_bars=3))
        assert np.array_equal(study.baseline(custom.view(), d).to_numpy(), theirs, equal_nan=True)
    # claim is ignored, as in study.outcome
    ret = {"kind": "forward_return", "symbol": "AAA", "horizon": 5}
    assert study.baseline(DAILY.view(), {**ret, "claim": "payoff"}).equals(study.baseline(DAILY.view(), ret))


def test_study_baseline_handles_groups_and_multiple_outcomes():
    unsorted = list(reversed(DAILY.symbols[:5]))
    doc = {"kind": outcomes.GROUP_KIND, "symbols": unsorted, "horizon": 5}
    spec = outcomes.parse_outcome(doc, DAILY.symbols, 20)
    theirs = groups.group_baselines(DAILY, spec)
    ours = study.baseline(DAILY.view(), doc)
    assert set(ours) == {"trailing_return", "trailing_volatility"} == set(theirs)
    for name, frame in ours.items():
        assert isinstance(frame, pd.DataFrame) and frame.index.equals(DAILY.view().days)
        assert list(frame.columns) == list(spec.symbols)
        assert np.array_equal(frame.to_numpy(), theirs[name], equal_nan=True)
    # multiple single-fund outcomes return a DataFrame whose columns match individual calls
    multi = study.baseline(DAILY.view(), {"kind": "forward_volatility", "symbol": ["AAA", "BBB"], "horizon": [1, 5]})
    assert isinstance(multi, pd.DataFrame) and list(multi.columns) == ["AAA h1", "AAA h5", "BBB h1", "BBB h5"]
    for s in ("AAA", "BBB"):
        for h in (1, 5):
            one = study.baseline(DAILY.view(), {"kind": "forward_volatility", "symbol": s, "horizon": h})
            assert np.array_equal(multi[f"{s} h{h}"].to_numpy(), one.to_numpy(), equal_nan=True)


def test_study_baseline_validation_and_error_messages():
    d, d5 = DAILY.view(), FIVE.view()
    for call, match in [
        (lambda: study.baseline(d, d.series("AAA")), "outcome object from the menu"),
        (lambda: study.baseline(d, "forward_volatility"), "outcome object from the menu"),
        (lambda: study.baseline(d, []), "outcome object from the menu"),
        (lambda: study.baseline(d, {"kind": "unknown", "symbol": "AAA", "horizon": 5}), "kind must be one of"),
        (lambda: study.baseline(d5, {"kind": outcomes.GROUP_KIND, "symbols": d5.symbols, "horizon": 5}), "daily bars only"),
        (lambda: study.baseline(d, [{"kind": outcomes.GROUP_KIND, "symbols": d.symbols[:5], "horizon": 5}]),
         "on its own"),
        (lambda: study.baseline(d, {"kind": [outcomes.GROUP_KIND, "forward_return"], "symbol": "AAA", "horizon": 5}),
         "on its own"),
        (lambda: study.baseline(d, {"kind": outcomes.GROUP_KIND, "symbols": d.symbols[:3], "horizon": 5}), "5 to 30 funds"),
        (lambda: study.baseline(d, {"kind": outcomes.GROUP_KIND, "symbols": ["AAA"] * 5, "horizon": 5}), "more than once"),
        (lambda: study.baseline(d, {"kind": outcomes.GROUP_KIND, "symbols": [*d.symbols[:4], "ZZZ"], "horizon": 5}),
         "not in data.symbols"),
        (lambda: study.baseline(d, {"kind": outcomes.GROUP_KIND, "symbols": d.symbols[:5], "horizon": 5, "claim": "payoff"}),
         "claim must be order"),
        (lambda: study.baseline(d5, {"kind": "forward_volume", "symbol": "AAA", "window": "overnight"}), "no overnight"),
    ]:
        with pytest.raises((TypeError, ValueError)) as exc:
            call()
        assert match in str(exc.value) and "A correct call: study.baseline(data, outcome)" in str(exc.value)


# ---------- 2. no look-ahead (also through the real sandbox and at the finder cap) ----------

def _daily_job(bars: int = 240, seed: int = 3) -> JobData:
    m, _ = sy.market(np.random.default_rng(seed), bars, sy.SPEEDS["two speeds"], planted=0.2)
    extra = sy.market(np.random.default_rng(seed + 1), bars, sy.SPEEDS["one speed"], planted=0.0)[0]
    closes = {"AAA": m.column("AAA", "close"), "BBB": extra.column("AAA", "close")}
    vols = {"AAA": m.column("AAA", "volume"), "BBB": extra.column("AAA", "volume")}
    for i in range(3, 7):
        fm, _ = sy.market(np.random.default_rng(seed + i), bars, sy.SPEEDS["one speed"])
        closes[f"F{i}"] = fm.column("AAA", "close")
        vols[f"F{i}"] = fm.column("AAA", "volume")
    return JobData.from_frames(bars_frame(closes, calendar=False, volumes=vols), splits_frame(), dividends_frame(), "disguised")


@needs_sandbox
def test_study_baseline_passes_lookahead_cutoffs_in_sandbox_daily(tmp_path):
    """Run the engine's own registration cut-offs on real truncated JobData in the sandbox for
    every daily outcome kind (returns, pair, volatility, downside volatility, volume, and group)."""
    runner = Runner(RunnerConfig(jobs_dir=tmp_path / "jobs", limits=Limits(wall_seconds=30)))
    data = _daily_job(220)
    m = data.market()
    cuts = choose_cutoffs(len(m), seed=19, edges=registration_bands(6))
    code = (
        "def chart(data):\n"
        "    g = study.baseline(data, {'kind': 'forward_group_return', 'symbols': data.symbols[:5], 'horizon': 5})\n"
        "    return {\n"
        "        'ret': study.baseline(data, {'kind': 'forward_return', 'symbol': 'AAA', 'horizon': 5}),\n"
        "        'rel': study.baseline(data, {'kind': 'forward_relative_return', 'symbol': 'AAA', 'symbol_b': 'BBB', 'horizon': 5}),\n"
        "        'vol': study.baseline(data, {'kind': 'forward_volatility', 'symbol': 'AAA', 'horizon': 5}),\n"
        "        'dvol': study.baseline(data, {'kind': 'forward_downside_volatility', 'symbol': 'AAA', 'horizon': 5}),\n"
        "        'vlm': study.baseline(data, {'kind': 'forward_volume', 'symbol': 'AAA', 'horizon': 5}),\n"
        "        'gvol': g['trailing_volatility']['AAA'],\n"
        "    }\n"
    )
    full = runner.run("chart", code, data)
    assert full.ok, full.error
    repeat = runner.run("chart", code, data)
    assert repeat.ok
    for k in full.arrays:
        assert same_bars(full.arrays[k], repeat.arrays[k]).all()
    for cut in cuts:
        short = runner.run("chart", code, data.truncated(int(m.keys[cut])))
        assert short.ok, (cut, short.error)
        for k in full.arrays:
            assert same_bars(full.arrays[k][:cut + 1], short.arrays[k]).all(), (k, cut)


@needs_sandbox
def test_study_baseline_passes_lookahead_cutoffs_in_sandbox_five_minute(tmp_path):
    """Run mid-session and session-close look-ahead cut-offs on five-minute bars in the sandbox."""
    from engine import intraday

    runner = Runner(RunnerConfig(jobs_dir=tmp_path / "jobs", limits=Limits(wall_seconds=30)))
    funds = {"AAA": Fund(planted=0.3), "BBB": Fund(missing=0.15, start=30.0, volume=3000.0)}
    bars, _daily, splits, dividends = make_market(funds, date(2019, 10, 1), date(2019, 11, 22), seed=4)
    data = intraday.job_data(bars, splits, dividends)
    m = data.market()
    cuts = session_cutoffs(choose_cutoffs(len(m), seed=23, edges=test_bands(3)),
                           m.clock["since_open"], m.clock["to_close"])
    assert any(m.clock["to_close"][c] == 0 for c in cuts) and any(m.clock["to_close"][c] > 0 for c in cuts)
    code = (
        "def chart(data):\n"
        "    return {\n"
        "        'ret_hand': study.baseline(data, {'kind': 'forward_return', 'symbol': 'AAA', 'window': 'to_close'}),\n"
        "        'ret_fast': study.baseline(data, {'kind': 'forward_return', 'symbol': 'AAA', 'window': 'bars', 'horizon': 1, 'entry': 'next_open'}),\n"
        "        'rel': study.baseline(data, {'kind': 'forward_relative_return', 'symbol': 'AAA', 'symbol_b': 'BBB', 'window': 'overnight'}),\n"
        "        'vol': study.baseline(data, {'kind': 'forward_volatility', 'symbol': 'AAA', 'window': 'bars', 'horizon': 12}),\n"
        "        'dvol': study.baseline(data, {'kind': 'forward_downside_volatility', 'symbol': 'AAA', 'window': 'to_close'}),\n"
        "        'vlm': study.baseline(data, {'kind': 'forward_volume', 'symbol': 'BBB', 'window': 'to_close'}),\n"
        "    }\n"
    )
    full = runner.run("chart", code, data)
    assert full.ok, full.error
    for cut in cuts:
        short = runner.run("chart", code, data.truncated(int(m.keys[cut])))
        assert short.ok, (cut, short.error)
        for k in full.arrays:
            assert same_bars(full.arrays[k][:cut + 1], short.arrays[k]).all(), (k, cut)


# ---------- 3. end-to-end daily + unseen isolation + candidate partial reply ----------

def _make_daily_instance(folder, *, tail_seed: int = 100) -> Instance:
    """Six-fund disguised store (1,000 bars, last 250 held back from finders).
    `AAA` has volatility persistence plus a planted predictor `PLT` (its own close moves) and
    `BBB` has volume persistence plus a planted signal. Mutating `tail_seed` alters ONLY bars
    after the finder's cap (bars 750..999)."""
    n_finder, n_held = 750, 250
    n = n_finder + n_held
    rng = np.random.default_rng(31)
    rng_tail = np.random.default_rng(tail_seed)

    def split_norm():
        return np.concatenate([rng.normal(size=n_finder), rng_tail.normal(size=n_held)])

    # planted predictor observed at bar t: raises AAA's volatility over bars t+1..t+5
    cue = split_norm()
    s_fast = np.zeros(n)
    s_slow = np.zeros(n)
    z1, z2 = split_norm(), split_norm()
    for t in range(1, n):
        s_fast[t] = 0.85 * s_fast[t - 1] + 0.25 * z1[t]
        s_slow[t] = 0.99 * s_slow[t - 1] + 0.08 * z2[t]
    shock = split_norm()
    scale = 0.01 * np.exp(0.8 * (s_fast + s_slow) + 0.45 * np.r_[0.0, cue[:-1]])
    ret_a = scale * shock
    close_a = 50.0 * np.exp(np.cumsum(ret_a))
    vol_a = 1e6 * np.exp(0.8 * (s_fast + s_slow) + 0.45 * np.r_[0.0, cue[:-1]] + 0.2 * split_norm())
    # apply two realistic 2-for-1 splits to raw prices & volumes (one in finder bars, one in held-back bars)
    for split_bar in (120, n_finder + 20):
        close_a[split_bar:] /= 2.0
        vol_a[split_bar:] *= 2.0
    # encode cue in PLT's daily return so a finder signal can read it cleanly without look-ahead
    close_plt = 40.0 * np.exp(np.cumsum(0.01 * cue))
    closes = {"AAA": close_a, "PLT": close_plt}
    vols = {"AAA": vol_a, "PLT": 1e6 * np.exp(0.2 * split_norm())}
    for name in ("BBB", "CCC", "DDD", "EEE"):
        closes[name] = 30.0 * np.exp(np.cumsum(0.01 * split_norm()))
        vols[name] = 1e6 * np.exp(0.3 * split_norm())
    bars = bars_frame(closes, calendar=False, volumes=vols)
    inst = Instance(init_instance(folder, "calibration"))
    cap = FIRST_DAY_NUMBER + n - 1
    mapping = {f"R{i}": name for i, name in enumerate(sorted(closes), 1)}
    splits = splits_frame([("AAA", FIRST_DAY_NUMBER + 120, 1.0, 2.0), ("AAA", FIRST_DAY_NUMBER + n_finder + 20, 1.0, 2.0)])
    dividends = dividends_frame([("AAA", FIRST_DAY_NUMBER + 200, 0.5), ("AAA", FIRST_DAY_NUMBER + n_finder + 40, 0.5)])
    write_store(inst, "disguised", bars, splits, dividends, cap=cap, mapping=mapping,
                finder_unseen_bars=n_held, min_independent_windows=20)
    set_config(inst, "universe", tradeable=list(mapping), non_traded=[], benchmark_fund="R1")
    set_config(inst, "research", bootstrap_samples=200, lookahead_bands=2, lookahead_bands_at_registration=2)
    return inst


def _numbers(obj) -> set[float]:
    if isinstance(obj, dict):
        return set().union(*(_numbers(v) for v in obj.values())) if obj else set()
    if isinstance(obj, list):
        return set().union(*(_numbers(v) for v in obj)) if obj else set()
    if isinstance(obj, float) and math.isfinite(obj) and obj != int(obj):
        return {obj}
    return set()


@needs_sandbox
def test_explore_test_signal_and_registration_agree_and_never_leak_held_back_daily(tmp_path):
    inst = _make_daily_instance(tmp_path / "inst_a", tail_seed=100)
    inst_alt = _make_daily_instance(tmp_path / "inst_b", tail_seed=999)
    rid = start_run(inst, open_storage(inst), "finder", "disguised")["id"]
    rid_alt = start_run(inst_alt, open_storage(inst_alt), "finder", "disguised")["id"]
    try:
        ctx = open_run(inst, rid)
        # where the finder's data ends: study.baseline on finder bars == baseline_values on longer history[:n]
        longer = ctx.unseen_data().market()
        n = len(ctx.market)
        for doc in ({"kind": "forward_volatility", "symbol": "AAA", "horizon": 5},
                    {"kind": "forward_downside_volatility", "symbol": "AAA", "horizon": 5},
                    {"kind": "forward_volume", "symbol": "AAA", "horizon": 5},
                    {"kind": "forward_return", "symbol": "AAA", "horizon": 5},
                    {"kind": "forward_relative_return", "symbol": "AAA", "symbol_b": "BBB", "horizon": 5}):
            spec = outcomes.parse_outcome(doc, longer.symbols, 20)
            full_base = outcomes.baseline_values(longer, spec)
            finder_base = study.baseline(ctx.market.view(), doc).to_numpy()
            assert same_bars(full_base[:n], finder_base).all(), doc
        group_doc = {"kind": outcomes.GROUP_KIND, "symbols": ["AAA", "BBB", "CCC", "DDD", "EEE"], "horizon": 5}
        g_spec = outcomes.parse_outcome(group_doc, longer.symbols, 20)
        g_full = groups.group_baselines(longer, g_spec)
        g_finder = study.baseline(ctx.market.view(), group_doc)
        for k in ("trailing_return", "trailing_volatility"):
            assert same_bars(g_full[k][:n], g_finder[k].to_numpy()).all(), k

        # 1) Planted volatility signal: explore (using study.baseline) agrees exactly with test_signal & registration
        vol_out = {"kind": "forward_volatility", "symbol": "AAA", "horizon": 1}
        sig_planted = "def signal(data):\n    return ta.log_return(data.series('PLT'), 1)\n"
        explore_code = (
            "def explore(data):\n"
            f"    o = {vol_out!r}\n"
            "    s = ta.log_return(data.series('PLT'), 1)\n"
            "    y = study.outcome(data, o)\n"
            "    b = study.baseline(data, o)\n"
            "    ok = s.notna() & y.notna() & b.notna()\n"
            "    rx, ry, rb = s[ok].rank(), y[ok].rank(), b[ok].rank()\n"
            "    rxy, rxb, ryb = rx.corr(ry), rx.corr(rb), ry.corr(rb)\n"
            "    part = (rxy - rxb * ryb) / math.sqrt((1 - rxb ** 2) * (1 - ryb ** 2))\n"
            "    return {'bars': int(ok.sum()), 'base_rho': float(ryb), 'partial': float(part), 'last_base': float(b.iloc[-1])}\n"
        )
        exp = tools.explore(inst, rid, {"code": explore_code})
        assert exp["status"] == "ok" and exp["trials"] == 1, exp
        exp_vals = dict(zip(exp["result"]["table"]["index"], (r[0] for r in exp["result"]["table"]["rows"])))
        tested = tools.test_signal(inst, rid, {"code": sig_planted, "outcome": vol_out})
        assert tested["status"] == "ok" and tested["trials"] == 1, tested
        m = tested["result"]["measurements"]
        assert exp_vals["bars"] == m["baseline"]["usable_bars"]
        assert exp_vals["base_rho"] == pytest.approx(m["baseline"]["rank_correlation"], rel=1e-12)
        assert exp_vals["partial"] == pytest.approx(m["baseline"]["partial_rank_correlation"], rel=1e-12)
        assert m["baseline"]["partial_rank_correlation"] > 0.15
        assert m["baseline"]["partial_rank_correlation_range_90"][0] > 0.05
        assert m["stability"]["partial_periods_measured"] == 3
        assert m["stability"]["partial_periods_same_sign"] == 3
        assert all(p["partial_rank_correlation"] > 0.1 for p in m["stability"]["periods"])

        # chart with study.baseline works for single fund and for a group's DataFrame
        charted = tools.chart(inst, rid, {"code": f"def chart(data):\n    o = {vol_out!r}\n    return {{'y': study.outcome(data, o), 'b': study.baseline(data, o)}}\n"})
        assert charted["status"] == "ok" and charted["trials"] == 1, charted
        gcharted = tools.chart(inst, rid, {"code": f"def chart(data):\n    return study.baseline(data, {group_doc!r})['trailing_volatility']\n"})
        assert gcharted["status"] == "ok" and gcharted["trials"] == 1, gcharted

        # 1b) explore vs test_signal agreement on volume, downside volatility, return, and relative return too
        for doc in ({"kind": "forward_volume", "symbol": "AAA", "horizon": 5},
                    {"kind": "forward_downside_volatility", "symbol": "AAA", "horizon": 5},
                    {"kind": "forward_return", "symbol": "AAA", "horizon": 5},
                    {"kind": "forward_relative_return", "symbol": "AAA", "symbol_b": "BBB", "horizon": 5}):
            e_doc = tools.explore(inst, rid, {"code": explore_code.replace(repr(vol_out), repr(doc))})
            t_doc = tools.test_signal(inst, rid, {"code": sig_planted, "outcome": doc})
            assert e_doc["status"] == t_doc["status"] == "ok", (doc, e_doc, t_doc)
            ev = dict(zip(e_doc["result"]["table"]["index"], (r[0] for r in e_doc["result"]["table"]["rows"])))
            tm = t_doc["result"]["measurements"]
            assert ev["bars"] == tm["baseline"]["usable_bars"]
            assert ev["base_rho"] == pytest.approx(tm["baseline"]["rank_correlation"], rel=1e-12)
            assert ev["partial"] == pytest.approx(tm["baseline"]["partial_rank_correlation"], rel=1e-12)
            assert tm["baseline"]["partial_rank_correlation_range_90"] is not None

        # 2) Pure persistence restatement: plain correlation is high across all periods, partial range includes 0
        sig_restate = "def signal(data):\n    return ta.realized_vol(data.series('AAA'), 15)\n"
        restated = tools.test_signal(inst, rid, {"code": sig_restate, "outcome": {"kind": "forward_volatility", "symbol": "AAA", "horizon": 5}})
        assert restated["status"] == "ok", restated
        rm = restated["result"]["measurements"]
        assert rm["rank_correlation"] > 0.3 and rm["stability"]["periods_same_sign"] >= 2
        assert abs(rm["baseline"]["partial_rank_correlation"]) < 0.15
        lo, hi = rm["baseline"]["partial_rank_correlation_range_90"]
        assert lo < 0 < hi and lo < rm["baseline"]["partial_rank_correlation"] < hi

        # 3) Group signal: per-period partial_rank_correlation matches groups.remainder per period
        sig_group = "def signal(data):\n    return data.frame('volume', symbols=['AAA', 'BBB', 'CCC', 'DDD', 'EEE'])\n"
        gtest = tools.test_signal(inst, rid, {"code": sig_group, "outcome": group_doc})
        assert gtest["status"] == "ok", gtest
        gm = gtest["result"]["measurements"]
        assert gm["baseline"]["partial_rank_correlation_range_90"] is not None
        assert gm["stability"]["partial_periods_measured"] == 3
        assert all(p["partial_rank_correlation"] is not None for p in gm["stability"]["periods"])
        # verify group per-period partial against groups.remainder directly on each 250-bar block
        gv = np.column_stack([ctx.market.column(s, "volume") for s in g_spec.symbols])
        gy = groups.group_outcomes(ctx.market, g_spec)
        gb = groups.group_baselines(ctx.market, g_spec)
        every = np.isfinite(gv) & np.isfinite(gy)
        for b in gb.values():
            every &= np.isfinite(b)
        gx, gyy = np.where(every, gv, np.nan), np.where(every, gy, np.nan)
        for idx_p, row in enumerate(gm["stability"]["periods"]):
            sl = slice(idx_p * 250, (idx_p + 1) * 250)
            left_p = groups.remainder(gx[sl], gyy[sl], [b[sl] for b in gb.values()])
            assert row["partial_rank_correlation"] == pytest.approx(float(left_p.mean()), rel=1e-12)

        # 4) Register and verify zero leakage from held-back stretch (unseen)
        reg = tools.register_signal(inst, rid, {"trial_id": tested["trial_id"], "title": "Planted vol",
                                                "predicts": "AAA next-bar volatility", "reason": "made up"})
        assert reg["status"] == "ok", reg
        card = Ledger(inst.ledger_dir).read_signal(reg["result"]["signal_id"])
        unseen_m = card["unseen"]["measurements"]
        assert unseen_m["baseline"]["partial_rank_correlation_range_90"] is not None
        assert all("partial_rank_correlation" in p for p in unseen_m["stability"]["periods"])
        assert card["measurements"]["baseline"]["partial_rank_correlation"] == pytest.approx(exp_vals["partial"], rel=1e-12)
        own = card["unseen"]["judged"].pop("finder_result")              # on the finder's own bars, which it was told
        assert own == pytest.approx(card["measurements"]["baseline"]["partial_rank_correlation"], rel=1e-12)
        secret = _numbers(card["unseen"])
        assert len(secret) > 20
        ledger_list = tools.search_ledger(inst, rid)
        ledger_card = tools.search_ledger(inst, rid, {"id": reg["result"]["signal_id"]})
        for reply in (exp, tested, reg, ledger_list, ledger_card):
            text = json.dumps(reply)
            assert [x for x in secret if repr(x) in text] == []

        # 5) Mutating the held-back stretch changes ZERO bits of explore or test_signal
        exp_alt = tools.explore(inst_alt, rid_alt, {"code": explore_code})
        tested_alt = tools.test_signal(inst_alt, rid_alt, {"code": sig_planted, "outcome": vol_out})
        assert exp_alt["result"]["table"] == exp["result"]["table"]
        assert tested_alt["result"]["measurements"] == tested["result"]["measurements"]

        # 6) study.baseline is refused in signal() before any code runs (0 trials)
        refused = tools.test_signal(inst, rid, {"code": f"def signal(data):\n    return study.baseline(data, {vol_out!r})\n",
                                                "outcome": vol_out})
        assert refused["status"] == "rejected" and refused["rejection"]["check"] == "static" and refused["trials"] == 0
    finally:
        end_run(inst, rid)
        end_run(inst_alt, rid_alt)


# ---------- 4. end-to-end five-minute bars + signal-test isolation ----------

@needs_sandbox
def test_five_minute_explore_test_signal_registration_and_signal_test_isolation(tmp_path):
    blocks = {"discovery_start": "2019-01-01", "signal_test_start": "2020-01-01", "strategy_test_start": "2021-01-01"}
    inst = Instance(init_instance(tmp_path / "intraday_inst", "research"))
    funds = {"PLT": Fund(planted=0.45), "THN": Fund(missing=0.15, start=25.0, volume=2500.0)}
    bars, daily, splits, dividends = make_market(funds, date(2018, 12, 1), date(2020, 6, 30), seed=5)
    # trim blocks to fit the 18-month synthetic market cleanly
    blocks = {"discovery_start": "2019-01-01", "signal_test_start": "2020-01-01", "strategy_test_start": "2020-07-01"}
    write_market(inst, bars, daily, splits, dividends, blocks=blocks, cap_date="2019-12-31")
    set_config(inst, "research", bootstrap_samples=100, finder_unseen_bars=0, lookahead_bands=1,
               lookahead_bands_at_registration=1)
    rid = start_run(inst, open_storage(inst), "finder", "intraday")["id"]
    try:
        ctx = open_run(inst, rid)
        longer = ctx.unseen_data().market()
        n = len(ctx.market)
        for doc in ({"kind": "forward_return", "symbol": "PLT", "window": "to_close"},
                    {"kind": "forward_volatility", "symbol": "PLT", "window": "bars", "horizon": 12},
                    {"kind": "forward_volume", "symbol": "THN", "window": "to_close"}):
            spec = outcomes.parse_outcome(doc, longer.symbols, 78, "5m")
            assert same_bars(outcomes.baseline_values(longer, spec)[:n],
                             study.baseline(ctx.market.view(), doc).to_numpy()).all(), doc

        vol_doc = {"kind": "forward_volatility", "symbol": "PLT", "window": "to_close"}
        sig_code = "def signal(data):\n    return ta.log_return(data.series('PLT'), 1).abs().rolling(6).mean()\n"
        exp_code = (
            "def explore(data):\n"
            f"    o = {vol_doc!r}\n"
            "    s = ta.log_return(data.series('PLT'), 1).abs().rolling(6).mean()\n"
            "    y, b = study.outcome(data, o), study.baseline(data, o)\n"
            "    ok = s.notna() & y.notna() & b.notna()\n"
            "    rx, ry, rb = s[ok].rank(), y[ok].rank(), b[ok].rank()\n"
            "    rxy, rxb, ryb = rx.corr(ry), rx.corr(rb), ry.corr(rb)\n"
            "    part = (rxy - rxb * ryb) / math.sqrt((1 - rxb ** 2) * (1 - ryb ** 2))\n"
            "    return {'bars': int(ok.sum()), 'base_rho': float(ryb), 'partial': float(part)}\n"
        )
        exp = tools.explore(inst, rid, {"code": exp_code})
        assert exp["status"] == "ok", exp
        exp_vals = dict(zip(exp["result"]["table"]["index"], (r[0] for r in exp["result"]["table"]["rows"])))
        tested = tools.test_signal(inst, rid, {"code": sig_code, "outcome": vol_doc})
        assert tested["status"] == "ok", tested
        m = tested["result"]["measurements"]
        assert exp_vals["bars"] == m["baseline"]["usable_bars"]
        assert exp_vals["base_rho"] == pytest.approx(m["baseline"]["rank_correlation"], rel=1e-12)
        assert exp_vals["partial"] == pytest.approx(m["baseline"]["partial_rank_correlation"], rel=1e-12)
        assert m["baseline"]["partial_rank_correlation_range_90"] is not None
        assert len(m["baseline"]["partial_rank_correlation_range_90"]) == 2
        assert m["stability"]["periods"][0]["partial_rank_correlation"] == pytest.approx(
            m["baseline"]["partial_rank_correlation"], rel=1e-12)
        assert m["stability"]["partial_periods_measured"] == 1
        assert m["stability"]["partial_periods_same_sign"] == 1

        reg = tools.register_signal(inst, rid, {"trial_id": tested["trial_id"], "title": "5m vol",
                                                "predicts": "PLT to_close volatility", "reason": "made up"})
        assert reg["status"] == "ok", reg
        card = Ledger(inst.ledger_dir).read_signal(reg["result"]["signal_id"])
        unseen_m = card["unseen"]["measurements"]
        assert unseen_m["baseline"]["partial_rank_correlation_range_90"] is not None
        assert unseen_m["stability"]["periods"][0]["partial_rank_correlation"] is not None
        own = card["unseen"]["judged"].pop("finder_result")              # on the finder's own bars, which it was told
        assert own == pytest.approx(card["measurements"]["baseline"]["partial_rank_correlation"], rel=1e-12)
        secret = _numbers(card["unseen"])
        for reply in (exp, tested, reg, tools.search_ledger(inst, rid),
                      tools.search_ledger(inst, rid, {"id": reg["result"]["signal_id"]})):
            assert [x for x in secret if repr(x) in json.dumps(reply)] == []

        # list_universe describes study.baseline plainly on five-minute bars too
        uni = tools.list_universe(inst, rid)["result"]["interface"]["study"]
        assert "baseline(data, outcome)" in uni["functions"]
    finally:
        end_run(inst, rid)

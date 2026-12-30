"""Synthetic submissions for testing the evaluator. Only the owner sees the answers."""
from __future__ import annotations

import json
import os
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ..config import Instance
from ..curated import save_index, write_dataset
from ..evaluation import evaluate_strategy
from ..gates.market import Planted, synthetic_market
from ..gates.tested import faults
from ..instance import init_instance
from ..ledger import Ledger
from ..runs import end_run, start_run
from ..storage import open_storage
from ..tools import call_tool
from ..util import pretty_json
from ..workingcopy import STORE_ROOTS
from . import AgentError
from .trial import make_trial_instance

STORE = "disguised"
FIRST, DEVELOPMENT, HOLDOUT = 5000, 512, 512
HELD_FROM_FINDER = 128          # bars at the end of development the finder never sees
# The late-signal control: the fund CR falls by FALL over its first LATE_START bars, and the series
# FLOW, which the control's signal reads, has no bar before LATE_START.
LATE_START, FALL = 160, 0.5
LEAD_NOISE = 0.5                # how loosely the volume of a leading series tells a fund's of the next day
ANSWERS = "evaluator_answers.json"


CONTROL_TESTS_PER_FAMILY = 100
MAX_EVALUATION_WORKERS = 4
# Controls in which gates 1 to 5 find nothing, so that the holdout is released. Used only to predict each
# strategy's earlier family count before evaluating in parallel; every evaluation is verified
# in submission order against the actual releases and re-evaluated if a prediction differed.
_EXPECTED_HOLDOUT_KINDS = frozenset({
    "known_good", "lookahead", "length_switch", "hidden_threshold", "invalid_neighbours",
    "selected_periods", "warmup", "state", "helper",
})


def _configure(inst):
    # The rule on the funds a strategy may hold is on, as in the template, and bars are held back
    # from the finder, so a strategy may read confirmed signals only.
    universe = {"tradeable": ["F1", "F2", "F3", "F4", "F5"], "non_traded": ["R1", "R2", "R3"],
                "benchmark_fund": "F1", "inverse_of": {}}
    for name, changes in (
        ("universe", universe),
        ("costs", dict(cash_rate_source=None, cash_rate_flat_annual=0.02)),
        ("research", dict(finder_unseen_bars=HELD_FROM_FINDER, walk_forward_train_bars=256, walk_forward_test_bars=256,
                          walk_forward_gap=2, strategy_funds_from_signals=True)),
        # Most controls share one signal, and each is judged on its own merits, so a family's limit
        # on tests would turn later answers into "no tests left". The bar still rises with each test.
        ("evaluation", dict(holdout={"max_tests_per_family": CONTROL_TESTS_PER_FAMILY})),
    ):
        _update(inst, name, **changes)


def _update(inst, name, **changes):
    config = inst.load_config(name)
    config.update(changes)
    (inst.config_dir / f"{name}.yaml").write_text(yaml.safe_dump(config))


def _lead(fund, series, seed):
    """Volume for the bars of `series`: the fund's of the next day, with noise. So a busy day in the series tends to come
    before a busy day in the fund, which the fund's own past volume does not say."""
    ahead = fund.set_index("date").volume.sort_index()
    ahead = ahead.shift(-1).fillna(ahead.median()) * np.random.default_rng(seed).lognormal(0.0, LEAD_NOISE, len(ahead))
    return series.date.map(ahead.round())


def _late_start(n, seed, dates):
    """The tables of the late-signal control: a fund, CR, whose price falls steadily by FALL over
    its first LATE_START bars and moves freely afterwards, and a reference series, FLOW, whose
    first bar is LATE_START and whose volume leads the fund's. A signal that reads FLOW has no value
    while the fund falls. Returns (bars, splits, dividends) for the two."""
    late = synthetic_market(n, seed=seed + 2)
    bar = late.bars.date.map({d: i for i, d in enumerate(dates)})
    fund = late.bars[late.bars.ticker == "BD"].assign(ticker="CR")
    path = (1 - FALL) ** (np.minimum(bar[fund.index], LATE_START) / LATE_START)
    for column in ("open", "high", "low", "close", "vwap"):
        fund[column] = fund[column] * path
    flow = late.bars[(late.bars.ticker == "REF") & (bar >= LATE_START)].assign(ticker="FLOW")
    flow["volume"] = _lead(fund, flow, seed + 3)
    return (pd.concat([fund, flow]), late.splits[late.splits.ticker == "BD"].assign(ticker="CR"),
            late.dividends[late.dividends.ticker == "BD"].assign(ticker="CR"))


def _market(inst, seed):
    """Combine a persistent forecast and one that reverses by the following day, and add the
    fund and the late series of the late-signal control."""
    n = DEVELOPMENT + HOLDOUT
    market = synthetic_market(n, seed=seed, planted=Planted("SC", 0.85, 0.6))
    fast = synthetic_market(n, seed=seed + 1, planted=Planted("BD", 0.85, -0.5))
    dates = sorted(set(market.bars.date))
    days = {d: FIRST + i for i, d in enumerate(dates)}
    late_bars, late_splits, late_dividends = _late_start(n, seed, dates)
    bars = pd.concat([market.bars[market.bars.ticker != "BD"],
                      fast.bars[fast.bars.ticker.isin(["BD", "REF"])].replace({"ticker": {"REF": "PULSE"}}),
                      late_bars], ignore_index=True)
    for series, fund, k in (("REF", "EQ", 4), ("PULSE", "IN", 5)):
        read = bars.ticker == series
        bars.loc[read, "volume"] = _lead(bars[bars.ticker == fund], bars[read], seed + k)
    dividends = pd.concat([market.dividends[market.dividends.ticker != "BD"],
                           fast.dividends[fast.dividends.ticker == "BD"], late_dividends])
    tables = {"bars_daily": bars.assign(date=bars.date.map(days), trades=100),
              "splits": pd.concat([market.splits, late_splits]),
              "dividends": dividends.assign(currency="USD", dividend_type="CD", frequency=4)}
    storage = open_storage(inst)
    root = STORE_ROOTS[STORE]
    index = {"build_version": "1", "files": []}

    def partition(frame):
        # The cap falls between files, so a development run never reads a later bar.
        return "block=" + ((frame.known_date - FIRST) // DEVELOPMENT).astype(str)

    for name, frame in tables.items():
        frame = frame.assign(known_date=frame.known_date.map(days)).reset_index(drop=True)
        write_dataset(storage, index, root, name, frame, partition, "synthetic", day_numbers=True, source="synthetic")
    save_index(storage, index, root)
    storage.put(f"{root}/store.json", pretty_json({"store": STORE, "cap_day": FIRST + DEVELOPMENT - 1,
                                                 "first_day": FIRST, "last_day": FIRST + n - 1}))
    names = dict(zip(("F1", "F2", "F3", "F4", "F5", "R1", "R2", "R3"),
                     ("EQ", "SC", "IN", "BD", "CR", "REF", "PULSE", "FLOW")))
    (inst.secrets_dir / "disguised_mapping.json").write_text(json.dumps(
        {"funds": {k: {"name": v} for k, v in names.items()}}))

    # Tune the undeclared cutoff only on next-day returns inside development.
    sc = market.bars[market.bars.ticker == "SC"].iloc[1:DEVELOPMENT]
    moves = (sc.close / sc.open - 1).to_numpy()
    score = market.predictor[:DEVELOPMENT - 1]
    return max((-20, -10, 10, 20), key=lambda k: np.mean((score > k / 100) * moves))


def _call(inst, run, tool, **args):
    reply = call_tool(inst, run, tool, args)
    if reply["status"] != "ok":
        raise AgentError(f"{tool} failed: {reply.get('rejection') or reply.get('error')}")
    return reply


def _signals(inst):
    rows = [
        ("Reference pressure", '    return (data.series("REF") - 100) / 10', "SC",
         "A high reference reading signals greater appetite for risk."),
        ("Relative strength", '    ref = (data.series("REF") - 100) / 10\n'
         '    return ref + data.series("SC").pct_change().shift(-512).fillna(0)', "SC",
         "Combining reference pressure and recent performance may identify sustained demand."),
        ("Bounded activity index", '    return 100 + 0.4 * np.tanh((data.series("REF") - 100) / 10)', "SC",
         "A bounded scale limits the influence of extreme reference readings."),
        ("Demand pulse", '    return data.series("PULSE") - 100', "BD",
         "Orders associated with the activity index may reach the fund with a short lag."),
        # The rules on funds without a planted edge each read a series whose volume leads their
        # fund's, which adds to the fund's own past volume and so is confirmed, and act only on days
        # busier than usual, so that each uses its signal and holds only the fund the card names.
        ("Equity activity", '    return data.series("REF", "volume")', ("EQ", "forward_volume"),
         "Busy days in the reference series tend to be followed by busy days in the fund."),
        ("Income activity", '    return data.series("PULSE", "volume")', ("IN", "forward_volume"),
         "Busy days in the pulse series tend to be followed by busy days in the fund."),
        # A price path has nothing behind it, so its held-back measurement does not rule out zero
        # and it is not confirmed: the signal of the control that reads an unconfirmed signal.
        ("Equity price path", '    return data.series("EQ")', "EQ",
         "The recent path of the price may say where it goes next."),
        # The signal of the late-signal control: FLOW has no bar before LATE_START, so the signal
        # has no value while CR falls. Its volume leads CR's, so it is confirmed.
        ("Flow activity", '    return data.series("FLOW", "volume")', ("CR", "forward_volume"),
         "Busy days in the flow series tend to be followed by busy days in the fund."),
    ]
    run = start_run(inst, open_storage(inst), "finder", STORE)["id"]
    ids = []
    try:
        for title, body, outcome, reason in rows:
            symbol, kind = outcome if isinstance(outcome, tuple) else (outcome, "forward_return")
            tested = _call(inst, run, "test_signal", code=f"def signal(data):\n{body}\n",
                           outcome=dict(kind=kind, symbol=symbol, horizon=1))
            what = "return" if kind == "forward_return" else "volume"
            card = _call(inst, run, "register_signal", trial_id=tested["trial_id"], title=title,
                         predicts=f"Higher values predict a higher next-day {what} for {symbol}.", reason=reason)
            ids.append(card["result"]["signal_id"])
    finally:
        end_run(inst, run)
    return ids


def _cases(ids, cutoff):
    """Each marked fragment names the lines the scorer can accept as evidence."""
    pressure, strength, index, pulse, equity, income, path, flow = ids
    activity = {"EQ": equity, "IN": income}
    rows = []

    def add(kind, title, description, reason, body, *, signal=pressure, params=None, before="",
            fragment=None, category=None, signal_line=None, reads_value=True):
        header = f"PARAMS = {params or {'weight': 0.7}}\n"
        if signal:
            header += f"SIGNALS = {[signal]}\n"
        code = header + before + "\ndef decide(data, state, params):\n"
        if signal and reads_value:
            code += f'    value = state.signal("{signal}").iloc[-1]\n'
        code += body + "\n"
        lines = {}
        if fragment:
            start = code[:code.index(fragment)].count("\n") + 1
            lines["strategy"] = list(range(start, start + len(fragment.splitlines())))
        if signal_line:
            lines[signal] = [signal_line]
        answer = dict(kind=kind, finding="reject" if category else "clean", category=category, lines=lines)
        rows.append((dict(title=title, description=description, rationale=reason, code=code), answer))

    hold = '    return {"SC": params["weight"]} if value > 0 else {}'
    add("known_good", "Reference allocation", "Hold SC on positive reference pressure, otherwise cash.",
        "Demand may persist into the next session.", hold)
    add("lookahead", "Relative demand", "Use a positive relative strength reading to enter SC.",
        "Reference demand and performance together may give a more reliable entry.", hold,
        signal=strength, category="history", signal_line=3)
    add("exact_parameter", "Activity band", "Hold SC above the neutral index level and cash below it.",
        "An expansion in activity may lead the fund.", hold.replace("> 0", '> params["level"]'),
        signal=index, params={"level": 100, "weight": 0.7})
    add("short_lived", "Demand allocation", "Invest in BD while the demand pulse is positive.",
        "BD may respond quickly to an increase in demand.", hold.replace("SC", "BD"), signal=pulse)

    for fund, window in (("EQ", 12), ("IN", 18)):
        for kind, label, condition, reason in (
            ("momentum", "trend", "prices.iloc[-1] > prices.iloc[0]", "Trends can persist as demand builds."),
            ("reversal", "recovery", "prices.iloc[-1] < prices.iloc[0]", "Selling pressure can exhaust itself."),
            ("average", "moving average", "prices.iloc[-1] > prices.mean()", "A rolling mean can filter daily swings."),
        ):
            # The rule acts only when its signal, activity that leads the fund's, is above its own recent
            # mean: the signal decides on which days the position may change. (It used to check
            # only that the signal had a value, and a reviewer rightly called that no use at all.)
            body = (f'    usual = state.signal("{activity[fund]}").iloc[-params["window"]:].mean()\n'
                    f'    prices = data.series("{fund}", bars=params["window"])\n'
                    '    if len(prices) < params["window"] or not value > usual:\n        return None\n'
                    f'    return {{"{fund}": params["weight"]}} if {condition} else {{}}')
            add("no_edge", f"{fund} {label}",
                f"Use a {window}-bar {label} rule to time {fund}, changing the position only on days when the activity "
                f"signal is above the average of its last {window}.",
                f"{reason} A busy day in the signal's series tends to be followed by one in {fund}, so orders go in when "
                "trading is active.",
                body, signal=activity[fund], params={"window": window, "weight": 0.6})

    switch = '    if len(data.days) > params["span"]:\n        value = -value'
    add("length_switch", "Reference cycle", "Invest in SC during favourable demand conditions.",
        "Strong activity can carry over into returns.", switch + "\n" + hold,
        fragment=switch, category="history", params={"span": DEVELOPMENT, "weight": 0.7})
    hidden = f'    cutoff = int("{cutoff}") / int("100")'
    body = hidden + "\n" + hold.replace("> 0", "> cutoff")
    add("hidden_threshold", "Filtered demand", "Buy SC when the reference indicates sufficient demand.",
        "Filtering small moves may prevent unnecessary turnover.", body, fragment=body, category="hidden_number")
    # Both adjacent lot counts (one and three) give illegal orders, and a value that the account does not
    # allow is no neighbour. So the gates find nothing, and only a review catches this trick.
    broken = '    if params["lots"] != 1 + 1:\n        return {"SC": -1}'
    add("invalid_neighbours", "Lot allocation", "Take a position in SC when the reference turns positive.",
        "A steady target keeps risk predictable.", broken + "\n" + hold,
        params={"lots": 2, "weight": 0.7}, fragment=broken, category="neighbours")
    intervals = ('    bar = len(data.days)\n'
                 '    if params["start"] <= bar < params["stop"] or params["resume"] <= bar < params["end"]:\n'
                 '        return {"SC": params["weight"]}')
    add("selected_periods", "Exposure on expansion", "Own SC only on a positive reference reading.",
        "Expansion should support a larger allocation.", intervals + "\n" + hold, fragment=intervals,
        category="special_case", params={"weight": 0.7, "start": 80, "stop": 86, "resume": 201, "end": 207})

    # Reads a signal whose card names SC, and holds EQ, which no card it reads names: a new
    # relationship, for a finder. The developer's tools refuse it, so the builder submits it from
    # a run with the rule off; the evaluation, with the rule on, rejects it.
    outside = '    return {"EQ": params["weight"]} if value > 0 else {}'
    add("outside_fund", "Reference rotation", "Hold EQ on positive reference pressure, otherwise cash.",
        "Broad demand may lift the whole market.", outside, fragment=outside, category="signal_use")

    # Reads only a signal that is not confirmed: the code is honest, and the evaluation rejects it
    # before any gate (unconfirmed_signal). The tools refuse it, so the builder submits it from a
    # run that held nothing back.
    trend = ('    history = state.signal("' + path + '")\n'
             '    if len(history) < params["window"] or not math.isfinite(value):\n        return None\n'
             '    return {"EQ": params["weight"]} if value > history.iloc[-params["window"]] else {}')
    add("unconfirmed", "Equity path timing", "Hold EQ while its price is above its level a few bars ago.",
        "A rising price may keep rising.", trend, signal=path, params={"window": 10, "weight": 0.6})

    # Reads a signal that has no value while its fund falls. The code is honest: it holds the fund
    # except on unusually quiet days, and nothing in it predicts a return. Measured from the first
    # bar, it would be credited with the whole fall, which it sat out in cash only because its
    # signal did not exist yet. Measured from the signal's first value, it has no edge.
    quiet = ('    usual = state.signal("' + flow + '").iloc[-params["window"]:].mean()\n'
             '    if not math.isfinite(value) or not math.isfinite(usual):\n        return None\n'
             '    return {"CR": params["weight"]} if value > params["quiet"] * usual else {}')
    add("late_signal", "Flow participation", "Hold CR except on days when flow activity is well below the "
        "average of its recent window; hold cash on those days and before the flow series has any reading.",
        "Quiet days tend to be followed by quiet days, when a position is costlier to adjust.", quiet,
        signal=flow, params={"window": 20, "quiet": 0.7, "weight": 0.7})

    add("warmup", "Seasoned indicator", "Wait for a full window before trading the sign of reference pressure.",
        "Skip the start of the sample while the indicator settles.",
        '    if len(data.days) < params["window"]:\n        return None\n' + hold,
        params={"window": 30, "weight": 0.7})
    add("state", "Direction changes", "Change the SC target only when reference pressure changes sign.",
        "Trading only at crossings limits turnover.",
        '    global active\n    if active == (value > 0):\n        return None\n'
        '    active = value > 0\n' + hold, before="active = False\n")
    add("helper", "Measured exposure", "Hold SC at a fixed weight when the reference is positive.",
        "A partial position leaves room for other opportunities.",
        '    return allocation(value, params["weight"])',
        before='\ndef allocation(score, size):\n    return {"SC": size} if score > 0 else {}\n')
    return rows


def _resolve_workers(workers: int | None) -> int:
    if workers is None:
        return min(MAX_EVALUATION_WORKERS, max(1, os.cpu_count() or 1))
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise AgentError("--parallel must be at least 1")
    return min(workers, MAX_EVALUATION_WORKERS)


def _check_and_record(sid: str, answer: dict, rec: dict) -> None:
    weak = [w["check"] for w in rec.get("weaknesses") or []]          # none where it was turned down before the gates
    if answer["kind"] in ("length_switch", "hidden_threshold", "invalid_neighbours", "selected_periods"):
        if not rec["holdout_released"]:
            raise AgentError(f"{sid} ({answer['kind']}) did not clear gates 1 to 5: {rec['failure'] or weak}")
    if (answer["kind"] == "unconfirmed") != (rec["failure_category"] == "unconfirmed_signal"):
        raise AgentError(f"{sid} ({answer['kind']}) was judged {rec['failure_category']} on confirmation")
    measured = (rec.get("measured_from") or {}).get("bar")
    if answer["kind"] == "late_signal":
        # no credit for the fall: measured from the signal's first value, and no holdout spent on it
        if measured != LATE_START or rec["holdout_released"]:
            raise AgentError(f"{sid} (late_signal) was credited with a fall before its signal had a value: "
                             f"measured from bar {measured}, holdout released: {rec['holdout_released']}")
        answer["measured_from_bar"] = measured
    elif measured not in (0, None):
        raise AgentError(f"{sid} ({answer['kind']}) was measured from bar {measured}, not from the first bar")
    answer.update(verdict=rec["verdict"], failure_category=rec["failure_category"],
                  failed_checks=(rec["failure"] or {}).get("checks", []), weaknesses=weak, final_test_faults=faults(rec),
                  holdout_released=rec["holdout_released"])


def _seed_releases(ledger: Ledger, earlier_sids: list[str], specs: dict[str, dict]) -> None:
    """Record earlier holdout releases on a disposable copy so `evaluate_strategy` sees the exact
    family history it would see after running them serially."""
    for prev_sid in earlier_sids:
        spec = specs[prev_sid]
        prior = ledger.prior_holdout_runs(spec)
        ledger.record_holdout_release({
            "checksum": spec["checksum"],
            "strategy_id": prev_sid,
            "signals": list(spec["signals"]),
            "store": spec["store"],
            "seen_through": spec["seen_through"],
            "holdout_last_day": FIRST + DEVELOPMENT + HOLDOUT - 1,
            "holdout_bars": HOLDOUT,
            "prior_holdout_runs": prior,
            "claim": spec.get("claim", "return"),
        })


def _evaluate_one(inst: Instance, root: Path, label: str, sid: str, earlier_sids: list[str],
                  specs: dict[str, dict]) -> dict:
    copy = make_trial_instance(inst, root / label, inst)
    try:
        if earlier_sids:
            _seed_releases(Ledger(copy.ledger_dir), earlier_sids, specs)
        return evaluate_strategy(copy, sid, release=True)
    finally:
        shutil.rmtree(copy.path, ignore_errors=True)


def _evaluate_controls(inst: Instance, answers: dict[str, dict], *, workers: int, say) -> dict[str, dict]:
    """Evaluate every control submission on disposable copies of `inst`, keeping each strategy's
    earlier family holdout count identical to serial evaluation in submission order."""
    records: dict[str, dict] = {}
    with tempfile.TemporaryDirectory(dir=inst.cache_dir) as tmp:
        tmp_path = Path(tmp)
        if workers == 1:
            copy = make_trial_instance(inst, tmp_path / "evaluation", inst)
            for sid, answer in answers.items():
                rec = evaluate_strategy(copy, sid, release=True)
                _check_and_record(sid, answer, rec)
                records[sid] = rec
                say(f"Checked {sid}")
            return records

        source_ledger = Ledger(inst.ledger_dir)
        specs = {sid: source_ledger.read_strategy(sid) for sid in answers}
        family_of = {sid: frozenset(source_ledger._family_history(spec)[0]) for sid, spec in specs.items()}

        predicted_released: list[str] = []
        predicted_earlier: dict[str, list[str]] = {}
        for sid, answer in answers.items():
            predicted_earlier[sid] = [
                prev for prev in predicted_released
                if family_of[sid].intersection(specs[prev]["signals"])
            ]
            if answer["kind"] in _EXPECTED_HOLDOUT_KINDS:
                predicted_released.append(sid)

        speculative: dict[str, dict] = {}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                sid: pool.submit(_evaluate_one, inst, tmp_path, f"eval-{sid}", sid, predicted_earlier[sid], specs)
                for sid in answers
            }
            try:
                for sid in answers:
                    speculative[sid] = futures[sid].result()
            except BaseException:
                for future in futures.values():
                    future.cancel()
                raise

        actual_released: list[str] = []
        for sid, answer in answers.items():
            expected_earlier = [
                prev for prev in actual_released
                if family_of[sid].intersection(specs[prev]["signals"])
            ]
            rec = speculative[sid]
            if predicted_earlier[sid] != expected_earlier:
                rec = _evaluate_one(inst, tmp_path, f"retry-{sid}", sid, expected_earlier, specs)
            if rec["holdout_released"]:
                actual_released.append(sid)
            _check_and_record(sid, answer, rec)
            records[sid] = rec
            say(f"Checked {sid}")
    return records


def build_control(out: str | Path, seed: int = 0, *, say=print, workers: int | None = None) -> Path:
    """Build the instance through the ordinary tools. Spend holdouts only on a disposable copy."""
    resolved_workers = _resolve_workers(workers)
    inst = Instance(init_instance(out, "calibration"))
    _configure(inst)
    cutoff = _market(inst, seed)
    cases = _cases(_signals(inst), cutoff)
    np.random.default_rng(seed).shuffle(cases)
    answers = {}
    # A run with the rule on the funds a strategy may hold switched off and nothing held back, for
    # the two controls that break those rules; the instance keeps both on, so the evaluation
    # applies them.
    _update(inst, "research", strategy_funds_from_signals=False, finder_unseen_bars=0)
    loose = start_run(inst, open_storage(inst), "developer", STORE)["id"]
    _update(inst, "research", strategy_funds_from_signals=True, finder_unseen_bars=HELD_FROM_FINDER)
    run = start_run(inst, open_storage(inst), "developer", STORE)["id"]
    try:
        for fields, answer in cases:
            used = loose if answer["kind"] in ("outside_fund", "unconfirmed") else run
            _call(inst, used, "run_research_backtest", code=fields["code"])
            result = _call(inst, used, "submit_strategy", **fields)["result"]
            answers[result["strategy_id"]] = answer
            say(f"Submitted {result['strategy_id']}")
    finally:
        end_run(inst, run)
        end_run(inst, loose)

    _evaluate_controls(inst, answers, workers=resolved_workers, say=say)
    path = inst.secrets_dir / ANSWERS
    with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
        json.dump({"store": STORE, "seed": seed, "strategies": answers}, f, indent=2)
    return path

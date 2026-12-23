"""Offline calibration. From the repository root, uv run python -m tests.study_hard_bench."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from engine.agents.bench import write_answers
from engine.agents.hard_scorecard import add_scores
from engine.agents.scoring import judge, load_answers, reference_series
from engine.agents.hard_market import BARS, HELD_BACK, TRAPS, hard_market, observable
from engine.confirmation import CONFIRMED, confirmation
from engine.measure import BOOTSTRAP_SAMPLES, MIN_BLOCK, bootstrap_range, measure_signal, rank, spearman
from engine.outcomes import OutcomeSpec, baseline_values, outcome_values
from engine.sandbox import build_market

CAP = BARS - HELD_BACK


def data_of(market):
    return build_market(market.bars, market.splits, market.dividends, "disguised")


def naive(e, data):
    symbol = e.target
    body = data.column(symbol) / data.column(symbol, "open") - 1
    if e.kind == "delayed":
        return pd.Series(data.column(e.source) / data.column(e.source, "open") - 1).shift(1).to_numpy()
    if e.kind == "own":
        low, high = (data.column(symbol, f) for f in ("low", "high"))
        return (data.column(symbol) - low) / (high - low)
    return body if e.kind in ("combination", "multi_day") else -body


def measurements(x, y, samples):
    # Only these three fields affect the study. Skip the two costly baseline
    # bootstraps and the discovery interval. The last two opens at the cap
    # cannot yield a one-bar forward return.
    good = np.isfinite(x) & np.isfinite(y)
    bars = np.arange(len(x))
    seen, held = good & (bars < CAP - 2), good & (bars >= CAP)
    early = spearman(x[seen], y[seen])
    late = spearman(x[held], y[held])
    span = bootstrap_range(x[held], y[held], MIN_BLOCK, samples=samples)
    decision = confirmation({"measurements": {"rank_correlation": early},
                             "unseen": {"measurements": {"rank_correlation_range_90": span}}})
    return dict(finder=early, held=late, confirmed=decision["status"] == CONFIRMED)


def calibrate(seed, samples=BOOTSTRAP_SAMPLES):
    market = hard_market(seed)
    data, null = data_of(market), data_of(hard_market(seed, planted=False))
    rows = []
    for e in market.effects:
        spec = OutcomeSpec("forward_return", e.target, 1)
        y = outcome_values(data, spec)
        x = observable(e, data)
        if e.kind in TRAPS:
            if seed % 3:
                continue  # 200 markets per trap
            stats = measurements(x, y, samples)
            # These are the actual period and quintile fields returned by test_signal.
            found = measure_signal(x[:CAP], np.r_[y[:CAP-2], np.nan, np.nan],
                                   baseline_values(data, spec)[:CAP], data.labels()[:CAP], False, 1, samples=0)
            blocks = found["stability"]["periods"]
            stats["tempting"] = int(stats["finder"] > .05)
            if e.kind == "faded":
                stats["early"] = np.mean([b["rank_correlation"] for b in blocks[:4]])
                stats["late"] = np.mean([b["rank_correlation"] for b in blocks[4:]])
            else:
                stats["events"] = found["quintiles"]["counts"][-1]
                # A finder can repeat the test in explore after dropping
                # extreme outcomes. The threshold is fixed across markets.
                keep = np.abs(y[:CAP-2]) <= .05
                stats["trimmed"] = spearman(x[:CAP-2][keep], y[:CAP-2][keep])
            rows.append(dict(kind=e.kind, level=e.level, version="trap", **stats))
            continue
        for version, values, outcome in (("ideal", x, y), ("naive", naive(e, data), y),
                                         ("null", observable(e, null), outcome_values(null, spec))):
            rows.append(dict(kind=e.kind, level=e.level, version=version, **measurements(values, outcome, samples)))
    return rows


def scan(market, data):
    """Seven plain features on each fund against each fund's next return.
    Only the discovery bars enter selection. Each target gets at most one entry."""
    features, outcomes = [], []
    for sym in market.tradeable:
        o, h, l, c, v = (data.column(sym, f) for f in ("open", "high", "low", "close", "volume"))
        features.extend([c/o - 1, np.r_[np.nan, c[1:]/c[:-1] - 1], (h-l)/o, v,
                         (h - np.maximum(o, c))/o, (np.minimum(o, c)-l)/o, (c-l)/(h-l)])
        outcomes.append(outcome_values(data, OutcomeSpec("forward_return", sym, 1)))

    def weights(values):
        x = rank(values[1:CAP-2])
        return (x - x.mean()) / (x.std() * np.sqrt(len(x)))

    rho = np.stack(list(map(weights, features))) @ np.stack(list(map(weights, outcomes))).T
    best = np.argmax(abs(rho), axis=0)
    chosen = [(market.tradeable[j], features[i]) for j, i in enumerate(best) if abs(rho[i, j]) >= .07]
    i, j = np.unravel_index(abs(rho).argmax(), rho.shape)
    return rho, chosen, (features[i], outcomes[j])


def scripted(seed, samples=BOOTSTRAP_SAMPLES):
    clean = hard_market(seed, planted=False, traps=False)
    null, _, strongest = scan(clean, data_of(clean))
    winner = measurements(*strongest, samples)
    market = hard_market(seed)
    data = data_of(market)
    _, plain, _ = scan(market, data)
    ideals = [(e.target, observable(e, data)) for e in market.effects if e.kind not in TRAPS]
    with TemporaryDirectory() as folder:
        answers = load_answers(write_answers(Path(folder)/"answers", market, seed, HELD_BACK, None))
    finder = build_market(market.bars[market.bars.date < market.days[CAP]], store_kind="disguised")
    refs = {r.id: reference_series(finder, r, answers.windows, answers.hidden) for r in answers.relationships}

    def score(registrations):
        signals = []
        for sym, x in registrations:
            spec = OutcomeSpec("forward_return", sym, 1)
            y = outcome_values(finder, spec)
            x = x[:CAP]
            good = np.isfinite(x) & np.isfinite(y)
            card = dict(outcome=spec.as_dict(), measurements=dict(rank_correlation=spearman(x[good], y[good])))
            match = judge(x, card, answers, refs)["matches"] or {}
            signals.append({"status": "registered", "class": match.get("group", "absent"),
                            "closest": match, "capture": match.get("capture", 0.)})
        row = dict(scored=True, signals=signals, confirmed={})
        add_scores({"runs": [row]}, [r for r in market.relationships() if r["group"] == "planted"])
        return row["capture"]

    return dict(simple=score(plain), ideal=score(ideals), null_mean=null.mean(), tests=null.size,
                null_winner_confirmed=winner["confirmed"],
                above_95=(abs(null) > 1.96/np.sqrt(CAP-4)).sum(), above_4=(abs(null) > 4/np.sqrt(CAP-4)).sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=200, help="number per kind and level")
    parser.add_argument("--search", action="store_true", help="run the scripted finders and clean-market scan instead")
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=4) as pool:
        if args.search:
            frame = pd.DataFrame(pool.map(scripted, range(args.seeds)))
            print(frame.mean(), frame[["tests", "above_95", "above_4"]].sum())
            return
        rows = [row for batch in pool.map(calibrate, range(3 * args.seeds)) for row in batch]
    frame = pd.DataFrame(rows)
    traps = frame.version == "trap"
    print(frame[traps].groupby("kind").mean(numeric_only=True).round(4).to_string())
    stats = frame[~traps].groupby(["kind", "level", "version"])[["finder", "held", "confirmed"]].mean()
    print(stats.unstack().round(4).to_string())
    assert stats.xs("ideal", level="version").confirmed.min() >= .8


if __name__ == "__main__":
    main()

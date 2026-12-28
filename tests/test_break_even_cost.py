"""Cost changes can change orders, even the day the strategy sells."""
from engine.gates import Subject, development_edge, evaluate, render, resolve_settings, scale_costs
from engine.sim.accounting import build_inputs, simulate
from tests.synth import bars_frame

CASH = 10_000
SETTINGS = resolve_settings({"stress": {"missed_order_seeds": 2, "resampling_samples": 20},
                             "edge": {"fixed_mix_every_bars": 5}, "bars_per_year": 250})


class CashSensitive:
    """Buy 50 shares. After commissions of 2, cash is 4998 less 5 per cost multiple.
    Below 4991.75 sell before the jump, otherwise sell just after it."""

    def decide(self, bar, holdings):
        if bar == 2:
            return {"A": 0.5}
        if (bar == 3 and holdings.cash < 4991.75) or bar == 4:
            return {}
        return None


def market():
    prices = [80, 90, 100, 100, 103] + [100] * 15
    costs = {"spread_bps": 7, "slippage_bps": 3, "commission_per_order": 1, "commission_per_share": 0.02}
    return build_inputs(bars_frame({"A": prices, "B": [100] * len(prices)}), costs=costs)


def evaluated(inputs, source=CashSensitive, settings=SETTINGS):
    subject = Subject(lambda params, market: source(), {}, signals_from=2, allowed_funds=frozenset({"A"}))
    return evaluate(subject, inputs, release_holdout=None, settings=settings, constraints={"max_orders_per_week": 20},
                    starting_cash=CASH, holdout_bars=10)


def test_cost_search_reruns_decisions_and_the_corresponding_fixed_mix():
    inputs = market()
    result = evaluated(inputs)
    costs = result.gates[2]["checks"][0]["numbers"]
    assert costs["breaks_even_at_cost_multiple"] == 1.3
    assert "1.2 times" in costs["break_even_note"]
    assert "breaks_even_at_cost_multiple=1.3" in render(result)
    for multiple in (0, 1, 1.2, 1.3, 2):
        scaled = scale_costs(inputs, multiple)
        run = simulate(scaled, CashSensitive(), start=2, starting_cash=CASH)
        edge = development_edge(run, scaled, starting_cash=CASH, settings=SETTINGS).edge.annual_mean
        if multiple in (0, 1, 2):
            assert costs["annual_edge_at_cost_multiple"][str(multiple)] == edge
        if multiple <= 1.2:
            assert run.fills[-1].bar == 5 and edge > 0
        else:
            assert run.fills[-1].bar == 4 and edge < 0


def test_search_reuses_stress_points_and_fills_in_a_missing_two_times_costs(monkeypatch):
    from engine.gates import costs

    calls = []

    def counted(inputs, *args, **kwargs):
        calls.append(inputs.costs["A"].rate)
        return simulate(inputs, *args, **kwargs)

    monkeypatch.setattr(costs, "simulate", counted)
    settings = resolve_settings({"stress": {**SETTINGS["stress"], "cost_multiples": [1.5, 0],
                                            "cost_pass_multiple": 1.5}})
    check = evaluated(market(), settings=settings).gates[2]["checks"][0]
    assert [r["multiple"] for r in check["numbers"]["runs"]] == [1.5, 0]
    assert check["numbers"]["annual_edge_at_cost_multiple"]["2"] < 0
    assert check["numbers"]["breaks_even_at_cost_multiple"] == 1.3
    assert 0.002 in calls and 0.0015 not in calls and 0.001 not in calls and 0 not in calls
    assert len(calls) == len(set(calls)) <= 4


def test_an_extra_run_that_breaks_a_fund_rule_cannot_fail_a_check():
    class OutsideAtZero(CashSensitive):
        def decide(self, bar, holdings):
            if bar == 3 and holdings.cash == 4998:
                return {"B": 1}
            return super().decide(bar, holdings)

    inputs = market()
    before = evaluated(inputs).as_dict()
    after = evaluated(inputs, OutsideAtZero).as_dict()
    costs = after["gates"][2]["checks"][0]["numbers"]
    assert costs["breaks_even_at_cost_multiple"] is None and "unavailable" in costs["break_even_note"]
    assert costs["annual_edge_at_cost_multiple"]["0"] is None
    for report in (before, after):
        numbers = report["gates"][2]["checks"][0]["numbers"]
        for key in ("breaks_even_at_cost_multiple", "annual_edge_at_cost_multiple", "break_even_note"):
            numbers.pop(key)
    assert before == after


def test_a_point_that_cannot_be_started_is_unavailable_and_the_others_still_run():
    from concurrent.futures import Future

    from engine.gates.claims import RETURN
    from engine.gates.costs import break_even_cost

    inputs, begun = market(), []

    def submit(task, params, multiple, *args):
        begun.append(multiple)
        if multiple == 0:
            raise RuntimeError("can't start new thread")
        future = Future()
        future.set_result(task(inputs, lambda _params: CashSensitive(), params, multiple, *args))
        return future

    found = break_even_cost(inputs, None, claim=RETURN, start=2, starting_cash=CASH, settings=SETTINGS, base_edge=0.01,
                            submit=submit)
    assert begun == [0, 2] and found["breaks_even_at_cost_multiple"] is None
    assert "unavailable at 0 times" in found["break_even_note"].lower()
    edges = found["annual_edge_at_cost_multiple"]
    assert edges["0"] is None and edges["1"] == 0.01 and edges["2"] < 0

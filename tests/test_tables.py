"""What `explore` may return and how it comes back (engine/sandbox/tables.py)."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from engine.runner import MAX_CELLS, MAX_TEXT, _BadOutput, _validate
from engine.sandbox.tables import CUT, readable, what_it_has

JOB = {"max_text": MAX_TEXT, "max_cells": MAX_CELLS}
A = pd.DataFrame({"x": [1, 2], "y": [0.5, np.nan]}, index=["p", "q"])
COLUMNS = ". The columns of this table are x, y; its rows (read with .loc) are p, q"


DATES = SimpleNamespace(days=pd.bdate_range("2001-01-01", periods=3000))
NUMBERS = SimpleNamespace(days=pd.Index(range(5000, 8000), name="day"))
FIVE_MINUTES = SimpleNamespace(days=pd.DatetimeIndex([d + pd.Timedelta(minutes=570 + 5 * k) for d in pd.bdate_range("2020-01-01", periods=30)
                                                      for k in range(1, 79)]))


def shown(out, data=DATES, **job):
    """As the child writes it and the runner lets it through."""
    doc = readable(out, data, {**JOB, **job})
    return _validate("explore", {"ok": True, **doc}, None, 0).payload


def test_a_dict_of_tables_comes_back_as_labelled_tables():
    got = shown({"by fund": A, "by year": pd.Series([3, 4], index=[2001, 2002], name="n"), "deep": {"one": A, "two": A}})
    assert list(got["tables"]) == ["by fund", "by year", "deep / one", "deep / two"]
    assert got["tables"]["by fund"] == {"columns": ["x", "y"], "index": ["p", "q"], "rows": [[1, 0.5], [2, None]]}
    assert got["tables"]["by year"] == {"columns": ["n"], "index": [2001, 2002], "rows": [[3], [4]]}
    assert list(shown([A, A])["tables"]) == ["1", "2"]
    assert list(shown({"only": A})["tables"]) == ["only"]               # its label is not lost


def test_numbers_beside_tables_are_gathered():
    got = shown({"bars": 10, "table": A, "share": 0.25, "more": {"k": 1, "t": A}})["tables"]
    assert got["values"] == {"columns": ["value"], "index": ["bars", "share"], "rows": [[10], [0.25]]}
    assert list(got) == ["values", "table", "more / values", "more / t"]


def test_columns_that_share_their_labels_stay_one_table_and_others_do_not():
    one, other = pd.Series([1, 2], index=["p", "q"]), pd.Series([4, 3], index=["q", "p"])
    assert shown({"a": one, "b": other})["table"] == {"columns": ["a", "b"], "index": ["p", "q"], "rows": [[1, 3], [2, 4]]}
    assert shown({"a": {"p": 1, "q": 2}, "b": {"p": 3, "q": 4}})["table"]["rows"] == [[1, 3], [2, 4]]
    apart = shown({"a": one, "b": pd.Series([5.0], index=["z"])})["tables"]
    assert apart["b"] == {"columns": ["value"], "index": ["z"], "rows": [[5.0]]}      # no blanks made up to fill a table
    assert shown({"a": [1, 2], "b": np.array([3, 4])})["table"]["rows"] == [[1, 3], [2, 4]]
    assert shown([{"a": 1, "b": 2}, {"a": 3, "b": 4}])["table"]["rows"] == [[1, 2], [3, 4]]
    assert shown({"m": 1.5, "n": 3})["table"] == {"columns": ["value"], "index": ["m", "n"], "rows": [[1.5], [3]]}
    assert shown(4)["table"]["rows"] == [[4]]


@pytest.mark.parametrize("cell", [A, A["x"], {"k": 1}, np.arange(50), [[1, 2], [3]], list(range(40))],
                         ids=["frame", "series", "dict", "array", "nested list", "long list"])
def test_what_a_cell_cannot_show_is_refused_with_how_to_return_it(cell):
    table = pd.DataFrame({"n": [1, 2]}, index=["p", "q"]).astype(object)
    table["inside"] = [None, None]
    table.at["q", "inside"] = cell
    with pytest.raises(TypeError, match="row 'q', column 'inside'.*cannot show.*'first': table_a"):
        shown(table)


def test_nothing_is_cut_or_blanked_silently():
    got = shown(pd.DataFrame({"t": ["n" * 100, "short"], "v": [np.inf, -np.inf], "pair": [[1, 2.5], (3, 4)]}))["table"]["rows"]
    assert got == [["n" * (MAX_TEXT - 1) + CUT, "inf", "[1, 2.5]"], ["short", "-inf", "[3, 4]"]]
    big = 2 ** 53 + 1                                                   # a float would round it
    assert shown({"n": big, "m": 7})["table"]["rows"] == [[str(big)], [7]]
    two = pd.DataFrame([[1, 2]], columns=pd.MultiIndex.from_tuples([("a", "b"), ("a", "c")]))
    assert shown(two)["table"]["columns"] == ["a / b", "a / c"]


def test_the_cell_limit_counts_every_table():
    big = pd.DataFrame(np.zeros((20, 11)))
    assert len(shown({"a": big})["tables"]["a"]["rows"]) == 20
    with pytest.raises(ValueError, match="the 4 tables have 880 cells together; at most 400"):
        shown({"a": big, "b": big, "c": big, "d": big})
    with pytest.raises(ValueError, match="have the name"):
        shown({"a / b": A, "a": {"b": A, "c": A.T}})
    table = readable(big, None, JOB)["table"]
    with pytest.raises(_BadOutput, match="more than 400"):               # the parent counts for itself
        _validate("explore", {"ok": True, "tables": {"a": table, "b": table}}, None, 0)
    with pytest.raises(_BadOutput, match="malformed"):
        _validate("explore", {"ok": True, "tables": {}}, None, 0)


def test_a_table_a_little_too_large_keeps_its_first_rows_and_says_so():
    table = pd.DataFrame(np.arange(480).reshape(60, 8), index=[f"r{i}" for i in range(60)])
    got = shown(table[::-1])
    assert got["table"]["index"] == [f"r{i}" for i in range(59, 9, -1)] and got["table"]["rows"][0] == list(range(472, 480))
    assert got["left_out"] == [{"table": None, "shown": 50, "of": 60}] and "of" not in got["table"]
    assert "left_out" not in shown(table[:50]) and len(shown(pd.Series(range(700)))["table"]["rows"]) == 400
    assert len(shown(table.iloc[:, :1].reindex(range(800)))["table"]["rows"]) == 400
    for much, said in ((pd.DataFrame(np.zeros((101, 8))), "the table has 101 rows x 8 columns = 808 cells; at most 400 are returned"),
                       (pd.DataFrame(np.zeros((1, 401))), "the table has 1 rows x 401 columns = 401 cells; at most 400 are returned"),
                       ({k: pd.DataFrame(np.zeros((2, 201))) for k in "ab"}, "the 2 tables have 804 cells together")):
        with pytest.raises(ValueError, match=said):
            shown(much)


def test_several_tables_share_the_room_and_none_loses_all_its_rows():
    small, middle, large = (pd.DataFrame(np.zeros((n, 7))) for n in (3, 20, 80))
    got = shown({"large": large, "small": small, "middle": middle, "n": 4})
    assert {k: len(t["rows"]) for k, t in got["tables"].items()} == {"values": 1, "large": 34, "small": 3, "middle": 20}
    assert got["left_out"] == [{"table": "large", "shown": 34, "of": 80}]
    wide = {"wide": pd.DataFrame(np.zeros((2, 190))), "long": pd.DataFrame(np.zeros((60, 7)))}
    got = shown(wide)
    assert {k: len(t["rows"]) for k, t in got["tables"].items()} == {"wide": 1, "long": 30} and len(got["left_out"]) == 2
    many = shown({f"t{i}": pd.DataFrame(np.zeros((3, 11))) for i in range(20)})                    # each says so, however many there are
    rows = [len(t["rows"]) for t in many["tables"].values()]
    assert min(rows) == 1 and sum(rows) * 11 <= 400 and len(many["left_out"]) == sum(n < 3 for n in rows) > 10
    with pytest.raises(_BadOutput, match="number of rows"):
        _validate("explore", {"ok": True, "table": {"columns": ["x"], "index": [1], "rows": [[1]], "of": 1}}, None, 0)


@pytest.mark.parametrize("data", [DATES, NUMBERS, FIVE_MINUTES], ids=["dates", "day numbers", "five-minute bars"])
def test_a_table_of_bars_is_refused_and_not_cut_to_the_first_of_them(data):
    job = {"interval": "5m"} if data is FIVE_MINUTES else {}
    for days in (data.days[:90], data.days[-70:], data.days[1000:1140:2]):                         # a stretch, or most of one
        bars = pd.DataFrame(np.zeros((len(days), 6)), index=days, columns=list("abcdef"))
        named = bars.rename_axis("day")
        tables = [bars, bars.sample(frac=1.0, random_state=1), bars.reset_index(), named.reset_index().sort_values("day", ascending=False), bars.T,
                  bars.set_axis(days.astype(str)), named.reset_index().assign(day=lambda t: t["day"].astype(str)), named.stack().to_frame("v"),
                  named.stack().rename("v").reset_index().iloc[:260], {"n": pd.DataFrame(np.zeros((9, 2))), "bars": bars}]
        for k, table in enumerate(tables):
            with pytest.raises(ValueError, match="at most 400 are returned, and one with a row for each bar is not cut. Summarise the bars"):
                shown(table, data, **job)
                pytest.fail(f"table {k}")
    # a day for a label does not make a summary the bars: every 21st, or a few days here and there
    months = pd.DataFrame(np.zeros((70, 6)), index=data.days[5:1475:21])
    picked = pd.DataFrame(np.zeros((70, 6)), index=data.days[np.sort(np.random.default_rng(1).choice(2300, 70, replace=False))])
    for table in (months, picked.reset_index(), pd.DataFrame(np.zeros((90, 5)))):
        assert shown(table, data, **job)["left_out"][0]["of"] == len(table)


def test_all_of_the_five_minute_bars_are_refused_before_anything_is_cut():
    days = FIVE_MINUTES.days[:156]
    for table in (pd.DataFrame(np.zeros((156, 3)), index=days), pd.DataFrame(np.zeros((156, 3)), index=days).reset_index()[::-1]):
        with pytest.raises(ValueError, match="summarise the five-minute bars"):
            shown(table, SimpleNamespace(days=days), interval="5m")


@pytest.mark.parametrize("code, said", [
    ("t['q']", COLUMNS), ("t[['x', 'q']]", COLUMNS), ("t.loc['z']", COLUMNS), ("t.at['p', 'z']", COLUMNS),
    ("t.pivot_table(index='x', values='q')", COLUMNS), ("pd.pivot_table(t, index='q', values='x')", COLUMNS),
    ("t.sort_values('q')", COLUMNS), ("t.groupby('q').mean()", COLUMNS), ("t.groupby('x')['q'].mean()", COLUMNS),
    ("t.reset_index()['q']", ". The columns of this table are index, x, y; its rows (read with .loc) are 0 to 1"),
    ("t.T['x']", ". The columns of this table are p, q; its rows (read with .loc) are x, y"),
    ("t.loc['q']['z']", ". The labels of this Series are x, y"), ("t.apply(lambda row: row['z'], axis=1)", ". The labels of this Series are x, y"),
    ("{'x': t}['q']", ""), ("data.ref('q')", "")])
def test_a_label_a_table_does_not_have_is_answered_with_those_it_has(code, said):
    class Data:
        def ref(self, name):
            raise KeyError(name)

    with pytest.raises(KeyError) as e:
        eval(compile(code, "<submitted>", "eval"), {"t": A, "pd": pd, "data": Data()})
    assert what_it_has(e.value, "<submitted>") == said


def test_the_labels_of_a_large_table_are_not_all_listed():
    wide = pd.DataFrame(np.zeros((300, 60)), columns=[f"column number {i}" for i in range(60)], index=pd.date_range("2001-01-01", periods=300))
    with pytest.raises(KeyError) as e:
        eval(compile("t['q']", "<submitted>", "eval"), {"t": wide})
    said = what_it_has(e.value, "<submitted>")
    assert "column number 0, column number 1, " in said and " more; " in said and len(said) < 280
    assert said.endswith("are 2001-01-01 00:00:00 to 2001-10-27 00:00:00")

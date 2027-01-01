"""The chart renderer on its own: plain arrays in, a readable PNG out."""
import numpy as np
import pytest
from matplotlib.image import imread

from engine.charting import SERIES_COLOURS, ChartError, prepare, render_chart
from tests.synth import random_walk

N = 260
DAY_KEYS = np.arange(41000, 41000 + N)
DATE_KEYS = (np.datetime64("2021-01-04") + np.arange(N)).astype("datetime64[D]").astype(np.int64)


def near(image, colour: str) -> int:
    rgb = np.array([int(colour[i:i + 2], 16) for i in (1, 3, 5)]) / 255.0
    return int((np.abs(image[:, :, :3] - rgb).max(axis=2) < 0.02).sum())


def ink_rows(image) -> np.ndarray:
    return np.flatnonzero((image[:, :, :3].min(axis=2) < 0.9).any(axis=1))


def test_two_named_series_on_calendar_days(tmp_path):
    series = [("first fund", random_walk(N, 1, 50.0)), ("second fund", random_walk(N, 2, 300.0))]
    size = render_chart(tmp_path / "c.png", DATE_KEYS, True, series, rebase=True, title="Two funds")
    image = imread(tmp_path / "c.png")
    assert size == {"width": 1200, "height": 672} and image.shape[:2] == (672, 1200)
    assert near(image, SERIES_COLOURS[0]) > 500 and near(image, SERIES_COLOURS[1]) > 500
    assert near(image, SERIES_COLOURS[2]) == 0                         # no third series, no third colour
    assert near(image, "#ffffff") > 0.8 * 672 * 1200                   # a light background, mostly empty
    assert len(ink_rows(image)) > 300                                  # the plot fills the height
    assert list(tmp_path.iterdir()) == [tmp_path / "c.png"]            # no temporary file left


def test_six_series_each_get_their_own_colour_and_a_seventh_is_refused(tmp_path):
    series = [(f"s{i}", random_walk(N, 10 + i, 100.0)) for i in range(6)]
    render_chart(tmp_path / "six.png", DAY_KEYS, False, series, rebase=True, log=True)
    image = imread(tmp_path / "six.png")
    assert all(near(image, c) > 200 for c in SERIES_COLOURS)
    with pytest.raises(ChartError, match="1 to 6 series"):
        render_chart(tmp_path / "seven.png", DAY_KEYS, False, series + [("s6", series[0][1])])
    with pytest.raises(ChartError):
        render_chart(tmp_path / "none.png", DAY_KEYS, False, [])
    assert not (tmp_path / "seven.png").exists()


def test_ratio_panel_adds_a_second_panel_below(tmp_path):
    series = [("a", random_walk(N, 1, 50.0)), ("b", random_walk(N, 2, 300.0))]
    plain = render_chart(tmp_path / "plain.png", DAY_KEYS, False, series)
    with_ratio = render_chart(tmp_path / "ratio.png", DAY_KEYS, False, series, ratio=(0, 1))
    assert with_ratio["height"] > plain["height"] and with_ratio["width"] == plain["width"]
    image = imread(tmp_path / "ratio.png")
    lower = image[int(image.shape[0] * 0.72):]
    assert near(lower, "#666666") > 300                                # the ratio line, in neutral ink
    assert near(lower, SERIES_COLOURS[0]) == 0                         # the series stay in the upper panel
    for bad in ((0, 0), (0, 2), (-1, 1)):
        with pytest.raises(ChartError):
            render_chart(tmp_path / "bad.png", DAY_KEYS, False, series, ratio=bad)


def test_panels_give_each_series_a_height_of_its_own_over_the_same_days(tmp_path):
    n = 300
    keys = np.arange(18000, 18000 + n)
    count = np.where(np.arange(n) % 21 < 6, 5.0 - np.arange(n) % 21, np.nan)
    below = np.sin(np.arange(n) / 20) - 2                            # below zero throughout
    series = [("AAA close", random_walk(n, 1)), ("STRESS", below), ("AUCTION.10Y.TO", count), ("LATE", np.r_[np.full(200, np.nan), random_walk(100, 4)]),
              ("E", random_walk(n, 5) * 1000), ("NONE", np.full(n, np.nan))]
    size = render_chart(tmp_path / "c.png", keys, True, series, panels=True, log=True, title="Six panels")
    image = imread(tmp_path / "c.png")
    assert (size["width"], size["height"]) == (image.shape[1], image.shape[0]) == (1200, 1554)
    last, spans = 0, []
    for colour in SERIES_COLOURS[:5]:                                 # from top to bottom, none over another
        rows = [y for y, row in enumerate(image) if near(row[None], colour)]
        assert len(rows) and rows[0] > last
        spans.append(rows[-1] - rows[0])
        last = rows[-1]
    assert near(image, SERIES_COLOURS[5]) == 0 and spans[0] > 1.8 * max(spans[1:])
    assert render_chart(tmp_path / "two.png", keys, True, series[:2], panels=True)["height"] == 738
    for more in ({"rebase": True}, {"ratio": (0, 1)}):
        with pytest.raises(ChartError, match="without rebase and ratio"):
            render_chart(tmp_path / "x.png", keys, True, series[:2], panels=True, **more)


def test_rebasing_log_axis_and_gaps():
    values = np.array([np.nan, 4.0, 8.0, -2.0, 0.0, 16.0, np.inf])
    (_name, plain), = prepare([("x", values)], rebase=False, log=False)
    np.testing.assert_array_equal(plain, [np.nan, 4.0, 8.0, -2.0, 0.0, 16.0, np.nan])        # non-finite values become gaps
    (_name, rebased), = prepare([("x", values)], rebase=True, log=False)
    np.testing.assert_array_equal(rebased, [np.nan, 100.0, 200.0, -50.0, 0.0, 400.0, np.nan])  # first usable value = 100
    (_name, logged), = prepare([("x", values)], rebase=True, log=True)
    np.testing.assert_array_equal(logged, [np.nan, 100.0, 200.0, np.nan, np.nan, 400.0, np.nan])  # a log axis has no room for <= 0
    names = [n for n, _v in prepare([("x", values), ("x", values), ("y", values)], False, False)]
    assert names == ["x", "x (2)", "y"]
    assert np.isnan(values[0]) and values[3] == -2.0                    # the caller's array is untouched


def test_nothing_to_plot_and_wrong_lengths_are_errors(tmp_path):
    with pytest.raises(ChartError, match="nothing to plot"):
        render_chart(tmp_path / "x.png", DAY_KEYS, False, [("x", np.full(N, np.nan))])
    with pytest.raises(ChartError, match="log axis"):
        render_chart(tmp_path / "x.png", DAY_KEYS, False, [("x", -np.ones(N))], log=True)
    with pytest.raises(ChartError, match="one value per bar"):
        render_chart(tmp_path / "x.png", DAY_KEYS, False, [("x", np.ones(N - 1))])
    assert list(tmp_path.iterdir()) == []


def test_a_single_flat_series_and_large_numbers_still_draw(tmp_path):
    render_chart(tmp_path / "flat.png", DAY_KEYS, False, [("flat", np.full(N, 7.0))])
    render_chart(tmp_path / "big.png", DATE_KEYS, True, [("volume", np.abs(random_walk(N, 3, 5e7)))], log=True)
    render_chart(tmp_path / "short.png", DAY_KEYS[:2], False, [("two points", np.array([1.0, 2.0]))])
    for name in ("flat.png", "big.png", "short.png"):
        image = imread(tmp_path / name)
        assert near(image, SERIES_COLOURS[0]) > 20, name


def test_names_and_titles_are_drawn_as_plain_text(tmp_path):
    """Labels come from callers: markup that the drawing library would try to typeset (and
    fail on), line breaks and control characters must not break the chart."""
    series = [("$\\undefinedcommand{$", random_walk(N, 1, 50.0)), ("two\nlines\x07", random_walk(N, 2, 60.0))]
    render_chart(tmp_path / "c.png", DAY_KEYS, False, series, ratio=(0, 1), title="$\\alsoundefined{$")
    image = imread(tmp_path / "c.png")
    assert near(image, SERIES_COLOURS[0]) > 300 and near(image, SERIES_COLOURS[1]) > 300
    assert [n for n, _v in prepare(series, False, False)] == ["$\\undefinedcommand{$", "two lines"]
    assert prepare([("\n", series[0][1])], False, False)[0][0] == "series"


@pytest.mark.parametrize("names, labels", [
    (["x", "x", "y"], ["x", "x (2)", "y"]),                             # as before
    (["x", "x", "x"], ["x", "x (2)", "x (3)"]),
    (["x", "x\n", "x (2)"], ["x", "x (3)", "x (2)"]),                   # the same once made plain; (2) is a given name
    (["x", "x", "x (2)", "x (2)"], ["x", "x (3)", "x (2)", "x (2) (2)"]),
    (["x (2)", "x", "x"], ["x (2)", "x", "x (3)"]),
    (["", "\t", "series"], ["series", "series (2)", "series (3)"]),
    (["a\x07b", "a b", "a  b"], ["a b", "a b (2)", "a b (3)"]),
])
def test_every_series_gets_a_label_of_its_own(names, labels):
    """Endpoint labels and the ratio panel's title name series by label, so two series must
    never share one, whatever names they were given."""
    values = np.arange(1.0, 6.0)
    got = [n for n, _v in prepare([(n, values) for n in names], False, False)]
    assert got == labels and len(set(got)) == len(got)

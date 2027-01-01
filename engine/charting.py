"""Charts for the `chart` tool, drawn by the trusted parent from plain arrays.

One picture, light background, up to six series on ONE value axis. Series of different size
are made comparable by rebasing them to 100, never by a second axis; a ratio of two series
gets its own panel underneath. With `panels` every series has a panel and a value axis of its
own, one below the other over the same days, for series that no common scale could show
together. Colours are a fixed, ordered set chosen to stay apart for colour-blind readers; every
line is also named at its right-hand end, or above its own panel, so a series is never
identified by colour alone.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

MAX_SERIES = 6
DPI = 120
WIDTH_IN, HEIGHT_IN, RATIO_PANEL_IN = 10.0, 5.6, 2.0

# fixed order; a series keeps its colour whatever else is on the chart
SERIES_COLOURS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")
SURFACE, INK, INK_SECONDARY, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# with `panels`, in inches: the first panel, each of the others, the gap above those (it holds their name), and the
# margins. Six series make a picture 1,554 pixels high: below 1,568, above which a picture may be shrunk for a model
FIRST_IN, PANEL_IN, GAP_IN, TOP_IN, BOTTOM_IN = 3.2, 1.4, 0.3, 0.75, 0.5
PX = 72.0 / DPI          # one pixel, in points


class ChartError(ValueError):
    pass


def _rebased(values: np.ndarray, positive_only: bool) -> np.ndarray:
    ok = np.isfinite(values) & ((values > 0) if positive_only else (values != 0))
    if not ok.any():
        return np.full_like(values, np.nan)
    return values / values[np.flatnonzero(ok)[0]] * 100.0


def prepare(series: list[tuple[str, np.ndarray]], rebase: bool, log: bool) -> list[tuple[str, np.ndarray]]:
    """Clean copies ready to draw: non-finite values become gaps; on a log axis so do values
    that are not positive; rebasing divides by the first usable value and multiplies by 100.
    Every series gets a label of its own: a name that is already taken (two series may be given
    the same name, or names that differ only in characters that are not drawn) gets a number in
    brackets, and that numbered label is never one that another series was given as its name."""
    names = [_plain(name) or "series" for name, _values in series]
    given, used, out = set(names), set(), []
    for name, (_name, values) in zip(names, series):
        v = np.array(values, dtype=np.float64)
        v[~np.isfinite(v)] = np.nan
        if log:
            v[~(v > 0)] = np.nan
        if rebase:
            v = _rebased(v, positive_only=log)
        label, number = name, 1
        while label in used or (number > 1 and label in given):
            number += 1
            label = f"{name} ({number})"
        used.add(label)
        out.append((label, v))
    return out


def _plain(text) -> str:
    """A label as one line of printable text (names and titles come from callers)."""
    return " ".join("".join(ch if ch.isprintable() else " " for ch in str(text)).split())


def _tick_text(top: float):
    """Tick labels: in full below 10,000, compact (10K, 1.5M, 2B) on an axis that reaches it."""
    unit, div = "", 1.0
    for u, d, starts_at in (("B", 1e9, 1e9), ("M", 1e6, 1e6), ("K", 1e3, 1e4)):
        if top >= starts_at:
            unit, div = u, d
            break

    def text(v, _pos=None):
        return (format(v / div, ".4g") + unit) if unit else format(v, ",.6g")
    return text


def _value_axis(ax, values: list[np.ndarray], log: bool, bins: int = 7) -> None:
    from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter

    finite = np.concatenate([v[np.isfinite(v)] for v in values]) if values else np.empty(0)
    top = float(np.abs(finite).max()) if len(finite) else 1.0
    text = FuncFormatter(_tick_text(top))
    if not log:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=bins))
        ax.yaxis.set_major_formatter(text)
        return
    ax.set_yscale("log")
    low = float(finite.min()) if len(finite) else 1.0
    decades = np.log10(top / low) if low > 0 and top > low else 0.0
    if decades < 0.3:                                   # a narrow range: evenly spaced ticks read better
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.yaxis.set_minor_formatter(NullFormatter())
    elif decades <= 1.0:                                # label 1, 2, 3 ... 9 within the decade
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=tuple(float(k) for k in range(1, 10)), numticks=20))
        ax.yaxis.set_minor_formatter(NullFormatter())
    else:
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0), numticks=20))
        ax.yaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_formatter(text)
    ax.tick_params(axis="y", which="minor", length=0)


def _style_axis(ax, calendar: bool) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.spines["bottom"].set_linewidth(PX)
    ax.grid(True, axis="y", color=GRID, linewidth=PX, linestyle="-")
    ax.grid(False, axis="x")
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", colors=INK_SECONDARY, labelsize=9, length=3, width=PX, color=AXIS)
    ax.tick_params(axis="y", length=0)
    ax.margins(x=0.01)


def _end_labels(fig, ax, ends: list[tuple[float, str, str]]) -> None:
    """Name each line at its right-hand end. Labels that would overlap are moved apart and
    joined to their line's end by a thin leader."""
    if not ends:
        return
    fig.canvas.draw()
    to_px = ax.transData.transform
    box = ax.get_window_extent()
    gap = 16.0                                              # pixels between label baselines
    order = sorted(range(len(ends)), key=lambda i: to_px((0, ends[i][0]))[1])
    ys = [float(np.clip(to_px((0, ends[i][0]))[1], box.y0 + 6, box.y1 - 6)) for i in order]
    for k in range(1, len(ys)):                              # push upwards, then back down inside the plot
        ys[k] = max(ys[k], ys[k - 1] + gap)
    overflow = ys[-1] - (box.y1 - 6)
    if overflow > 0:
        ys = [y - overflow for y in ys]
        for k in range(len(ys) - 2, -1, -1):
            ys[k] = min(ys[k], ys[k + 1] - gap)
    from_px = fig.transFigure.inverted().transform
    for rank, i in enumerate(order):
        value, name, colour = ends[i]
        true_y = to_px((0, value))[1]
        x_fig, y_fig = from_px((box.x1 + 20, ys[rank]))
        fig.text(x_fig, y_fig, name, color=INK, fontsize=9, va="center", ha="left", parse_math=False)
        kx, ky = from_px((box.x1 + 7, ys[rank]))
        k2x, _ = from_px((box.x1 + 17, ys[rank]))
        fig.add_artist(_line(fig, [kx, k2x], [ky, ky], colour, 2 * PX))       # a short key in the line's colour
        if abs(true_y - ys[rank]) > 3:
            ax_x, ax_y = from_px((box.x1 + 1, true_y))
            fig.add_artist(_line(fig, [ax_x, kx], [ax_y, ky], AXIS, PX))


def _line(fig, xs, ys, colour, width):
    from matplotlib.lines import Line2D
    return Line2D(xs, ys, transform=fig.transFigure, color=colour, linewidth=width, solid_capstyle="round")


def load_matplotlib() -> None:
    """Import what `render_chart` draws with. Something in a first import of matplotlib keeps the frames of
    whoever asked for it, and so everything they hold, until Python next looks for unused objects. A server
    imports it before a call has loaded its tables."""
    import matplotlib.dates  # noqa: F401
    from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: F401
    from matplotlib.figure import Figure  # noqa: F401


def render_chart(path: str | Path, keys: np.ndarray, calendar: bool, series: list[tuple[str, np.ndarray]],
                 rebase: bool = False, log: bool = False, ratio: tuple[int, int] | None = None,
                 title: str | None = None, minutes: bool = False, panels: bool = False) -> dict:
    """Draw the series against their days and write a PNG. Returns {"width", "height"} in pixels.

    keys: one day key per bar (days since 1970-01-01 when `calendar`, else the store's day
    numbers). series: (name, one value per bar). ratio: positions of two series; their ratio
    (first over second, from the values as given, before rebasing) is drawn in a panel below.
    minutes: the keys are five-minute bar ends in minutes since 1970-01-01 (New York time); the
    x axis is then labelled as such. panels: each series in a panel of its own, without `rebase` and `ratio`; `log` holds
    for the panels whose values are all positive.
    """
    import matplotlib
    matplotlib.use("Agg", force=False)
    import matplotlib.dates as mdates
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator, ScalarFormatter

    if not 1 <= len(series) <= MAX_SERIES:
        raise ChartError(f"a chart shows 1 to {MAX_SERIES} series")
    keys = np.asarray(keys, dtype=np.int64)
    if any(len(v) != len(keys) for _n, v in series):
        raise ChartError("every series needs one value per bar")
    if panels and (rebase or ratio):
        raise ChartError("panels go without rebase and ratio")
    drawn = prepare(series, rebase, log and not panels)
    if not any(np.isfinite(v).any() for _n, v in drawn):
        raise ChartError("there is nothing to plot: no series has a usable value"
                         + (" (a log axis shows only positive values)" if log else ""))
    x = keys.astype("datetime64[m]") if minutes else keys.astype("datetime64[D]") if calendar else keys

    height = (TOP_IN + FIRST_IN + (len(drawn) - 1) * (GAP_IN + PANEL_IN) + BOTTOM_IN if panels else
              HEIGHT_IN + (RATIO_PANEL_IN if ratio else 0.0))
    fig = Figure(figsize=(WIDTH_IN, height), dpi=DPI, facecolor=SURFACE)
    FigureCanvasAgg(fig)
    ax_ratio = None
    if panels:
        axes, top = [], height - TOP_IN
        for i in range(len(drawn)):
            tall = PANEL_IN if i else FIRST_IN
            axes.append(fig.add_axes((0.075, (top - tall) / height, 0.9, tall / height), sharex=axes[0] if i else None))
            top -= tall + GAP_IN
    else:
        if ratio:
            grid = fig.add_gridspec(2, 1, height_ratios=[HEIGHT_IN - 1.2, RATIO_PANEL_IN], hspace=0.16)
            ax = fig.add_subplot(grid[0])
            ax_ratio = fig.add_subplot(grid[1], sharex=ax)
        else:
            ax = fig.add_subplot(111)
        fig.subplots_adjust(left=0.075, right=0.80, top=0.90 if ratio else 0.87, bottom=0.085 if ratio else 0.11)
        axes = [ax] * len(drawn)

    ends = []
    for i, (ax, (name, v)) in enumerate(zip(axes, drawn)):
        if panels or not i:
            _style_axis(ax, calendar)
        colour = SERIES_COLOURS[i]
        ax.plot(x, v, color=colour, linewidth=2 * PX, solid_joinstyle="round", solid_capstyle="round", zorder=3)
        finite = np.flatnonzero(np.isfinite(v))
        if len(finite):
            last = finite[-1]
            ax.plot([x[last]], [v[last]], marker="o", markersize=8 * PX, markerfacecolor=colour,
                    markeredgecolor=SURFACE, markeredgewidth=2 * PX, linestyle="none", zorder=4)
            ends.append((float(v[last]), name, colour))
        if panels:
            logged = log and len(finite) > 0 and bool((v[finite] > 0).all())
            _value_axis(ax, [v], logged, bins=4 if i else 7)
            note = " (log scale)" if logged else "" if len(finite) else " (no values)"
            ax.set_title(name + note, loc="left", color=INK, fontsize=9, pad=4, parse_math=False)
            if ax is not axes[-1]:
                ax.tick_params(axis="x", labelbottom=False, length=0)
    if not panels:
        _value_axis(ax, [v for _n, v in drawn], log)
        unit = []
        if rebase:
            unit.append("each series rebased to 100 at its first value")
        if log:
            unit.append("log scale")
        if unit:
            ax.set_ylabel(", ".join(unit), color=INK_SECONDARY, fontsize=9)

    bottom = ax_ratio if ax_ratio is not None else ax
    if ax_ratio is not None:
        a, b = ratio
        if not (0 <= a < len(series) and 0 <= b < len(series)) or a == b:
            raise ChartError("ratio needs the positions of two different series")
        num, den = (np.array(series[k][1], dtype=np.float64) for k in (a, b))
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.where(np.isfinite(num) & np.isfinite(den) & (den != 0), num / den, np.nan)
        _style_axis(ax_ratio, calendar)
        ax_ratio.plot(x, r, color=INK_SECONDARY, linewidth=2 * PX, solid_joinstyle="round", zorder=3)
        _value_axis(ax_ratio, [r], log=False, bins=4)
        ax_ratio.set_title(f"ratio: {drawn[a][0]} / {drawn[b][0]}", loc="left", color=INK_SECONDARY, fontsize=9, pad=4,
                           parse_math=False)
        ax.tick_params(axis="x", labelbottom=False, length=0)
    if calendar:
        locator = mdates.AutoDateLocator(minticks=4, maxticks=9)
        bottom.xaxis.set_major_locator(locator)
        bottom.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        if minutes:
            bottom.set_xlabel("five-minute bars, by bar end (New York time)", color=INK_SECONDARY, fontsize=9)
    else:
        bottom.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
        bottom.xaxis.set_major_formatter(ScalarFormatter(useOffset=False))
        bottom.set_xlabel("day number", color=INK_SECONDARY, fontsize=9)

    heading = _plain(title) if title else (drawn[0][0] if len(drawn) == 1 and not panels else "")
    if heading:
        fig.text(0.075, 1 - 0.3 / height if panels else 0.955, heading, color=INK, fontsize=12, fontweight="bold",
                 ha="left", va="center", parse_math=False)
    if not panels:                          # there each panel has its name above it
        _end_labels(fig, ax, ends)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp-{os.getpid()}")
    try:
        fig.savefig(tmp, format="png", dpi=DPI, facecolor=SURFACE)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    width, height_px = fig.canvas.get_width_height()
    return {"width": int(width), "height": int(height_px)}

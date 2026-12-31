"""Chart functions. Each one takes a table and column names and returns a Figure."""
from __future__ import annotations

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator

from filters import label

INK, MUTED, GRID, SURFACE = "#191919", "#5f6670", "#e4e8ee", "#ffffff"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
RAMP = ["#84b9f3", "#519ced", "#257de0", "#1757ac", "#0e3d7e"]
MAIN, ACCENT, OTHER = SERIES[0], SERIES[1], "#a9b0ba"
FREQ = {"Day": "D", "Week": "W-SUN", "Month": "MS"}
BIN_STEP = {"mag": 0.1}  # magnitudes are reported in steps of 0.1

sns.set_theme(style="white", rc={
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "font.size": 11, "axes.titlesize": 14, "axes.labelsize": 11.5, "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5, "legend.fontsize": 10.5, "legend.title_fontsize": 10.5,
})
thousands = FuncFormatter(lambda v, _: f"{v:,.0f}" if float(v).is_integer() else f"{v:,.4g}")


# ----------------------------------------------------------------- helpers
def make_palette(full: pd.DataFrame, col: str) -> dict:
    """Fix each category's colour from the FULL data, so filters never repaint it."""
    s = full[col]
    if isinstance(s.dtype, pd.CategoricalDtype) and s.cat.ordered:
        names = list(s.cat.categories)
        if 3 < len(names) <= len(RAMP):
            return dict(zip(names, RAMP))
    else:
        names = list(s.value_counts().index)
    return {n: SERIES[i] if i < len(SERIES) else OTHER for i, n in enumerate(names)}


def _figure(title: str, size=(7.2, 4.6), grid: str | None = "y"):
    fig = Figure(figsize=size, dpi=130, layout="constrained")
    ax = fig.subplots()
    ax.set_title(title, loc="left", fontweight="bold", pad=12)
    sns.despine(ax=ax, left=True)
    ax.set_axisbelow(True)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.8)
    return fig, ax


def _present(df: pd.DataFrame, col: str) -> list:
    """Categories still in the data: natural order if there is one, else by size."""
    s = df[col]
    if isinstance(s.dtype, pd.CategoricalDtype):
        return [c for c in s.cat.categories if (s == c).any()]
    return list(s.value_counts().index)


def _as_text(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Plain strings, so unused categories do not leave gaps on the axis."""
    return df.assign(**{col: df[col].astype(str)})


def _wrap(names) -> list[str]:
    return [str(n).replace(" (", "\n(") for n in names]


def _legend(ax, title: str, **kwargs) -> None:
    if ax.get_legend_handles_labels()[0]:
        ax.legend(title=title, frameon=False, **kwargs)


def _date_axis(ax) -> None:
    locator = AutoDateLocator(minticks=4, maxticks=9)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(ConciseDateFormatter(locator))


# --------------------------------------------------- the 10 required charts
def pie_chart(df, col, palette):
    fig, ax = _figure(f"Share of records by {label(col).lower()}", grid=None)
    names = _present(df, col)
    counts = df[col].value_counts().reindex(names)
    wedges, _ = ax.pie(counts, colors=[palette[n] for n in names], startangle=90,
                       counterclock=False, wedgeprops={"edgecolor": SURFACE, "linewidth": 2})
    share = counts / counts.sum()
    ax.legend(wedges, [f"{n}: {s:.1%} ({c:,})" for n, s, c in zip(names, share, counts)],
              title=label(col), frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.02))
    return fig


def histogram(df, col, log=False):
    fig, ax = _figure(f"Distribution of {label(col).lower()}")
    values = df[col].dropna()
    step = BIN_STEP.get(col)
    if step:
        bins = np.arange(values.min() - step / 2, values.max() + step, step)
    else:
        bins = min(40, max(8, int(np.sqrt(len(values)))))
    sns.histplot(values, bins=bins, color=MAIN, edgecolor=SURFACE, linewidth=1, alpha=1, ax=ax)
    median = values.median()
    ax.axvline(median, color=ACCENT, linewidth=2, label=f"Median: {median:,.4g}")
    if log:
        ax.set_yscale("log")
    ax.yaxis.set_major_formatter(thousands)
    ax.set(xlabel=label(col), ylabel="Number of records" + (" (log scale)" if log else ""))
    _legend(ax, None, loc="upper right")
    return fig


def line_chart(df, date, freq="Month"):
    fig, ax = _figure(f"Number of records per {freq.lower()}", size=(14.6, 4.4))
    counts = df.set_index(date).resample(FREQ[freq]).size()
    ax.plot(counts.index, counts, color=MAIN, linewidth=2,
            marker="o" if len(counts) <= 60 else None, markersize=6)
    average = counts.mean()
    ax.axhline(average, color=ACCENT, linewidth=1.5, linestyle="--",
               label=f"Average: {average:,.0f}")
    if len(counts) > 1:
        peak = counts.idxmax()
        ax.annotate(f"Peak: {counts.max():,}", (peak, counts.max()), xytext=(10, -2),
                    textcoords="offset points", fontweight="bold")
    ax.set_ylim(0, counts.max() * 1.12)
    _date_axis(ax)
    ax.yaxis.set_major_formatter(thousands)
    ax.set(xlabel="Date", ylabel="Number of records")
    _legend(ax, None, loc="upper right")
    return fig


def bar_chart(df, category, value, top=10):
    """Average value for the categories that have the most records."""
    names = df[category].value_counts().head(top).index
    names = [n for n in names if (df[category] == n).any()]
    means = df[df[category].isin(names)].groupby(category, observed=True)[value].mean()
    means = means.sort_values(ascending=False)
    fig, ax = _figure(f"Average {label(value).lower()} by {label(category).lower()}", grid="x")
    sns.barplot(x=means.to_numpy(), y=means.index.astype(str), color=MAIN, saturation=1,
                width=0.7, ax=ax)
    ax.bar_label(ax.containers[0], fmt="{:,.3g}" if means.abs().max() < 100 else "{:,.0f}",
                 padding=4, color=INK, fontsize=10.5)
    ax.margins(x=0.12)
    ax.set(xlabel=f"Average {label(value).lower()}", ylabel=label(category))
    return fig


def scatter_plot(df, x, y, hue, palette):
    fig, ax = _figure(f"{label(y)} against {label(x).lower()}", grid="both")
    names = _present(df, hue)
    data = _as_text(df.sample(frac=1, random_state=0), hue)  # shuffle: no group hides another
    sns.scatterplot(data=data, x=x, y=y, hue=hue, hue_order=[str(n) for n in names],
                    palette={str(k): v for k, v in palette.items() if k in names},
                    s=26, alpha=0.55, linewidth=0.3, edgecolor=SURFACE, ax=ax)
    ax.set(xlabel=label(x), ylabel=label(y))
    _legend(ax, label(hue), loc="upper right")
    return fig


def _grouped(kind, title, df, category, value, palette):
    fig, ax = _figure(title)
    names = _present(df, category)[:8]
    data = _as_text(df[df[category].isin(names)], category)
    order = [str(n) for n in names]
    colors = {str(k): v for k, v in palette.items() if k in names}
    common = dict(data=data, x=category, y=value, order=order, hue=category,
                  hue_order=order, palette=colors, saturation=1, legend=False, ax=ax)
    if kind == "box":
        sns.boxplot(**common, width=0.55, linewidth=1.3, linecolor=INK,
                    flierprops={"markersize": 3, "alpha": 0.4})
    else:
        sns.violinplot(**common, cut=0, density_norm="width", inner="quart",
                       linewidth=1.2, linecolor=INK)
    ax.set_xticks(range(len(names)), _wrap(names))
    ax.yaxis.set_major_formatter(thousands)
    ax.set(xlabel=label(category), ylabel=label(value))
    return fig


def box_plot(df, category, value, palette):
    title = f"Spread of {label(value).lower()} by {label(category).lower()}"
    return _grouped("box", title, df, category, value, palette)


def violin_plot(df, category, value, palette):
    title = f"Density of {label(value).lower()} by {label(category).lower()}"
    return _grouped("violin", title, df, category, value, palette)


def heatmap(df, columns):
    columns = [c for c in columns if df[c].nunique() > 1]
    fig, ax = _figure("Correlation between numerical columns", size=(14.6, 6.8), grid=None)
    corr = df[columns].corr().rename(index=label, columns=label)
    hide = np.triu(np.ones_like(corr, dtype=bool), k=1)
    cmap = sns.blend_palette(["#1757ac", "#84b9f3", "#efefef", "#f3a3a3", "#c22f30"], as_cmap=True)
    sns.heatmap(corr, mask=hide, vmin=-1, vmax=1, cmap=cmap, annot=True, fmt=".2f",
                annot_kws={"size": 10}, linewidths=2, linecolor=SURFACE,
                cbar_kws={"label": "Pearson correlation"}, ax=ax)
    ax.set(xlabel="Feature", ylabel="Feature")
    ax.set_xticks(ax.get_xticks(), ax.get_xticklabels(), rotation=30, ha="right")
    return fig


def area_chart(df, date, category, palette):
    fig, ax = _figure(f"Cumulative records by {label(category).lower()}", size=(14.6, 4.4))
    names = _present(df, category)
    daily = (df.groupby([df[date].dt.floor("D"), category], observed=True).size()
             .unstack(fill_value=0).reindex(columns=names, fill_value=0))
    daily = daily.reindex(pd.date_range(daily.index.min(), daily.index.max()), fill_value=0)
    total = daily.cumsum()
    ax.stackplot(total.index, total.T.to_numpy(), labels=[str(n) for n in names],
                 colors=[palette[n] for n in names], edgecolor=SURFACE, linewidth=1)
    _date_axis(ax)
    ax.yaxis.set_major_formatter(thousands)
    ax.set(xlabel="Date", ylabel="Cumulative records")
    _legend(ax, label(category), loc="upper left")
    return fig


def count_plot(df, category, top=10):
    counts = df[category].value_counts().head(top)
    counts = counts[counts > 0]
    order = [str(n) for n in counts.index]
    title = f"Number of records by {label(category).lower()}"
    fig, ax = _figure(title, grid="x")
    data = _as_text(df[df[category].isin(counts.index)], category)
    sns.countplot(data=data, y=category, order=order, color=MAIN, saturation=1, width=0.7, ax=ax)
    ax.bar_label(ax.containers[0], fmt="{:,.0f}", padding=4, color=INK, fontsize=10.5)
    ax.margins(x=0.12)
    ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
    ax.xaxis.set_major_formatter(thousands)
    ax.set(xlabel="Number of records", ylabel=label(category))
    return fig


# ------------------------------------------------------------ bonus charts
def bubble_map(df, hue, palette):
    """Longitude and latitude as x and y; bubble area grows with magnitude."""
    fig, ax = _figure("Where earthquakes happen (bubble size = magnitude)",
                      size=(14.6, 7), grid="both")
    size = lambda mag: 5 * 2.6 ** (np.asarray(mag, dtype=float) - 4.5)
    data = df.sort_values("mag", ascending=False)  # small bubbles on top of big ones
    ax.scatter(data["longitude"], data["latitude"], s=size(data["mag"]),
               c=data[hue].astype(object).map(palette).tolist(), alpha=0.55, linewidth=0.3,
               edgecolor=SURFACE)
    for name in _present(df, hue):
        ax.scatter([], [], s=60, color=palette[name], label=str(name))
    for mag in (5, 6, 7, 8):
        ax.scatter([], [], s=size(mag), color=OTHER, label=f"Magnitude {mag}")
    ax.set(xlim=(-180, 180), ylim=(-90, 90), xlabel=label("longitude"), ylabel=label("latitude"))
    ax.set_xticks(range(-180, 181, 60))
    ax.set_yticks(range(-90, 91, 30))
    _legend(ax, None, loc="center left", bbox_to_anchor=(1, 0.5), labelspacing=1.1)
    return fig


def funnel_chart(df, value="mag", steps=(4.5, 5, 6, 7, 8)):
    """Each stage is a subset of the one above it."""
    counts = [int((df[value] >= s).sum()) for s in steps]
    fig, ax = _figure(f"How many records reach each {label(value).lower()}", grid=None)
    widest = max(counts) or 1
    for i, n in enumerate(counts):
        ax.barh(i, n, left=-n / 2, height=0.72, color=RAMP[min(i, len(RAMP) - 1)])
        ax.text(widest * 0.56, i, f"{n:,}  ({n / widest:.2%})", va="center", color=INK)
    ax.set_yticks(range(len(steps)), [f"{s:g} or more" for s in steps])
    ax.invert_yaxis()
    ax.set_xlim(-widest * 0.52, widest * 0.95)
    ax.set_xticks([])
    ax.set(xlabel="Number of records (bar width)", ylabel=label(value))
    return fig


def pair_plot(df, columns, hue, palette, sample=500):
    data = df.sample(min(sample, len(df)), random_state=0)
    n = len(columns)
    fig = Figure(figsize=(14.6, 9.5), dpi=110, layout="constrained")
    fig.suptitle(f"Pairwise relationships (random sample of {len(data):,} records)",
                 x=0.01, ha="left", fontweight="bold", fontsize=14)
    axes = fig.subplots(n, n, sharex="col")
    colors = data[hue].astype(object).map(palette).tolist()
    for r, y in enumerate(columns):
        for c, x in enumerate(columns):
            ax = axes[r, c]
            if r == c:
                ax.hist(data[x].dropna(), bins=20, color=MAIN, edgecolor=SURFACE)
            else:
                ax.scatter(data[x], data[y], s=12, c=colors, alpha=0.6, linewidth=0)
            sns.despine(ax=ax)
            ax.set_xlabel(label(x) if r == n - 1 else "")
            ax.set_ylabel(("Count" if r == c else label(y)) if c == 0 or r == c else "")
    for name in _present(data, hue):
        axes[0, 0].scatter([], [], color=palette[name], label=str(name))
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, title=label(hue), frameon=False, loc="outside lower center", ncols=6)
    return fig

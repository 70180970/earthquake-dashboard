"""Global Earthquake Dashboard. Run with: streamlit run app.py"""
from html import escape
from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st

import charts
import filters
from filters import label

DATA_DIR = Path(__file__).parent / "data"
# Preferred column for each role. If a dataset lacks it, the first suitable one is used.
DEFAULTS = {"measure": "mag", "second": "depth", "box": "nst",
            "group": "region", "colour": "depth_class", "box_group": "mag_class"}
CSS = """
<style>
.block-container {padding-top: 2.6rem; max-width: 1500px;}
.kpis {display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
       gap: 12px; margin: 6px 0 10px;}
.kpi {background: #fff; border: 1px solid #e4e8ee; border-radius: 10px; padding: 14px 16px;}
.kpi span {display: block; font-size: .86rem; color: #5f6670;}
.kpi b {display: block; font-size: 1.6rem; line-height: 1.35; color: #191919;}
</style>
"""


@st.cache_data(show_spinner="Loading and cleaning data...")
def load(path: str, modified: float):
    """`modified` is part of the cache key, so a changed file is read again."""
    return filters.load_data(path)


def pick(options: list, role: str, position: int = 0):
    if DEFAULTS[role] in options:
        return DEFAULTS[role]
    return options[min(position, len(options) - 1)] if options else None


def reset_filters():
    """New widget keys make every control start again from its default."""
    st.session_state.version = st.session_state.get("version", 0) + 1


# ----------------------------------------------------------------- sidebar
def sidebar_filters(df, schema, key):
    """Draw the filters and return the rows that pass all of them."""
    out = df
    st.sidebar.header("Filters")
    st.sidebar.button("Reset all filters", on_click=reset_filters, width="stretch",
                      type="primary")

    keyword = st.sidebar.text_input("Search", key=key("search"), placeholder="e.g. Pakistan")
    out = filters.filter_search(out, keyword)

    if schema.date:
        first, last = df[schema.date].min().date(), df[schema.date].max().date()
        chosen = st.sidebar.date_input("Date range", (first, last), first, last, key=key("date"))
        if len(chosen) == 2:
            out = filters.filter_dates(out, schema.date, *chosen)
        else:
            st.sidebar.caption("Pick an end date to apply the date filter.")

    dropdown = pick(schema.small, "box_group")
    if dropdown:
        options = ["All"] + sorted_values(df, dropdown)
        choice = st.sidebar.selectbox(label(dropdown), options, key=key("category"))
        out = filters.filter_values(out, dropdown, [] if choice == "All" else [choice])

    colour = pick(schema.small, "colour", 1)
    for col in dict.fromkeys([pick(schema.category, "group"), colour]):
        if col and col != dropdown:
            chosen = st.sidebar.multiselect(label(col), sorted_values(df, col),
                                            key=key(f"multi_{col}"), placeholder="All")
            out = filters.filter_values(out, col, chosen)

    for col in dict.fromkeys([pick(schema.numeric, "measure"), pick(schema.numeric, "second", 1)]):
        if col:
            out = range_slider(df, out, col, key)
    with st.sidebar.expander("Filter by another column"):
        col = st.selectbox("Numerical column", ["None"] + schema.numeric, key=key("extra"),
                           format_func=lambda c: c if c == "None" else label(c))
        if col != "None":
            out = range_slider(df, out, col, key, extra=True)
    return out


def sorted_values(df, col):
    if isinstance(df[col].dtype, pd.CategoricalDtype):
        return [c for c in df[col].cat.categories if (df[col] == c).any()]
    return sorted(df[col].unique(), key=str)


def range_slider(df, out, col, key, extra=False):
    low, high = float(df[col].min()), float(df[col].max())
    place = st if extra else st.sidebar
    chosen = place.slider(label(col), low, high, (low, high),
                          key=key(f"range_{col}{'_extra' if extra else ''}"))
    # The untouched slider must not drop rows that have no value in this column.
    return out if chosen == (low, high) else filters.filter_range(out, col, *chosen)


def sidebar_columns(schema, key):
    """Let the viewer choose which columns the charts use."""
    roles = [("measure", "Main number", schema.numeric, 0),
             ("second", "Second number", schema.numeric, 1),
             ("box", "Box plot number", schema.numeric, 2),
             ("group", "Compare groups by", schema.category, 0),
             ("colour", "Colour by", schema.small, 1),
             ("box_group", "Box plot groups", schema.small, 0)]
    chosen = {}
    with st.sidebar.expander("Chart columns"):
        for role, text, options, position in roles:
            default = options.index(pick(options, role, position))
            chosen[role] = st.selectbox(text, options, default, format_func=label, key=key(role))
        chosen["log"] = st.checkbox("Log scale on histogram", key=key("log"))
    return chosen


# -------------------------------------------------------------- page parts
def show_kpis(view, schema, col):
    main, second = col["measure"], col["second"]
    cards = [("Total records", f"{len(view):,}", "after filters")]
    for c in dict.fromkeys([main, second]):
        cards.append((f"Average {label(c).lower()}", f"{view[c].mean():,.2f}",
                      f"median {view[c].median():,.2f}"))
    for c in dict.fromkeys([main, second]):
        if view[c].notna().any():
            row = view.loc[view[c].idxmax()]
            where = str(row.get("place", row[col["group"]]))
            cards.append((f"Highest {label(c).lower()}", f"{view[c].max():,.4g}", where))
    for c in dict.fromkeys([main, second]):
        if view[c].notna().any():
            lowest = view[c].min()
            cards.append((f"Lowest {label(c).lower()}", f"{lowest:,.4g}",
                          f"{(view[c] == lowest).sum():,} record(s)"))
    if schema.date:
        days = view[schema.date].dt.floor("D").value_counts()
        cards.append(("Busiest day", f"{days.index[0]:%d %b %Y}", f"{days.iloc[0]:,} records"))
    body = "".join(f"<div class='kpi'><span>{escape(a)}</span><b>{escape(b)}</b>"
                   f"<span>{escape(c)}</span></div>" for a, b, c in cards)
    st.markdown(f"<div class='kpis'>{body}</div>", unsafe_allow_html=True)


def show_findings(view):
    """Plain-language findings, recalculated from the filtered rows."""
    regions = view["region"].value_counts()
    months = view["time"].dt.to_period("M").value_counts()
    strong = (view["mag"] >= 6).sum()
    st.markdown(
        f"- **{escape(regions.index[0])}** has the most earthquakes in this selection: "
        f"{regions.iloc[0]:,}, or {regions.iloc[0] / len(view):.0%} of the total.\n"
        f"- The busiest month is **{months.index[0]:%B %Y}** with {months.iloc[0]:,} earthquakes.\n"
        f"- **{(view['depth'] < 70).mean():.0%}** are shallow (less than 70 km deep).\n"
        f"- Only **{strong:,}** ({strong / len(view):.1%}) reach magnitude 6 or more.\n"
        f"- **{view['depth'].eq(10).mean():.0%}** are listed at exactly 10 km. That is a default "
        f"value used when depth cannot be calculated, so read depth averages with care."
    )


def draw(place, func, *args, **kwargs):
    with place.container(border=True):
        # Rendering at a fixed resolution is faster than st.pyplot's default.
        image = BytesIO()
        func(*args, **kwargs).savefig(image, format="png", dpi=110)
        st.image(image, width="stretch")


def show_charts(view, schema, col, palettes):
    measure, second, group = col["measure"], col["second"], col["group"]
    colour, box_group = col["colour"], col["box_group"]

    if schema.date:
        st.header("Trends over time")
        freq = filters.best_frequency(view, schema.date)
        draw(st, charts.line_chart, view, schema.date, freq)
        draw(st, charts.area_chart, view, schema.date, colour, palettes[colour])

    st.header("Comparing categories")
    left, right = st.columns(2)
    draw(left, charts.count_plot, view, group)
    draw(right, charts.bar_chart, view, group, second)
    left, right = st.columns(2)
    draw(left, charts.pie_chart, view, colour, palettes[colour])
    if measure == "mag":
        draw(right, charts.funnel_chart, view)

    st.header("Distributions")
    left, right = st.columns(2)
    draw(left, charts.histogram, view, measure, log=col["log"])
    draw(right, charts.violin_plot, view, colour, measure, palettes[colour])
    left, right = st.columns(2)
    draw(left, charts.box_plot, view, box_group, col["box"], palettes[box_group])
    draw(right, charts.scatter_plot, view, second, measure, colour, palettes[colour])

    st.header("Relationships and location")
    if {"longitude", "latitude", "mag"} <= set(view.columns):
        draw(st, charts.bubble_map, view, colour, palettes[colour])
    usable = [c for c in schema.numeric if view[c].nunique() > 1]
    if len(usable) > 1:
        draw(st, charts.heatmap, view, usable[:14])
    pair = [c for c in dict.fromkeys([measure, second, col["box"], *usable]) if c in usable][:4]
    if len(pair) > 1:
        draw(st, charts.pair_plot, view, pair, colour, palettes[colour])
    else:
        st.info("The heatmap and pair plot need at least two different records.")


def show_data(raw, df, view, log):
    st.header("Data and cleaning")
    with st.expander(f"Cleaning steps: {len(raw):,} raw rows to {len(df):,} clean rows"):
        st.dataframe(log, hide_index=True, width="stretch")
    with st.expander("Filtered records"):
        st.dataframe(view, hide_index=True, width="stretch")
        st.download_button("Download as CSV", view.to_csv(index=False).encode("utf-8"),
                           "filtered_data.csv", "text/csv")


def main():
    st.set_page_config("Global Earthquake Dashboard", "🌍", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)

    files = sorted(DATA_DIR.glob("*.csv"))
    if not files:
        st.error("No CSV file found in the data folder.")
        st.stop()
    path = files[0]
    if len(files) > 1:
        path = st.sidebar.selectbox("Dataset", files, format_func=lambda p: p.name)

    raw, df, log = load(str(path), path.stat().st_mtime)
    schema = filters.detect_schema(df)
    if len(schema.numeric) < 2 or not schema.small:
        st.error("This dataset needs at least 2 numerical columns and 1 category with 2 to 6 values.")
        st.stop()

    is_quake = "mag_class" in df
    st.title("Global Earthquake Dashboard" if is_quake else f"Dashboard: {path.name}")
    if is_quake:
        st.write(f"Earthquakes of magnitude 4.5 and above, recorded worldwide from "
                 f"{df['time'].min():%d %B %Y} to {df['time'].max():%d %B %Y}. Source: USGS "
                 "Earthquake Catalog. Use the filters on the left; every chart updates together.")

    version = st.session_state.get("version", 0)
    key = lambda name: f"{path.name}|{version}|{name}"
    view = sidebar_filters(df, schema, key)
    col = sidebar_columns(schema, key)
    if view.empty:
        st.warning("No records match these filters. Change a filter or reset them all.")
        st.stop()

    show_kpis(view, schema, col)
    if is_quake:
        with st.container(border=True):
            st.subheader("Key findings")
            show_findings(view)
    palettes = {c: charts.make_palette(df, c) for c in schema.small}
    show_charts(view, schema, col, palettes)
    show_data(raw, df, view, log)


main()

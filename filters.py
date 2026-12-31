"""Loading, cleaning and filtering. No Streamlit code lives here."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

# Readable names for known columns. Unknown columns fall back to a tidied name.
LABELS = {
    "time": "Time (UTC)", "mag": "Magnitude", "depth": "Depth (km)",
    "latitude": "Latitude (°)", "longitude": "Longitude (°)",
    "nst": "Stations used", "gap": "Azimuthal gap (°)",
    "dmin": "Nearest station (°)", "rms": "Travel-time residual (s)",
    "horizontalError": "Horizontal error (km)", "depthError": "Depth error (km)",
    "magError": "Magnitude error", "magNst": "Stations for magnitude",
    "region": "Region", "depth_class": "Depth class", "mag_class": "Magnitude class",
    "mag_family": "Magnitude method", "depth_type": "Depth type",
    "magType": "Magnitude type code", "net": "Reporting network",
}

US_STATES = {
    "Alaska", "California", "CA", "Nevada", "Oregon", "Washington", "Idaho", "Montana",
    "Wyoming", "Utah", "Colorado", "New Mexico", "Texas", "Oklahoma", "Kansas",
    "Hawaii", "Louisiana", "Arizona", "Tennessee", "Missouri", "Arkansas", "Maine",
}
REGION_FIXES = {
    "Burma (Myanmar)": "Myanmar", "Burma": "Myanmar", "MX": "Mexico",
    "Fiji Islands": "Fiji", "Philippine Islands": "Philippines",
    "Federated States of Micronesia": "Micronesia", "Western Australia": "Australia",
    "North Island of New Zealand": "New Zealand", "Mariana Islands": "Northern Mariana Islands",
}
# A zero in these columns cannot be a real measurement, so it means "not recorded".
ZERO_MEANS_MISSING = ["nst", "magNst", "magError", "horizontalError", "rms"]
MAX_FILL_SHARE = 0.05  # only fill a numeric column when at most 5% is missing


@dataclass
class Schema:
    """Which columns can play which role. Detected from the data itself."""
    date: str | None = None
    numeric: list[str] = field(default_factory=list)
    category: list[str] = field(default_factory=list)  # usable for comparing groups
    small: list[str] = field(default_factory=list)     # 2 to 6 values: usable as colours


def label(column: str) -> str:
    return LABELS.get(column, column.replace("_", " ").strip().capitalize())


# ---------------------------------------------------------------- cleaning
def clean_region(place: pd.Series) -> pd.Series:
    """'165 km SSE of Vilyuchinsk, Russia' -> 'Russia'."""
    compass = r"(?:north|south|east|west|northeast|northwest|southeast|southwest)"
    region = place.str.rsplit(",", n=1).str[-1].str.strip()
    # Lower-case directions describe a position; capitalised ones ("South Africa") are names.
    region = (
        region.str.replace(r"^\d{4}\s+", "", regex=True)
        .str.replace(r"\s+Earthquake$", "", regex=True)
        .str.replace(r"\s+region$", "", regex=True)
        .str.replace(rf"^(?:off |near )?(?:the )?(?:{compass} )?(?:coast )?of (?:the )?", "", regex=True)
        .str.replace(r"^(?:(?:north|south|east|west)(?:ern|east|west)?|central|Southern|Western)"
                     r"\s+(?:central\s+)?", "", regex=True)
        .str.strip()
    )
    region = region.replace(REGION_FIXES)
    return region.mask(region.isin(US_STATES), "United States")


def _parse_dates(df: pd.DataFrame) -> list[str]:
    """Convert text columns that really hold dates. Returns the converted names."""
    converted = []
    for col in df.select_dtypes(include=["object", "string"]).columns:
        sample = df[col].dropna().head(200)
        # Require a digit-separator-digit pattern so IDs and names are not read as dates.
        if sample.empty or sample.astype(str).str.contains(r"\d[-/]\d").mean() < 0.9:
            continue
        if pd.to_datetime(sample, errors="coerce", utc=True, format="mixed").notna().mean() < 0.9:
            continue
        parsed = pd.to_datetime(df[col], errors="coerce", utc=True, format="mixed")
        df[col] = parsed.dt.tz_localize(None)
        converted.append(col)
    return converted


def _add_earthquake_columns(df: pd.DataFrame) -> pd.DataFrame:
    df["region"] = clean_region(df["place"])
    df["depth_class"] = pd.cut(
        df["depth"], [-np.inf, 70, 300, np.inf], right=False, ordered=True,
        labels=["Shallow (<70 km)", "Intermediate (70-300 km)", "Deep (300+ km)"],
    )
    df["mag_class"] = pd.cut(
        df["mag"], [-np.inf, 5, 6, 7, 8, np.inf], right=False, ordered=True,
        labels=["Light (<5)", "Moderate (5-5.9)", "Strong (6-6.9)", "Major (7-7.9)", "Great (8+)"],
    )
    code = df["magType"].str.lower()
    df["mag_family"] = np.select(
        [code.str.startswith("mw"), code.eq("mb")],
        ["Moment (Mw)", "Body wave (mb)"], default="Other",
    )
    # Exactly 10 km is the value analysts assign when depth cannot be resolved.
    df["depth_type"] = np.where(df["depth"].eq(10), "Default 10 km", "Calculated")
    return df


def clean_data(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean any table; run the earthquake steps only if those columns exist.

    Returns the clean table and a log with one line per step.
    """
    df, log = raw.copy(), []

    def note(step: str, affected: int, detail: str) -> None:
        log.append({"Step": step, "Affected": int(affected), "Detail": detail})

    df.columns = df.columns.str.strip()
    text = df.select_dtypes(include=["object", "string"]).columns
    changed = 0
    for col in text:
        stripped = df[col].str.strip().replace("", np.nan)
        changed += int((stripped.fillna("") != df[col].fillna("")).sum())
        df[col] = stripped
    note("Trim text", changed, "Cells with extra spaces")

    before = len(df)
    df = df.drop_duplicates()
    if "id" in df:
        df = df.drop_duplicates("id", keep="last")
    note("Remove duplicates", before - len(df), "Repeated rows or event IDs")

    dates = _parse_dates(df)
    note("Parse dates", len(dates), f"Columns converted: {', '.join(dates) or 'none'}")

    is_quake = {"time", "mag", "depth", "place", "magType", "type"} <= set(df.columns)
    if is_quake:
        before = len(df)
        df = df[df["type"].eq("earthquake")]
        note("Keep earthquakes only", before - len(df), "Landslides and other event types removed")

        before = len(df)
        df = df.dropna(subset=["time", "mag", "depth", "place"])
        note("Drop unusable rows", before - len(df), "Missing time, magnitude, depth or place")

        zero_cols = [c for c in ZERO_MEANS_MISSING if c in df]
        zeros = int(df[zero_cols].eq(0).sum().sum())
        df[zero_cols] = df[zero_cols].replace(0, np.nan)
        note("Zeros to missing", zeros, "A zero here means 'not recorded'")

    numeric = df.select_dtypes("number").columns
    share = df[numeric].isna().mean()
    fill = [c for c in numeric if 0 < share[c] <= MAX_FILL_SHARE]
    filled = int(df[fill].isna().sum().sum())
    df[fill] = df[fill].fillna(df[fill].median())
    note("Fill numeric gaps", filled, f"Median used in: {', '.join(fill) or 'none'}")

    text = df.select_dtypes(include=["object", "string"]).columns
    gaps = int(df[text].isna().sum().sum())
    df[text] = df[text].fillna("Unknown")
    note("Fill text gaps", gaps, "Replaced with 'Unknown'")

    if is_quake:
        raw_regions = df["place"].str.rsplit(",", n=1).str[-1].str.strip().nunique()
        df = _add_earthquake_columns(df)
        note("Standardise regions", raw_regions - df["region"].nunique(),
             f"{raw_regions} spellings merged into {df['region'].nunique()} regions")
        note("Add columns", 5, "region, depth_class, mag_class, mag_family, depth_type")

    return df.reset_index(drop=True), pd.DataFrame(log)


def load_data(path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return raw data, clean data and the cleaning log."""
    raw = pd.read_csv(path)
    clean, log = clean_data(raw)
    return raw, clean, log


def detect_schema(df: pd.DataFrame) -> Schema:
    dates = list(df.select_dtypes("datetime").columns)
    numeric = [
        c for c in df.select_dtypes("number").columns
        if df[c].nunique() > 1 and c.lower() != "id" and not c.lower().endswith("_id")
    ]
    categories = []
    for col in df.select_dtypes(include=["object", "string", "category", "bool"]).columns:
        n = df[col].nunique()
        if 2 <= n <= max(20, min(200, len(df) * 0.05)):
            categories.append(col)
    small = [c for c in categories if df[c].nunique() <= 6]
    return Schema("time" if "time" in dates else (dates[0] if dates else None),
                  numeric, categories, small)


# --------------------------------------------------------------- filtering
def filter_dates(df: pd.DataFrame, col: str | None, start, end) -> pd.DataFrame:
    """Both end dates are included."""
    if col is None or start is None or end is None:
        return df
    stop = pd.Timestamp(end) + pd.Timedelta(days=1)
    return df[(df[col] >= pd.Timestamp(start)) & (df[col] < stop)]


def filter_values(df: pd.DataFrame, col: str | None, values: list) -> pd.DataFrame:
    """An empty selection means 'no filter'."""
    return df if col is None or not values else df[df[col].isin(values)]


def filter_range(df: pd.DataFrame, col: str, low: float, high: float) -> pd.DataFrame:
    return df[df[col].between(low, high)]


def filter_search(df: pd.DataFrame, keyword: str) -> pd.DataFrame:
    """Keep rows where any text column contains the keyword (case ignored)."""
    keyword = keyword.strip()
    if not keyword:
        return df
    hit = pd.Series(False, index=df.index)
    for col in df.select_dtypes(include=["object", "string", "category"]).columns:
        hit |= df[col].astype(str).str.contains(keyword, case=False, regex=False)
    return df[hit]


def best_frequency(df: pd.DataFrame, date: str) -> str:
    """Daily, weekly or monthly, depending on how long the selected period is."""
    days = (df[date].max() - df[date].min()).days
    return "Day" if days <= 45 else "Week" if days <= 200 else "Month"

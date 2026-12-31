# Global Earthquake Dashboard

An interactive dashboard of every earthquake of magnitude 4.5 and above recorded worldwide from 1 January 2025 to 31 December 2026. It answers three questions: where do earthquakes happen most, how does activity change over time, and how do depth and magnitude relate?

**Live dashboard:** https://earthquake-dashboard-70180970.streamlit.app/

## Install and run

You need Python 3.11 or newer. Open a terminal in this folder:

```
python -m venv .venv
.venv\Scripts\activate          # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The dashboard opens at http://localhost:8501.

## Dataset

| | |
|---|---|
| Name | USGS Earthquake Catalog (ANSS ComCat) |
| Source | https://earthquake.usgs.gov/earthquakes/search/ |
| Exact download | https://earthquake.usgs.gov/fdsnws/event/1/query.csv?starttime=2025-01-01&endtime=2027-01-01&minmagnitude=4.5&orderby=time-asc |
| License | US public domain ([USGS copyright policy](https://www.usgs.gov/information-policies-and-instructions/copyrights-and-credits)) |
| File | `data/query.csv` (original file name) |
| Size | 16,391 rows, 22 columns |
| Downloaded | 31 December 2026, so the last day is incomplete |

USGS keeps revising its catalog, so a new download may differ slightly.

## Data cleaning

| Problem | What was done |
|---|---|
| 3 landslides among the earthquakes | Removed, leaving 16,388 rows |
| Dates stored as text | Converted to date-time (UTC) |
| 10 zeros that mean "not recorded" | Changed to missing |
| 239 missing numerical values (including those zeros) | Filled with the column median |
| Place names in many styles ("165 km SSE of Vilyuchinsk, Russia", "south of the Fiji Islands", "Burma (Myanmar)") | 254 spellings merged into 188 regions |
| Duplicates | Checked by row and event ID; none found |

Five columns were added: region, depth class, magnitude class, magnitude method and depth type.

## Main insights

1. **One earthquake changed the whole trend.** July 2025 had 1,321 earthquakes, against a monthly average of 683. The cause was the magnitude 8.8 Kamchatka earthquake in Russia on 29 July, the strongest in the data. The next day alone had 422 earthquakes.
2. **Russia ranks first because of that event.** It has 2,298 earthquakes, and 1,038 of them came in the 31 days from 29 July 2025. Indonesia (1,753) and Japan (1,166) follow.
3. **Most earthquakes are shallow.** 80% are less than 70 km deep and only 4% are deeper than 300 km. Fiji is the exception, with an average depth of 443 km.
4. **Strong earthquakes are rare.** About 25% reach magnitude 5, 1.7% reach magnitude 6, and only 31 of 16,388 reach magnitude 7.
5. **Depth does not predict magnitude.** Their correlation is close to zero (-0.04).

**Limitation:** 51% of the records are listed at exactly 10 km. This is a default used when depth cannot be calculated, so average depths are approximate.

## Features

- **Charts:** pie, histogram, line, bar, scatter, box, heatmap, area, count and violin, plus three bonus charts (bubble map, funnel, pair plot).
- **Filters:** search, date range, category dropdown, two multi-selects, range sliders and a reset button. Every filter updates every chart.
- **Chart columns:** the sidebar lets you change which columns the charts use.
- **Other datasets:** put another CSV in `data/` and choose it in the sidebar. Column types are detected automatically. It needs at least two numerical columns and one category with 2 to 6 values.

## Project structure

```
dashboard_project/
|-- data/query.csv            original dataset
|-- notebooks/analysis.ipynb  exploratory data analysis
|-- .streamlit/config.toml    colour theme
|-- app.py                    dashboard layout and controls
|-- charts.py                 chart functions
|-- filters.py                loading, cleaning and filter functions
|-- requirements.txt
|-- README.md
```

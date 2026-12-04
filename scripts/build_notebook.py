"""Generates notebooks/flight_delay_analysis.ipynb (12 monthly files, ~7M flights)."""
import nbformat as nbf
from pathlib import Path

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Predicting U.S. Domestic Flight Arrival Delays: a full year of flights
**Module:** 6COSC017C-n Machine Learning and Data Analytics · Coursework 1 · Student ID 00017497

**Question.** Using only information that is available *before departure*, can we estimate the probability that a U.S. domestic flight will arrive **15 minutes or more late**? This is the U.S. DOT's official definition of a delayed flight (`ARR_DEL15`).

**Data sources (joined in Section 1):**
1. U.S. Bureau of Transportation Statistics (BTS), *Reporting Carrier On-Time Performance*: **12 monthly files**, one for each calendar month (Jan–Mar 2025, Oct–Dec 2025, Apr–Sep 2026). Public-domain U.S. Government data.
2. OurAirports `airports.csv`: airport coordinates, elevation, state and size. Public domain.
3. BTS carrier lookup table (`L_UNIQUE_CARRIERS`): carrier names.

**Structure:** 1 Load · 2 EDA · 3 Data preparation · 4 Model training and tuning · 5 Evaluation on the held-out test set · 6 Save artefacts for the Streamlit app.
""")

code(r"""
# --- Setup -------------------------------------------------------------------
import sys, json, time, gc, warnings
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from src.features import (load_flights, load_airports, clean_flights, join_airports, add_schedule_features,
                          add_lag_features, compact, temporal_split, CARRIER_NAMES, TARGET, NUMERIC_FEATURES,
                          LOW_CARD_CATEGORICAL, HIGH_CARD_CATEGORICAL, ALL_FEATURES, LAG_FEATURES, RAW_DIR, EXT_DIR)
from src.modeling import make_pipeline, make_preprocessor, evaluate, best_f1_threshold, RANDOM_STATE

FIG = ROOT / "reports" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
MODELS = ROOT / "models"; MODELS.mkdir(exist_ok=True)
PROC = ROOT / "data" / "processed"; PROC.mkdir(parents=True, exist_ok=True)
STATS = {}  # key numbers, saved at the end for the report and the app

np.random.seed(RANDOM_STATE)
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight"})
pd.set_option("display.max_columns", 60); pd.set_option("display.width", 160)

def savefig(name):
    plt.savefig(FIG / f"{name}.png"); plt.show()
""")

# ----------------------------------------------------------------------------- 1
md(r"""
## 1. Data loading
### 1.1 Flight records: twelve monthly files
All monthly BTS files have the same 11 columns, so they are **stacked vertically**. A `SOURCE_FILE` column records each row's origin so the union can be audited. Compact dtypes (`int16`, `float32`) keep about 7 million rows within a laptop's memory.
""")
code(r"""
raw = load_flights(RAW_DIR)
per_file = raw["SOURCE_FILE"].value_counts().sort_index()
print(per_file.to_string())
assert per_file.sum() == len(raw), "row count after concat must equal the sum of the files"
print(f"\nCombined shape: {raw.shape}   memory: {raw.memory_usage(deep=True).sum()/1e9:.2f} GB")
STATS["rows_raw"] = len(raw); STATS["files"] = per_file.to_dict()
raw.head()
""")
md(r"""
**Coverage.** The files cover every calendar month exactly once, but not as one continuous year: January–March 2025, October–December 2025 and April–September 2026. The gaps (April–September 2025, January–March 2026) are documented and handled explicitly. Lag features are missing on the first day after each gap, and the split is strictly chronological.
""")

md(r"""
### 1.2 Airport metadata (second source) and the join-key problem
Every BTS airport code is checked against OurAirports **before** joining, so that a left join cannot silently create missing values.
""")
code(r"""
airports_all = pd.read_csv(EXT_DIR / "airports.csv", low_memory=False)
bts_codes = sorted(set(raw.ORIGIN) | set(raw.DEST))
unmatched = sorted(set(bts_codes) - set(airports_all.iata_code.dropna()))
affected = int(raw.ORIGIN.isin(unmatched).sum() + raw.DEST.isin(unmatched).sum())
print(f"Airport codes in BTS data: {len(bts_codes)}; unmatched in OurAirports: {unmatched} ({affected:,} flight-ends affected)")
STATS["n_airports"] = len(bts_codes); STATS["unmatched_codes"] = unmatched; STATS["unmatched_flights"] = affected
airports_all.loc[airports_all.ident.isin(["KPBI"]), ["ident", "iata_code", "name", "municipality", "keywords"]]
""")
md(r"""
Palm Beach International (`PBI`) has been re-coded in OurAirports (now `DJT`), and its old code survives only in the `keywords` field. It is matched through its stable ICAO identifier `KPBI` (`IATA_FIXES` in `src/features.py`). Any other unmatched code would be imputed inside the model pipeline.
""")
code(r"""
airports = load_airports(EXT_DIR / "airports.csv", codes=bts_codes)
print(f"Matched airports: {airports.IATA.nunique()} / {len(bts_codes)}")
airports.head()
""")

md(r"""
### 1.3 Raw-data summaries (computed before cleaning)
""")
code(r"""
info = pd.DataFrame({"dtype": raw.dtypes.astype(str), "n_unique": raw.nunique(),
                     "missing": raw.isna().sum(), "missing_%": (raw.isna().mean() * 100).round(2)})
display(info)
miss = raw["ARR_DELAY"].isna()
display(pd.crosstab(miss, [raw["CANCELLED"], raw["DIVERTED"]], rownames=["ARR_DELAY missing"], colnames=["CANCELLED", "DIVERTED"]))
num_cols = ["CRS_DEP_TIME", "CRS_ARR_TIME", "DISTANCE", "ARR_DELAY", "ARR_DEL15", "CANCELLED", "DIVERTED"]
r64 = raw[num_cols].astype("float64")
desc = r64.describe().T
desc["median"] = r64.median(); desc["variance"] = r64.var(); desc["skewness"] = r64.skew(); desc["kurtosis"] = r64.kurt()
del r64
display(desc.round(3))
cat_summary = pd.DataFrame({c: [raw[c].nunique(), raw[c].mode()[0], raw[c].value_counts().iloc[0]]
                            for c in ["OP_UNIQUE_CARRIER", "ORIGIN", "DEST"]}, index=["unique", "most frequent", "frequency"]).T
display(cat_summary)
STATS.update(missing_arr=int(miss.sum()), missing_pct=float(miss.mean()*100), cancelled=int(raw.CANCELLED.sum()),
             diverted=int(raw.DIVERTED.sum()), delay_mean=float(desc.loc["ARR_DELAY", "mean"]), delay_median=float(desc.loc["ARR_DELAY", "median"]),
             delay_std=float(desc.loc["ARR_DELAY", "std"]), delay_skew=float(desc.loc["ARR_DELAY", "skewness"]),
             delay_max=float(desc.loc["ARR_DELAY", "max"]), dist_skew=float(desc.loc["DISTANCE", "skewness"]),
             top_carrier=str(cat_summary.loc["OP_UNIQUE_CARRIER", "most frequent"]), top_carrier_n=int(cat_summary.loc["OP_UNIQUE_CARRIER", "frequency"]),
             top_origin=str(cat_summary.loc["ORIGIN", "most frequent"]), top_origin_n=int(cat_summary.loc["ORIGIN", "frequency"]))
desc.round(4).to_csv(MODELS / "summary_statistics.csv")
""")
md(r"""
**Missing values are structural.** Every missing `ARR_DELAY`/`ARR_DEL15` belongs to a cancelled or diverted flight. These flights never arrived, so an arrival delay does not exist, and imputing one would be wrong (Section 3.2).

**Arrival delay is extremely skewed.** The median is negative (the typical flight arrives early), while a long right tail pulls the mean up. This is why the project models the **binary** outcome `ARR_DEL15` rather than raw minutes.
""")

md(r"""
### 1.4 Cleaning and joining
Cleaning (Section 3.1) is applied first. Airport attributes are then attached with two **many-to-one left joins** (origin and destination). `validate="many_to_one"` makes pandas raise an error if an airport appears twice in the lookup, and the row count is asserted unchanged.
""")
code(r"""
clean, clean_log = clean_flights(raw)
del raw; gc.collect()
full = join_airports(clean, airports)
del clean; gc.collect()
full["CARRIER_NAME"] = full["OP_UNIQUE_CARRIER"].map(CARRIER_NAMES)
print("Rows after join:", len(full))
print("Missing values created by the joins:\n", full[["ORIGIN_LAT", "DEST_LAT", "CARRIER_NAME"]].isna().sum().to_string())
""")
code(r"""
# Feature engineering (explained in Section 3.4) is applied to the FULL schedule, because congestion is defined
# by what was scheduled, including flights that were later cancelled.
add_schedule_features(full)
add_lag_features(full)
compact(full)
full["CARRIER_NAME"] = full["CARRIER_NAME"].astype("category")
mask = (full.CANCELLED == 0) & (full.DIVERTED == 0)
data = full.loc[mask].reset_index(drop=True)
del full; gc.collect()
data[TARGET] = data[TARGET].astype("int8")
print(f"Operated flights (modelling population): {len(data):,}   memory {data.memory_usage(deep=True).sum()/1e9:.2f} GB")
STATS["rows_operated"] = len(data); STATS["clean_log"] = clean_log
""")

# ----------------------------------------------------------------------------- 2
md(r"""
## 2. Exploratory Data Analysis
### 2.1 Target variable and class balance
""")
code(r"""
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
vc = data[TARGET].value_counts().sort_index()
ax[0].bar(["On time (<15 min)", "Delayed (≥15 min)"], vc.values, color=["#4C72B0", "#DD8452"])
for i, v in enumerate(vc.values): ax[0].text(i, v, f"{v:,}\n({v/vc.sum():.1%})", ha="center", va="bottom")
ax[0].set_ylim(0, vc.max() * 1.2); ax[0].set_title("Class balance of ARR_DEL15 (operated flights)")
status = pd.Series({"Operated": len(data), "Cancelled": STATS["cancelled"], "Diverted": STATS["diverted"]})
ax[1].barh(status.index, status.values, color="#55A868"); ax[1].set_xscale("log"); ax[1].set_title("Flight status (log scale)")
for i, v in enumerate(status.values): ax[1].text(v, i, f" {v:,}", va="center")
plt.tight_layout(); savefig("fig01_target_distribution")
STATS["delay_rate"] = float(data[TARGET].mean())
""")
md(r"""
Roughly one operated flight in five is delayed, so the classes are imbalanced. Predicting "on time" for every flight would score about 80 % accuracy and be useless. Section 4 therefore uses ROC-AUC, PR-AUC, recall/TPR, specificity/TNR, precision, F1 and the Brier score.
""")

md(r"""
### 2.2 Distribution of arrival delay
""")
code(r"""
d = data["ARR_DELAY"]
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].hist(d.clip(-60, 180), bins=120, color="#4C72B0"); ax[0].axvline(15, color="red", ls="--", label="15-min threshold"); ax[0].legend()
ax[0].set_title("Arrival delay (clipped to [-60, 180] min)"); ax[0].set_xlabel("minutes")
ax[1].boxplot(d.sample(500_000, random_state=1), vert=False, flierprops=dict(markersize=1, alpha=.2)); ax[1].set_xscale("symlog")
ax[1].set_title("Box plot of arrival delay (500k sample, symlog scale)"); ax[1].set_xlabel("minutes")
plt.tight_layout(); savefig("fig02_arr_delay_distribution")
q1, q3 = d.quantile([.25, .75]); iqr = q3 - q1
STATS.update(iqr_q1=float(q1), iqr_q3=float(q3), iqr_fence=float(q3 + 1.5 * iqr), share_above_fence=float((d > q3 + 1.5 * iqr).mean()))
print(f"Q1={q1}, Q3={q3}, IQR={iqr}, upper fence={q3+1.5*iqr}; share above fence: {(d > q3+1.5*iqr).mean():.2%}")
""")

md(r"""
### 2.3 Seasonality: delay rate by calendar month
With every calendar month present, seasonal patterns can be studied.
""")
code(r"""
mon = data.groupby(["MONTH"])[TARGET].agg(["mean", "size"]).reset_index()
mon["label"] = pd.to_datetime(mon.MONTH.astype(int).astype(str), format="%m").dt.strftime("%b")
fig, ax = plt.subplots(figsize=(11, 3.8))
top3 = set(mon.nlargest(3, "mean").MONTH)
bars = ax.bar(mon.label, mon["mean"], color=["#C44E52" if m in top3 else "#4C72B0" for m in mon.MONTH])
for b, m in zip(bars, mon["mean"]): ax.text(b.get_x() + b.get_width()/2, m, f"{m:.1%}", ha="center", va="bottom", fontsize=8)
ax.set_ylabel("Delay rate"); ax.set_title("Delay rate by calendar month (each month observed once; red = three highest)")
savefig("fig03_delay_by_month")
print(data.groupby("SOURCE_FILE", observed=True)[TARGET].mean().round(4).to_string())
STATS["monthly_rate"] = {r.label: float(r["mean"]) for _, r in mon.iterrows()}
""")

md(r"""
### 2.4 Delay rate by carrier, hour and weekday
""")
code(r"""
carrier = data.groupby("CARRIER_NAME", observed=True)[TARGET].agg(["mean", "size"]).sort_values("mean", ascending=False)
fig, ax = plt.subplots(figsize=(9, 4.8))
sns.barplot(x=carrier["mean"], y=carrier.index.astype(str), color="#4C72B0", ax=ax)
ax.axvline(data[TARGET].mean(), color="red", ls="--", label="overall rate"); ax.legend()
ax.set_xlabel("Share of flights delayed ≥15 min"); ax.set_ylabel(""); ax.set_title("Delay rate by carrier")
for i, (m, n) in enumerate(zip(carrier["mean"], carrier["size"])): ax.text(m, i, f" {m:.1%}  (n={n:,})", va="center", fontsize=8)
plt.tight_layout(); savefig("fig04_delay_by_carrier")
ct = pd.crosstab(data["OP_UNIQUE_CARRIER"], data[TARGET])
chi2, p, dof, _ = stats.chi2_contingency(ct)
cramers_v = np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
print(f"Chi-square = {chi2:,.0f}, dof = {dof}, p = {p:.2e}, Cramér's V = {cramers_v:.3f}")
STATS.update(chi2=float(chi2), chi2_dof=int(dof), cramers_v=float(cramers_v), carrier_rates={str(k): float(v) for k, v in carrier["mean"].items()})
""")
code(r"""
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
h = data.groupby("DEP_HOUR")[TARGET].agg(["mean", "size"])
ax[0].bar(h.index, h["mean"], color="#DD8452"); ax2 = ax[0].twinx()
ax2.plot(h.index, h["size"], color="k", lw=1, marker="."); ax2.set_ylabel("flights"); ax2.grid(False)
ax[0].set_xlabel("Scheduled departure hour"); ax[0].set_ylabel("Delay rate"); ax[0].set_title("Delay rate by departure hour")
dow = data.groupby("DAY_OF_WEEK")[TARGET].mean()
ax[1].bar(["Mon","Tue","Wed","Thu","Fri","Sat","Sun"], dow.values, color="#55A868"); ax[1].set_title("Delay rate by day of week")
plt.tight_layout(); savefig("fig05_delay_by_hour_weekday")
STATS["hour_rate"] = {int(k): float(v) for k, v in h["mean"].items()}
STATS["early_rate"] = float(h.loc[5:6, "mean"].mean()); STATS["evening_rate"] = float(h.loc[17:20, "mean"].mean())
print(f"05-06h: {STATS['early_rate']:.1%}   17-20h: {STATS['evening_rate']:.1%}")
""")
md(r"""
**Delay propagation.** The delay rate is lowest for the first wave of departures and climbs through the day. An aircraft that is late on an early leg is late on every later leg, while morning flights start with aircraft that rested overnight. This is the strongest pattern in the timetable and motivates the cyclical hour features.
""")
code(r"""
daily = data.groupby("FL_DATE")[TARGET].mean()
fig, ax = plt.subplots(figsize=(13, 3.8))
ax.plot(daily.index, daily.values, marker=".", ms=3, lw=.8, color="#4C72B0")
ax.axvspan(pd.Timestamp("2026-07-01"), pd.Timestamp("2026-07-31"), color="orange", alpha=.2, label="validation")
ax.axvspan(pd.Timestamp("2026-08-01"), pd.Timestamp("2026-09-30"), color="red", alpha=.12, label="test")
ax.set_title("Daily share of delayed flights (straight segments bridge months that are not in the data)"); ax.set_ylabel("Delay rate"); ax.legend()
savefig("fig06_daily_delay_rate")
print(daily.describe().round(3).to_string())
consec = (daily.index[1:] - daily.index[:-1]).days == 1
lag1 = np.corrcoef(daily.values[1:][consec], daily.values[:-1][consec])[0, 1]
print("Lag-1 autocorrelation of the daily delay rate (consecutive days only):", round(lag1, 3))
STATS.update(daily_min=float(daily.min()), daily_max=float(daily.max()), daily_mean=float(daily.mean()), daily_std=float(daily.std()),
             daily_lag1=float(lag1), worst_day=str(daily.idxmax().date()), best_day=str(daily.idxmin().date()), n_days=int(len(daily)))
""")
md(r"""
**The day matters most.** The daily delay rate swings far more than any carrier or hour effect, with spikes on storm days, and it is strongly autocorrelated. Two consequences:
1. A **random** split would put flights from the same storm day in train and test and inflate the scores. A **temporal** split is required, and its effect is measured in Section 5.6.
2. **Yesterday's** disruption rate is a legitimate predictor, because it is known before today's flights depart (lag features).
""")

md(r"""
### 2.5 Geography
""")
code(r"""
ap = (data.groupby("ORIGIN", observed=True).agg(rate=(TARGET, "mean"), n=(TARGET, "size"), lat=("ORIGIN_LAT", "first"), lon=("ORIGIN_LON", "first"))
      .query("n >= 2000 and lon < -60 and lon > -130 and lat > 20"))
fig, ax = plt.subplots(figsize=(11, 5.2))
sc = ax.scatter(ap.lon, ap.lat, s=ap.n / 1600, c=ap.rate, cmap="RdYlGn_r", alpha=.8, edgecolor="k", lw=.3)
plt.colorbar(sc, label="Delay rate"); ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
for code_, r in ap.nlargest(12, "n").iterrows(): ax.annotate(code_, (r.lon, r.lat), fontsize=8)
ax.set_title("Origin airports (contiguous U.S.): size = flights, colour = delay rate")
savefig("fig07_airport_map")
""")

md(r"""
### 2.6 Correlation analysis
Pearson (linear) and Spearman (monotonic) correlations are computed on a 500,000-row random sample.
""")
code(r"""
corr_cols = ["ARR_DEL15", "ARR_DELAY", "DEP_HOUR", "ARR_HOUR", "DAY_OF_WEEK", "MONTH", "DAYS_TO_HOLIDAY", "DISTANCE", "SCHED_DURATION",
             "ORIGIN_HOURLY_DEPS", "DEST_HOURLY_ARRS", "ORIGIN_DAILY_DEPS", "CARRIER_DAILY_SHARE", "ORIGIN_LAT", "ORIGIN_ELEV", "DEST_LAT",
             "ORIGIN_PREV_DAY_RATE", "DEST_PREV_DAY_RATE", "CARRIER_PREV_DAY_RATE", "NATIONAL_PREV_DAY_RATE"]
sample = data[corr_cols].sample(500_000, random_state=RANDOM_STATE).astype("float64")
pear = sample.corr(method="pearson")
fig, ax = plt.subplots(figsize=(13, 10.5))
sns.heatmap(pear, cmap="coolwarm", center=0, annot=True, fmt=".2f", annot_kws={"size": 7}, ax=ax, cbar_kws={"shrink": .7})
ax.set_title("Pearson correlation matrix (500k-row sample of operated flights)")
savefig("fig08_correlation_matrix")
spear = sample.corr(method="spearman")["ARR_DEL15"]
corr_tbl = pd.DataFrame({"pearson_vs_target": pear["ARR_DEL15"], "spearman_vs_target": spear}).drop(["ARR_DEL15", "ARR_DELAY"]) \
             .sort_values("pearson_vs_target", key=abs, ascending=False).round(3)
corr_tbl.to_csv(MODELS / "correlations.csv")
offdiag = pear.loc[LAG_FEATURES, LAG_FEATURES].where(~np.eye(4, dtype=bool))
STATS["corr_pairs"] = {"DISTANCE~SCHED_DURATION": float(pear.loc["DISTANCE", "SCHED_DURATION"]),
                       "DEP_HOUR~ARR_HOUR": float(pear.loc["DEP_HOUR", "ARR_HOUR"]),
                       "ORIGIN_DAILY~HOURLY": float(pear.loc["ORIGIN_DAILY_DEPS", "ORIGIN_HOURLY_DEPS"]),
                       "lag_min": float(offdiag.min().min()), "lag_max": float(offdiag.max().max())}
corr_tbl
""")
code(r"""
fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
for ax, c in zip(axes, ["DISTANCE", "ORIGIN_HOURLY_DEPS", "ORIGIN_PREV_DAY_RATE", "DEP_HOUR"]):
    sns.boxplot(data=sample, x="ARR_DEL15", y=c, ax=ax, showfliers=False, palette=["#4C72B0", "#DD8452"])
    ax.set_xticks([0, 1]); ax.set_xticklabels(["On time", "Delayed"]); ax.set_xlabel("")
fig.suptitle("Feature distributions by class (outliers hidden)", y=1.02)
plt.tight_layout(); savefig("fig09_boxplots_by_class")
del sample; gc.collect()
""")
code(r"""
ad = (data.groupby(["ORIGIN", "FL_DATE"], observed=True).agg(today=(TARGET, "mean"), prev=("ORIGIN_PREV_DAY_RATE", "first"), n=(TARGET, "size"))
      .query("n >= 50").dropna())
r, p = stats.pearsonr(ad.prev, ad.today)
fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.scatter(ad.prev, ad.today, s=3, alpha=.15)
m, b = np.polyfit(ad.prev, ad.today, 1); xs = np.linspace(0, 1, 50); ax.plot(xs, m*xs + b, color="red")
ax.set_xlabel("Origin disruption rate, previous day"); ax.set_ylabel("Origin delay rate, today")
ax.set_title(f"Airport-day persistence of delays (r = {r:.2f}, n = {len(ad):,})")
savefig("fig10_lag_scatter")
STATS["airport_day_r"] = float(r); STATS["airport_day_n"] = int(len(ad))
""")

# ----------------------------------------------------------------------------- 3
md(r"""
## 3. Data preparation
### 3.1 Correcting erroneous data
""")
code(r"""
pd.Series(clean_log, name="count").to_frame()
""")
md(r"""
* **Exact duplicates** are removed so that no flight gets double weight.
* **Clock validity** (minutes > 59, hours > 24), **impossible combinations** (origin = destination, distance ≤ 0, cancelled *and* diverted) and **target consistency** (`ARR_DEL15` re-derived from `ARR_DELAY ≥ 15`) are checked explicitly. The checks stay in the pipeline for future data.
* **Join-key error:** PBI is corrected through its ICAO code (Section 1.2).
* Rows that share date, carrier, route and scheduled time are **not** treated as duplicates, because the file has no flight number and they can be genuine separate flights.
""")

md(r"""
### 3.2 Missing values
| Source of missingness | Treatment | Reason |
|---|---|---|
| `ARR_DELAY`/`ARR_DEL15` for cancelled/diverted flights | Excluded from the modelling population | Structurally missing: arrival delay is undefined. Cancellations are a different question. |
| Lag features on the first day of the data and of each monthly block after a gap, and on an airport's first active day | `SimpleImputer(median)` inside the pipeline | No previous day exists. The median is robust to skewed rates, and fitting on training data only avoids leakage. |
| Unseen categories at inference | `handle_unknown="ignore"`; target encoder falls back to the global mean | Robust deployment |
""")
code(r"""
na = data[ALL_FEATURES].isna().mean()[lambda s: s > 0]
print("Share of missing values in model features:\n", na.round(4).to_string())
STATS["lag_missing_pct"] = float(na.max() * 100) if len(na) else 0.0
""")

md(r"""
### 3.3 Outliers and transformations
Arrival delays above the IQR fence are **genuine** operational events, not recording errors, so they are kept. The target is binary, so extreme minutes cannot distort the loss. Long distances are real and are compressed with `log1p`, as are the skewed congestion counts.
""")
code(r"""
s_ = data.sample(1_000_000, random_state=2)
fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
ax[0].hist(s_.DISTANCE, bins=80); ax[0].set_title("DISTANCE (raw)")
ax[1].hist(s_.LOG_DISTANCE, bins=80, color="#55A868"); ax[1].set_title("log1p(DISTANCE)")
ax[2].hist(s_.LOG_ORIGIN_HOURLY_DEPS, bins=40, color="#C44E52"); ax[2].set_title("log1p(ORIGIN_HOURLY_DEPS)")
plt.tight_layout(); savefig("fig11_transformations")
STATS["dist_skew_raw"] = float(s_.DISTANCE.astype("float64").skew()); STATS["dist_skew_log"] = float(s_.LOG_DISTANCE.astype("float64").skew())
print("Skewness raw vs log distance:", round(STATS["dist_skew_raw"], 2), round(STATS["dist_skew_log"], 2))
del s_
""")

md(r"""
### 3.4 Feature engineering
Every feature can be computed **before departure**:

| Group | Features | Rationale |
|---|---|---|
| Clock (cyclical) | `DEP/ARR_HOUR_SIN/COS`, `DEP_TIME_BLOCK` | Sine/cosine encoding places 23:00 next to 00:00. Captures delay propagation through the day. |
| Calendar | `DAY_OF_WEEK`, `IS_WEEKEND`, `DAYS_TO_HOLIDAY` | Weekly cycle and holiday travel peaks (Thanksgiving, Christmas, 4 July, Labor Day…), capped at 14 days |
| Route geometry | `LOG_DISTANCE`, `SCHED_DURATION`, `OVERNIGHT`, `ROUTE` | Long flights can recover time en route. Red-eyes differ. |
| Congestion | `LOG_ORIGIN_HOURLY_DEPS`, `LOG_DEST_HOURLY_ARRS`, `LOG_ORIGIN_DAILY_DEPS`, `CARRIER_DAILY_SHARE` | Built from the schedule, so known in advance |
| Airport (joined) | lat/lon, elevation, state, large-hub flag | Weather exposure (snow in the north, thunderstorms in the south-east) and hub effects |
| Persistence (lag) | `ORIGIN/DEST/CARRIER/NATIONAL_PREV_DAY_RATE` | Yesterday's disruption share. Storms and meltdowns persist. |
""")
md(r"""
### 3.5 Encoding and scaling
* **Numeric:** `StandardScaler`. Logistic regression's solver and L2 penalty need comparable scales. Trees are scale-invariant.
* **Low-cardinality categories** (carriers, time blocks): **one-hot**.
* **High-cardinality categories** (airports, routes, states): **target encoding** with 5-fold cross-fitting and smoothing, so a row never sees its own label.

All steps live in one scikit-learn `Pipeline` fitted on training data only. The app reuses the same fitted object.
""")
md(r"""
### 3.6 Features deliberately excluded (leakage and distribution-shift checks)
* `ARR_DELAY`, `CANCELLED`, `DIVERTED`: outcomes, so they would leak the target.
* `DAY_OF_MONTH`: lets trees memorise which specific dates had storms.
* `MONTH`: each calendar month occurs only once in the data, and **August and September occur only in the test period**. A month feature would force the model to extrapolate to unseen category values. Seasonality is captured more robustly by the holiday feature, the lag features and airport geography.
""")
code(r"""
print("Months present in train / validation / test:")
for nm, (a, b) in {"train": ("2025-01-01", "2026-07-01"), "validation": ("2026-07-01", "2026-08-01"), "test": ("2026-08-01", "2026-10-01")}.items():
    print(f"  {nm:10s}", sorted(data.loc[(data.FL_DATE >= a) & (data.FL_DATE < b), "MONTH"].unique().tolist()))
print("Features used by the models:", len(ALL_FEATURES)); print(ALL_FEATURES)
""")

md(r"""
### 3.7 Train / validation / test split (temporal)
* **Train:** January 2025 – June 2026 (nine monthly files; learn)
* **Validation:** July 2026 (hyperparameter tuning and threshold selection)
* **Test:** August–September 2026, the most recent data (used **once** for the final comparison)
""")
code(r"""
from src.features import TRAIN_END, VAL_END
m_train = data.FL_DATE < TRAIN_END
m_val = (data.FL_DATE >= TRAIN_END) & (data.FL_DATE < VAL_END)
m_test = data.FL_DATE >= VAL_END
split_tbl = pd.DataFrame({s: [int(m.sum()), data.loc[m, "FL_DATE"].min().date(), data.loc[m, "FL_DATE"].max().date(), data.loc[m, TARGET].mean()]
                          for s, m in [("train", m_train), ("validation", m_val), ("test", m_test)]},
                         index=["rows", "from", "to", "delay rate"]).T
split_tbl["share"] = (split_tbl["rows"] / len(data)).astype(float).round(3)
data_months = sorted(data.SOURCE_FILE.astype(str).unique().tolist())
# only the model columns are copied (memory); `test` keeps a few extra columns for the error analysis
X_train, y_train = data.loc[m_train, ALL_FEATURES], data.loc[m_train, TARGET]
X_val, y_val = data.loc[m_val, ALL_FEATURES], data.loc[m_val, TARGET]
X_test, y_test = data.loc[m_test, ALL_FEATURES], data.loc[m_test, TARGET]
test = data.loc[m_test, ["FL_DATE", "OP_UNIQUE_CARRIER", "ORIGIN", "DEST", "DEP_HOUR", "DEP_TIME_BLOCK", TARGET]]
gc.collect()
pre = make_preprocessor().fit(X_train.sample(100_000, random_state=1), y_train.sample(100_000, random_state=1))
print("Transformed feature count:", len(pre.get_feature_names_out()))
STATS["n_features_raw"] = len(ALL_FEATURES); STATS["n_features_transformed"] = len(pre.get_feature_names_out())
split_tbl
""")

# ----------------------------------------------------------------------------- 4
code(r"""
# --- Save the app's data artefacts now, then release the big table (memory) ---------------------------
keep = ["FL_DATE", "MONTH", "DEP_HOUR", "ARR_HOUR", "DISTANCE", "ARR_DELAY", "DAY_OF_MONTH", "SOURCE_FILE",
        "ORIGIN_HOURLY_DEPS", "DEST_HOURLY_ARRS", "ORIGIN_DAILY_DEPS", "CARRIER_NAME", TARGET] + ALL_FEATURES
keep = list(dict.fromkeys(keep))
app_sample = data[keep].sample(250_000, random_state=RANDOM_STATE)
for c in app_sample.select_dtypes("category").columns: app_sample[c] = app_sample[c].astype(str)
app_sample.to_parquet(PROC / "flights_sample.parquet", index=False)
airports.to_csv(PROC / "airports_lookup.csv", index=False)
del app_sample
"""
)
code(r"""
# Lookup tables for the app: previous-day disruption shares and the list of routes (computed on the full data).
rows = []
for key, lvl, col in [("ORIGIN", "airport_origin", "ORIGIN_PREV_DAY_RATE"), ("DEST", "airport_dest", "DEST_PREV_DAY_RATE"),
                      ("OP_UNIQUE_CARRIER", "carrier", "CARRIER_PREV_DAY_RATE"), (None, "national", "NATIONAL_PREV_DAY_RATE")]:
    g = data.groupby(([key] if key else []) + ["FL_DATE"], observed=True).agg(RATE=(col, "first"), N_PREV_DAY=(TARGET, "size")).reset_index()
    g["LEVEL"] = lvl; g["KEY"] = g[key].astype(str) if key else "ALL"
    rows.append(g[["LEVEL", "KEY", "FL_DATE", "RATE", "N_PREV_DAY"]].dropna(subset=["RATE"]))
pd.concat(rows, ignore_index=True).to_parquet(PROC / "prev_day_rates.parquet", index=False)
routes = data.groupby(["ORIGIN", "DEST"], observed=True).agg(FLIGHTS=("DISTANCE", "size"), DISTANCE=("DISTANCE", "median")).reset_index()
routes[["ORIGIN", "DEST"]] = routes[["ORIGIN", "DEST"]].astype(str)
routes.to_csv(PROC / "routes.csv", index=False)
print(len(routes), "routes")
""")

code(r"""
# Random-split experiment data (Section 5.6) is drawn now, then the full table is released.
rand_sub = data.sample(1_500_000, random_state=RANDOM_STATE)[ALL_FEATURES + [TARGET]]
(MODELS / "eda_stats.json").write_text(json.dumps(STATS, indent=2, default=str))
del data, m_train, m_val, m_test; gc.collect()
print("Released the full table; remaining frames: X_train", X_train.shape, "X_val", X_val.shape, "X_test", X_test.shape)
""")
md(r"""
## 4. Model training and hyperparameter tuning
### 4.1 Algorithms
**Supervised binary classification.** Four algorithms with different inductive biases are compared against a naive baseline:

| Model | Bias / assumption | Why include it |
|---|---|---|
| Logistic Regression | Log-odds *linear* in the features | Interpretable, fast baseline |
| Decision Tree | Axis-aligned piecewise-constant splits; high variance | Captures interactions, transparent |
| Random Forest | Bagging + feature subsampling (variance reduction) | Robust non-linear model |
| LightGBM | Sequential boosting of trees (bias reduction) | State of the art on tabular data |

### 4.2 Tuning protocol
`RandomizedSearchCV` with a `PredefinedSplit`: candidates are fitted on a 300k-row random sample of the training period and scored on a 100k-row sample of **July 2026** (validation). k-fold CV would mix days and leak weather across folds. **Average precision (PR-AUC)** is the selection metric. The tuned models are then refitted on a **3-million-row random sample** of the 5.2M training flights (Random Forest: 1 million). The sample is drawn uniformly across all nine training months, so seasonal coverage is preserved. The limit comes from the 2-core, 7 GB machine: a first run on all 5.2M rows ran out of memory. Section 5 shows that performance is stable at this size.
""")
code(r"""
from sklearn.model_selection import RandomizedSearchCV, PredefinedSplit
from scipy.stats import loguniform, randint, uniform

tr_i = X_train.sample(300_000, random_state=RANDOM_STATE).index
va_i = X_val.sample(100_000, random_state=RANDOM_STATE).index
X_search = pd.concat([X_train.loc[tr_i], X_val.loc[va_i]])
y_search = pd.concat([y_train.loc[tr_i], y_val.loc[va_i]])
tr_s = tr_i  # sizes used below
ps = PredefinedSplit(np.r_[np.full(len(tr_i), -1), np.zeros(len(va_i))])

search_spaces = {
    "Logistic Regression": ({"model__C": loguniform(1e-3, 10), "model__class_weight": [None, "balanced"]}, 10),
    "Decision Tree": ({"model__max_depth": randint(4, 21), "model__min_samples_leaf": [50, 100, 200, 500, 1000, 2000],
                       "model__criterion": ["gini", "entropy"], "model__class_weight": [None, "balanced"]}, 10),
    "Random Forest": ({"model__n_estimators": [100, 200], "model__max_depth": [10, 14, 18, 22],
                       "model__min_samples_leaf": [20, 50, 100, 200], "model__max_features": ["sqrt", 0.3, 0.5],
                       "model__max_samples": [0.1, 0.2, 0.3], "model__class_weight": [None, "balanced_subsample"]}, 6),
    "LightGBM": ({"model__n_estimators": randint(200, 900), "model__learning_rate": loguniform(0.02, 0.15),
                  "model__num_leaves": randint(15, 128), "model__min_child_samples": randint(100, 2000),
                  "model__subsample": uniform(0.6, 0.4), "model__subsample_freq": [1],
                  "model__colsample_bytree": uniform(0.5, 0.5), "model__reg_lambda": loguniform(1e-3, 10)}, 10),
}
search_results, best_params = {}, {}
for name, (space, n_iter) in search_spaces.items():
    t0 = time.time()
    rs = RandomizedSearchCV(make_pipeline(name), space, n_iter=n_iter, cv=ps, scoring="average_precision",
                            refit=False, random_state=RANDOM_STATE, n_jobs=1)
    rs.fit(X_search, y_search)
    search_results[name] = pd.DataFrame(rs.cv_results_).sort_values("rank_test_score")
    best_params[name] = {k.replace("model__", ""): v for k, v in rs.best_params_.items()}
    print(f"{name:20s} best val PR-AUC = {rs.best_score_:.4f}  ({time.time()-t0:.0f}s)  {best_params[name]}", flush=True)
del X_search, y_search; gc.collect()
""")
code(r"""
fig, ax = plt.subplots(1, 4, figsize=(15, 3.3))
r = search_results["Logistic Regression"]; ax[0].scatter(r.param_model__C.astype(float), r.mean_test_score, c=r.param_model__class_weight.isna(), cmap="coolwarm")
ax[0].set_xscale("log"); ax[0].set_title("LogReg: C (blue=balanced)"); ax[0].set_ylabel("val PR-AUC")
r = search_results["Decision Tree"]; ax[1].scatter(r.param_model__max_depth.astype(int), r.mean_test_score); ax[1].set_title("Tree: max_depth")
r = search_results["Random Forest"]; ax[2].scatter(r.param_model__max_depth.astype(int), r.mean_test_score); ax[2].set_title("Forest: max_depth")
r = search_results["LightGBM"]; ax[3].scatter(r.param_model__num_leaves.astype(int), r.mean_test_score, c=r.param_model__learning_rate.astype(float), cmap="viridis"); ax[3].set_title("LightGBM: num_leaves (colour=lr)")
plt.tight_layout(); savefig("fig12_hyperparameter_sensitivity")
""")

md(r"""
### 4.3 Refit and choose thresholds on validation
Thresholds maximise **F1 on the validation set**. The default 0.5 is inappropriate under a ~20 % base rate. The test set plays no part in this choice.
""")
code(r"""
fitted, thresholds, val_metrics, fit_times = {}, {}, {}, {}
FIT_ROWS = {"Logistic Regression": 3_000_000, "Decision Tree": 3_000_000, "Random Forest": 1_000_000, "LightGBM": 3_000_000}
fit_rows = {}
for name in search_spaces:
    t0 = time.time()
    idx = X_train.sample(min(FIT_ROWS[name], len(X_train)), random_state=RANDOM_STATE).index
    Xt, yt = X_train.loc[idx], y_train.loc[idx]
    fit_rows[name] = len(idx)
    pipe = make_pipeline(name, **best_params[name]).fit(Xt, yt)
    fit_times[name] = time.time() - t0
    p_val = pipe.predict_proba(X_val)[:, 1]
    thresholds[name] = best_f1_threshold(y_val, p_val)
    val_metrics[name] = evaluate(y_val, p_val, thresholds[name])
    fitted[name] = pipe
    del Xt, yt; gc.collect()
    print(f"{name:20s} rows {fit_rows[name]:,}  fit {fit_times[name]:5.0f}s | val ROC-AUC {val_metrics[name]['ROC-AUC']:.4f} | "
          f"val PR-AUC {val_metrics[name]['PR-AUC']:.4f} | threshold {thresholds[name]:.3f}", flush=True)
""")

# ----------------------------------------------------------------------------- 5
md(r"""
## 5. Model evaluation on the held-out test set (August–September 2026)
* **ROC-AUC:** ranking quality, threshold-free. **PR-AUC:** focuses on the delayed class. Its no-skill value equals the prevalence.
* **TPR/Recall**, **TNR/Specificity**, **Precision**, **F1**, **Balanced accuracy**, and the **Brier score** (calibration, lower is better).

The baseline always predicts the training prevalence.
""")
code(r"""
test_proba = {"Baseline (prior)": np.full(len(y_test), float(y_train.mean()))}
for name, pipe in fitted.items():
    test_proba[name] = pipe.predict_proba(X_test)[:, 1]
results = pd.DataFrame({name: evaluate(y_test, p, thresholds.get(name, 0.5)) for name, p in test_proba.items()}).T
main_cols = ["TPR (Recall)", "TNR (Specificity)", "ROC-AUC", "PR-AUC", "Precision", "F1", "Balanced Acc.", "Brier", "Threshold"]
results[main_cols].astype(float).round(4)
""")
code(r"""
from sklearn.metrics import roc_curve, precision_recall_curve
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
for name, p in test_proba.items():
    if name.startswith("Baseline"): continue
    fpr, tpr, _ = roc_curve(y_test, p); ax[0].plot(fpr, tpr, label=f"{name} (AUC {results.loc[name,'ROC-AUC']:.3f})")
    pr, rc, _ = precision_recall_curve(y_test, p); ax[1].plot(rc, pr, label=f"{name} (AP {results.loc[name,'PR-AUC']:.3f})")
ax[0].plot([0, 1], [0, 1], "k--", lw=1, label="random"); ax[0].set_xlabel("False positive rate"); ax[0].set_ylabel("True positive rate"); ax[0].set_title("ROC curves (test)")
ax[1].axhline(y_test.mean(), color="k", ls="--", lw=1, label=f"no skill ({y_test.mean():.3f})")
ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision"); ax[1].set_title("Precision-recall curves (test)")
for a in ax: a.legend(fontsize=8)
plt.tight_layout(); savefig("fig13_roc_pr_curves")
""")
code(r"""
from sklearn.metrics import ConfusionMatrixDisplay
fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
for ax, name in zip(axes, fitted):
    ConfusionMatrixDisplay.from_predictions(y_test, test_proba[name] >= thresholds[name], ax=ax, colorbar=False,
                                            display_labels=["On time", "Delayed"], values_format=",")
    ax.set_title(f"{name}\n(threshold {thresholds[name]:.2f})", fontsize=10)
plt.tight_layout(); savefig("fig14_confusion_matrices")
""")

md(r"""
### 5.4 Statistical reliability: day-level block bootstrap
""")
code(r"""
from sklearn.metrics import roc_auc_score, average_precision_score
rng = np.random.default_rng(RANDOM_STATE)
days = test.FL_DATE.values; uniq = np.unique(days)
idx_by_day = {d: np.where(days == d)[0] for d in uniq}
yt = y_test.values; names = list(fitted)
boot = {n: {"ROC-AUC": [], "PR-AUC": []} for n in names}
for b in range(200):
    pick = rng.choice(uniq, size=len(uniq), replace=True)
    idx = np.concatenate([idx_by_day[d] for d in pick])
    for n in names:
        boot[n]["ROC-AUC"].append(roc_auc_score(yt[idx], test_proba[n][idx]))
        boot[n]["PR-AUC"].append(average_precision_score(yt[idx], test_proba[n][idx]))
ci = pd.DataFrame({n: {f"{m} 95% CI": f"[{np.percentile(v,2.5):.3f}, {np.percentile(v,97.5):.3f}]" for m, v in boot[n].items()} for n in names}).T
display(ci)
top2 = results.loc[names, "PR-AUC"].astype(float).nlargest(2).index.tolist()
diff = np.array(boot[top2[0]]["PR-AUC"]) - np.array(boot[top2[1]]["PR-AUC"])
STATS["paired"] = {"a": top2[0], "b": top2[1], "mean": float(diff.mean()), "lo": float(np.percentile(diff, 2.5)),
                   "hi": float(np.percentile(diff, 97.5)), "share_pos": float((diff > 0).mean())}
print(f"PR-AUC difference {top2[0]} - {top2[1]}: mean {diff.mean():.4f}, 95% CI [{np.percentile(diff,2.5):.4f}, {np.percentile(diff,97.5):.4f}], share > 0: {(diff > 0).mean():.2f}")
""")
code(r"""
from sklearn.calibration import calibration_curve
fig, ax = plt.subplots(figsize=(6, 4.6))
for name in names:
    fp, mp = calibration_curve(y_test, test_proba[name], n_bins=15, strategy="quantile")
    ax.plot(mp, fp, marker=".", label=name)
ax.plot([0, 1], [0, 1], "k--", lw=1); ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed delay rate")
ax.set_title("Calibration curves (test)"); ax.legend(fontsize=8); ax.set_xlim(0, .8); ax.set_ylim(0, .8)
savefig("fig15_calibration")
""")

md(r"""
### 5.6 Why the temporal split matters: random vs temporal evaluation
""")
code(r"""
from sklearn.model_selection import train_test_split
best_name = results.loc[names, "PR-AUC"].astype(float).idxmax()
a, b = train_test_split(rand_sub, test_size=0.2, random_state=RANDOM_STATE, stratify=rand_sub[TARGET])
rand_pipe = make_pipeline(best_name, **best_params[best_name]).fit(a[ALL_FEATURES], a[TARGET])
p_rand = rand_pipe.predict_proba(b[ALL_FEATURES])[:, 1]
split_cmp = pd.DataFrame({"Random 80/20 split": [roc_auc_score(b[TARGET], p_rand), average_precision_score(b[TARGET], p_rand)],
                          "Temporal split (test)": [results.loc[best_name, "ROC-AUC"], results.loc[best_name, "PR-AUC"]]},
                         index=["ROC-AUC", "PR-AUC"]).astype(float).round(4)
del rand_sub, a, b, rand_pipe; gc.collect()
print("Model:", best_name); split_cmp
""")

md(r"""
### 5.7 Interpretation: permutation importance
""")
code(r"""
from sklearn.inspection import permutation_importance
final_pipe = fitted[best_name]
Xs = X_test.sample(60_000, random_state=RANDOM_STATE); ys = y_test.loc[Xs.index]
pi = permutation_importance(final_pipe, Xs, ys, scoring="average_precision", n_repeats=3, random_state=RANDOM_STATE, n_jobs=1)
imp = pd.Series(pi.importances_mean, index=ALL_FEATURES).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(8, 6.5))
imp.head(20)[::-1].plot.barh(ax=ax, xerr=pd.Series(pi.importances_std, index=ALL_FEATURES)[imp.head(20).index[::-1]], color="#4C72B0")
ax.set_xlabel("Mean drop in PR-AUC when shuffled"); ax.set_title(f"Permutation importance — {best_name} (test sample)")
savefig("fig16_permutation_importance")
imp.head(10).round(4)
""")
code(r"""
lr = fitted["Logistic Regression"]
coefs = pd.Series(lr.named_steps["model"].coef_[0], index=lr.named_steps["pre"].get_feature_names_out())
coefs.index = coefs.index.str.replace(r"^(num|low|high)__", "", regex=True)
coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(12).round(3).to_frame("coefficient (log-odds per SD)")
""")

md(r"""
### 5.8 Error analysis
""")
code(r"""
ea = test[["FL_DATE", "OP_UNIQUE_CARRIER", "DEP_TIME_BLOCK", TARGET]].assign(p=test_proba[best_name], pred=(test_proba[best_name] >= thresholds[best_name]).astype(int))
def seg(g):
    return pd.Series({"flights": len(g), "delay_rate": g[TARGET].mean(),
                      "ROC-AUC": roc_auc_score(g[TARGET], g.p) if g[TARGET].nunique() > 1 else np.nan,
                      "recall": ((g.pred == 1) & (g[TARGET] == 1)).sum() / max((g[TARGET] == 1).sum(), 1)})
by_carrier = ea.groupby("OP_UNIQUE_CARRIER", observed=True).apply(seg).sort_values("ROC-AUC")
by_block = ea.groupby("DEP_TIME_BLOCK", observed=True).apply(seg)
display(by_carrier.round(3)); display(by_block.round(3))
by_carrier.to_csv(MODELS / "by_carrier.csv")
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
by_carrier["ROC-AUC"].plot.bar(ax=ax[0], color="#8172B3"); ax[0].axhline(results.loc[best_name,"ROC-AUC"], color="r", ls="--"); ax[0].set_title("Test ROC-AUC by carrier"); ax[0].set_ylim(.5, .85)
dd = ea.groupby("FL_DATE").agg(actual=(TARGET, "mean"), predicted=("p", "mean"))
dd.plot(ax=ax[1], marker="."); ax[1].set_title("Daily delay rate: actual vs mean predicted (test)")
plt.tight_layout(); savefig("fig17_error_analysis")
""")

# ----------------------------------------------------------------------------- 6
md(r"""
## 6. Save artefacts for the Streamlit app and the report
""")
code(r"""
import joblib
joblib.dump(final_pipe, MODELS / "final_model.joblib", compress=3)
(MODELS / "logistic_regression.joblib").unlink(missing_ok=True)
meta = {"final_model": best_name, "threshold": thresholds[best_name], "thresholds": thresholds,
        "best_params": {k: {p: (v.item() if hasattr(v, "item") else v) for p, v in d.items()} for k, d in best_params.items()},
        "features": ALL_FEATURES, "split": {k: {kk: str(vv) for kk, vv in v.items()} for k, v in split_tbl.T.to_dict().items()},
        "clean_log": clean_log, "fit_seconds": fit_times, "fit_rows": fit_rows, "rows_operated": STATS["rows_operated"], "rows_raw": STATS["rows_raw"],
        "cancelled_or_diverted": STATS["cancelled"] + STATS["diverted"], "n_airports": STATS["n_airports"], "data_months": data_months}
(MODELS / "metadata.json").write_text(json.dumps(meta, indent=2, default=str))
results.astype(float).to_csv(MODELS / "test_metrics.csv")
pd.DataFrame(val_metrics).T.astype(float).to_csv(MODELS / "validation_metrics.csv")
ci.to_csv(MODELS / "bootstrap_ci.csv"); split_cmp.to_csv(MODELS / "split_comparison.csv")
imp.to_csv(MODELS / "permutation_importance.csv")
pd.concat({k: v[["params", "mean_test_score", "rank_test_score"]] for k, v in search_results.items()}).to_csv(MODELS / "search_results.csv")
(MODELS / "eda_stats.json").write_text(json.dumps(STATS, indent=2, default=str))
pred_sample = test.copy()
for n in names: pred_sample[f"p_{n}"] = test_proba[n]
pred_sample = pred_sample.sample(100_000, random_state=RANDOM_STATE)
for c in ["OP_UNIQUE_CARRIER", "ORIGIN", "DEST", "DEP_TIME_BLOCK"]: pred_sample[c] = pred_sample[c].astype(str)
pred_sample.to_parquet(MODELS / "test_predictions_sample.parquet", index=False)
print("Saved:", sorted(p.name for p in MODELS.iterdir()))
""")
md(r"""
## 7. Summary
The printed tables above contain the exact values. They are discussed in full in the report.
""")

nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "language_info": {"name": "python"}}
out = Path(__file__).resolve().parents[1] / "notebooks" / "flight_delay_analysis.ipynb"
nbf.write(nb, out); print("wrote", out)

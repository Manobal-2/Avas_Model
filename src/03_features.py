
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

df = pd.read_csv(DATA_DIR / "daily_item_sales.csv", parse_dates=["date"])

if "sku_key" not in df.columns:
    df["sku_key"] = (
        df["outlet_id"].astype(str) + "_" +
        df["item_code"].fillna("").astype(str) + "_" +
        df["item"].astype(str).str.lower().str.strip()
    )

df = df.sort_values(["sku_key", "date"]).copy()

df["dayofweek"] = df["date"].dt.dayofweek
df["day"] = df["date"].dt.day
df["month"] = df["date"].dt.month
df["weekofyear"] = df["date"].dt.isocalendar().week.astype(int)
df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
df["is_month_start"] = df["date"].dt.is_month_start.astype(int)
df["is_month_end"] = df["date"].dt.is_month_end.astype(int)

fest_file = ROOT / "data" / "festivals.csv"

if fest_file.exists():
    fest = pd.read_csv(fest_file, parse_dates=["date"])
    fest_dates = fest["date"].dropna().drop_duplicates().sort_values()

    def festival_distance(date):
        previous = fest_dates[fest_dates <= date]
        upcoming = fest_dates[fest_dates >= date]

        since = (date - previous.max()).days if len(previous) else 60
        until = (upcoming.min() - date).days if len(upcoming) else 60

        return min(since, 60), min(until, 60)

    distances = df["date"].apply(festival_distance)

    df["days_since_festival"] = distances.apply(lambda x: x[0])
    df["days_to_festival"] = distances.apply(lambda x: x[1])

    df["festival_window"] = (
        (df["days_since_festival"] <= 3) |
        (df["days_to_festival"] <= 14)
    ).astype(int)
else:
    df["days_since_festival"] = 60
    df["days_to_festival"] = 60
    df["festival_window"] = 0

group = df.groupby("sku_key")["qty"]

for lag in [1, 7, 14, 28]:
    df[f"lag_{lag}"] = group.shift(lag)

for window in [7, 14, 28]:
    df[f"rolling_mean_{window}"] = group.transform(
        lambda x: x.shift(1).rolling(window, min_periods=1).mean()
    )

df["rolling_std_7"] = group.transform(
    lambda x: x.shift(1).rolling(7, min_periods=2).std()
)

df["rolling_std_28"] = group.transform(
    lambda x: x.shift(1).rolling(28, min_periods=2).std()
)

df.to_csv(DATA_DIR / "features.csv", index=False)

print("Feature engineering completed")
print("Rows:", len(df))
print("SKUs:", df["sku_key"].nunique())
print("Date range:", df["date"].min(), "to", df["date"].max())
print("Columns:", list(df.columns))


from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"

model = joblib.load(MODEL_DIR / "xgboost_model.pkl")

with open(MODEL_DIR / "model_metadata.json") as file:
    metadata = json.load(file)

features = metadata["features"]
sku_mapping = metadata["sku_mapping"]

df = pd.read_csv(
    DATA_DIR / "daily_item_sales.csv",
    parse_dates=["date"]
)

fest_file = ROOT / "data" / "festivals.csv"

if fest_file.exists():
    fest = pd.read_csv(fest_file, parse_dates=["date"])
    festival_dates = fest["date"].dropna().drop_duplicates().sort_values()
else:
    festival_dates = pd.Series([], dtype="datetime64[ns]")

def festival_features(date):
    previous = festival_dates[festival_dates <= date]
    upcoming = festival_dates[festival_dates >= date]

    since = (date - previous.max()).days if len(previous) else 60
    until = (upcoming.min() - date).days if len(upcoming) else 60

    return min(since, 60), min(until, 60)

forecast_rows = []

for sku_key, group in df.groupby("sku_key"):
    if sku_key not in sku_mapping:
        continue

    group = group.sort_values("date")

    history = group.set_index("date")["qty"].asfreq("D")

    if history.isna().any():
        print("Skipping", sku_key, "- missing dates")
        continue

    history = history.astype(float).tolist()
    last_date = group["date"].max()

    item_name = group["item"].iloc[-1]
    outlet_id = group["outlet_id"].iloc[-1]
    sku_id = sku_mapping[sku_key]

    for step in range(1, 8):
        date = last_date + pd.Timedelta(days=step)

        since, until = festival_features(date)

        row = {
            "sku_id": sku_id,
            "dayofweek": date.dayofweek,
            "day": date.day,
            "month": date.month,
            "weekofyear": int(date.isocalendar().week),
            "is_weekend": int(date.dayofweek >= 5),
            "is_month_start": int(date.is_month_start),
            "is_month_end": int(date.is_month_end),
            "days_since_festival": since,
            "days_to_festival": until,
            "festival_window": int(since <= 3 or until <= 14),
            "lag_1": history[-1] if len(history) >= 1 else 0,
            "lag_7": history[-7] if len(history) >= 7 else 0,
            "lag_14": history[-14] if len(history) >= 14 else 0,
            "lag_28": history[-28] if len(history) >= 28 else 0,
            "rolling_mean_7": np.mean(history[-7:]) if history else 0,
            "rolling_mean_14": np.mean(history[-14:]) if history else 0,
            "rolling_mean_28": np.mean(history[-28:]) if history else 0,
            "rolling_std_7": np.std(history[-7:], ddof=1) if len(history) >= 2 else 0,
            "rolling_std_28": np.std(history[-28:], ddof=1) if len(history) >= 2 else 0
        }

        X = pd.DataFrame([row]).reindex(columns=features, fill_value=0)

        prediction = float(model.predict(X)[0])
        prediction = max(prediction, 0)

        history.append(prediction)

        forecast_rows.append({
            "date": date,
            "outlet_id": outlet_id,
            "item": item_name,
            "sku_key": sku_key,
            "forecast_qty": round(prediction, 2)
        })

forecast = pd.DataFrame(forecast_rows)

forecast.to_csv(
    OUTPUT_DIR / "next_7_days_forecast.csv",
    index=False
)

print("\nForecast completed")
print(forecast.to_string(index=False))
print("\nSaved outputs/next_7_days_forecast.csv")


from pathlib import Path
import warnings
import numpy as np
import pandas as pd

from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_DIR / "daily_item_sales.csv", parse_dates=["date"])

if "sku_key" not in df.columns:
    df["sku_key"] = (
        df["outlet_id"].astype(str) + "_" +
        df["item_code"].fillna("").astype(str) + "_" +
        df["item"].astype(str).str.lower().str.strip()
    )

results = []
predictions = []

for sku, group in df.groupby("sku_key"):
    group = group.sort_values("date")

    series = group.set_index("date")["qty"].asfreq("D")

    if series.isna().any():
        print("Skipping", sku, "- missing dates need checking")
        continue

    if len(series) < 60:
        print("Skipping", sku, "- needs at least 60 days")
        continue

    train = series.iloc[:-14]
    test = series.iloc[-14:]

    candidates = [
        ((1, 0, 0), (0, 0, 0, 0)),
        ((0, 1, 1), (0, 0, 0, 0)),
        ((1, 1, 1), (0, 0, 0, 0))
    ]

    if len(train) >= 90:
        candidates.append(((1, 0, 1), (1, 0, 1, 7)))

    best_aic = np.inf
    best_result = None
    best_order = None
    best_seasonal = None

    for order, seasonal_order in candidates:
        try:
            fitted = SARIMAX(
                train,
                order=order,
                seasonal_order=seasonal_order,
                enforce_stationarity=False,
                enforce_invertibility=False
            ).fit(disp=False)

            if fitted.aic < best_aic:
                best_aic = fitted.aic
                best_result = fitted
                best_order = order
                best_seasonal = seasonal_order

        except Exception:
            continue

    if best_result is None:
        print("Could not fit:", sku)
        continue

    forecast = best_result.forecast(steps=len(test))
    forecast = np.maximum(forecast, 0)

    actual = test.values
    predicted = np.asarray(forecast)

    denominator = np.abs(actual).sum()

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    wape = (
        np.abs(actual - predicted).sum() / denominator
        if denominator else np.nan
    )

    results.append({
        "sku_key": sku,
        "order": str(best_order),
        "seasonal_order": str(best_seasonal),
        "AIC": best_aic,
        "MAE": mae,
        "RMSE": rmse,
        "WAPE": wape
    })

    for date, actual_value, forecast_value in zip(
        test.index, actual, predicted
    ):
        predictions.append({
            "date": date,
            "sku_key": sku,
            "actual": actual_value,
            "arima_prediction": forecast_value
        })

    print("Completed:", sku)

pd.DataFrame(results).to_csv(
    OUTPUT_DIR / "arima_results.csv", index=False
)

pd.DataFrame(predictions).to_csv(
    OUTPUT_DIR / "arima_test_predictions.csv", index=False
)

print("\nARIMA evaluation completed")
print("Results saved in outputs/arima_results.csv")
print("Predictions saved in outputs/arima_test_predictions.csv")

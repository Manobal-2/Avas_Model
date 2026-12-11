
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"

xgb_file = OUTPUT_DIR / "xgboost_test_predictions.csv"
arima_file = OUTPUT_DIR / "arima_test_predictions.csv"

if not xgb_file.exists():
    raise FileNotFoundError("Run 04_train_model.py first.")

xgb = pd.read_csv(xgb_file, parse_dates=["date"])

xgb = xgb.rename(columns={
    "qty": "actual",
    "xgboost_prediction": "xgboost"
})

xgb["baseline"] = xgb["baseline_prediction"]

frames = [
    xgb[["date", "sku_key", "actual", "baseline", "xgboost"]]
]

if arima_file.exists():
    arima = pd.read_csv(arima_file, parse_dates=["date"])

    comparison = xgb[
        ["date", "sku_key", "actual", "baseline", "xgboost"]
    ].merge(
        arima[["date", "sku_key", "arima_prediction"]],
        on=["date", "sku_key"],
        how="inner"
    )
else:
    comparison = xgb[
        ["date", "sku_key", "actual", "baseline", "xgboost"]
    ]

def calculate_metrics(actual, predicted):
    denominator = np.abs(actual).sum()

    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "WAPE": (
            np.abs(actual - predicted).sum() / denominator
            if denominator else np.nan
        ),
        "Bias": (
            (predicted.sum() - actual.sum()) / denominator
            if denominator else np.nan
        )
    }

model_columns = ["baseline", "xgboost"]

if "arima_prediction" in comparison.columns:
    model_columns.append("arima_prediction")

rows = []

for model_name in model_columns:
    metrics = calculate_metrics(
        comparison["actual"],
        comparison[model_name]
    )

    metrics["model"] = model_name
    rows.append(metrics)

results = pd.DataFrame(rows)

results.to_csv(
    OUTPUT_DIR / "model_comparison.csv", index=False
)

comparison.to_csv(
    OUTPUT_DIR / "combined_test_predictions.csv", index=False
)

print("\nModel comparison:")
print(results.round(4))
print("\nSaved outputs/model_comparison.csv")


from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from xgboost import XGBRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "outputs"
MODEL_DIR = ROOT / "models"

OUTPUT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_DIR / "features.csv", parse_dates=["date"])
df = df.sort_values(["date", "sku_key"]).reset_index(drop=True)

if df["date"].nunique() < 60:
    raise ValueError(
        "At least 60 distinct dates are required for this training setup. "
        "Add more actual daily sales data."
    )

df["sku_id"] = pd.Categorical(df["sku_key"]).codes

excluded = [
    "date", "item", "item_code", "outlet_id",
    "category", "sku_key", "qty", "revenue"
]

features = [
    col for col in df.columns
    if col not in excluded
    and pd.api.types.is_numeric_dtype(df[col])
]

df[features] = df[features].replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=features + ["qty"]).copy()

dates = np.array(sorted(df["date"].unique()))
test_days = 14

test_dates = dates[-test_days:]
train_dates = dates[:-test_days]

train = df[df["date"].isin(train_dates)].copy()
test = df[df["date"].isin(test_dates)].copy()

if train["date"].nunique() < 35:
    raise ValueError("Not enough training dates after the test split.")

X_train = train[features]
y_train = train["qty"]

X_test = test[features]
y_test = test["qty"]

unique_train_dates = np.array(sorted(train["date"].unique()))

cv_splits = []
validation_size = 7
minimum_train_size = 28

for start in range(
    minimum_train_size,
    len(unique_train_dates) - validation_size + 1,
    validation_size
):
    fit_dates = unique_train_dates[:start]
    validation_dates = unique_train_dates[start:start + validation_size]

    fit_idx = np.where(train["date"].isin(fit_dates))[0]
    val_idx = np.where(train["date"].isin(validation_dates))[0]

    if len(fit_idx) and len(val_idx):
        cv_splits.append((fit_idx, val_idx))

if len(cv_splits) < 2:
    raise ValueError(
        "Not enough dates for at least two chronological validation folds."
    )

model = XGBRegressor(
    objective="reg:squarederror",
    eval_metric="mae",
    random_state=42,
    n_jobs=1
)

param_grid = {
    "n_estimators": [200, 400],
    "max_depth": [3, 5],
    "learning_rate": [0.03, 0.07],
    "subsample": [0.8],
    "colsample_bytree": [0.8]
}

search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    scoring="neg_mean_absolute_error",
    cv=cv_splits,
    n_jobs=-1,
    verbose=1
)

search.fit(X_train, y_train)

best_model = search.best_estimator_
predictions = best_model.predict(X_test)
predictions = np.maximum(predictions, 0)

test["xgboost_prediction"] = predictions
test["baseline_prediction"] = test["lag_1"].clip(lower=0)

def wape(actual, predicted):
    denominator = np.abs(actual).sum()
    if denominator == 0:
        return np.nan
    return np.abs(actual - predicted).sum() / denominator

def bias(actual, predicted):
    denominator = np.abs(actual).sum()
    if denominator == 0:
        return np.nan
    return (predicted.sum() - actual.sum()) / denominator

results = pd.DataFrame([
    {
        "model": "Baseline lag 1",
        "MAE": mean_absolute_error(y_test, test["baseline_prediction"]),
        "RMSE": np.sqrt(mean_squared_error(y_test, test["baseline_prediction"])),
        "WAPE": wape(y_test, test["baseline_prediction"]),
        "Bias": bias(y_test, test["baseline_prediction"])
    },
    {
        "model": "XGBoost",
        "MAE": mean_absolute_error(y_test, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
        "WAPE": wape(y_test, predictions),
        "Bias": bias(y_test, predictions)
    }
])

print("\nBest parameters:")
print(search.best_params_)

print("\nTest results:")
print(results.round(4))

test[
    ["date", "outlet_id", "item", "sku_key", "qty",
     "baseline_prediction", "xgboost_prediction"]
].to_csv(OUTPUT_DIR / "xgboost_test_predictions.csv", index=False)

importance = pd.DataFrame({
    "feature": features,
    "importance": best_model.feature_importances_
}).sort_values("importance", ascending=False)

importance.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)

joblib.dump(best_model, MODEL_DIR / "xgboost_model.pkl")

metadata = {
    "features": features,
    "sku_mapping": {
        str(key): int(value)
        for key, value in zip(
            pd.Categorical(df["sku_key"]).categories,
            range(len(pd.Categorical(df["sku_key"]).categories))
        )
    },
    "test_start": str(test["date"].min().date()),
    "test_end": str(test["date"].max().date())
}

with open(MODEL_DIR / "model_metadata.json", "w") as file:
    json.dump(metadata, file, indent=4)

print("\nTraining completed")
print("Model saved in models/xgboost_model.pkl")
print("Predictions saved in outputs/xgboost_test_predictions.csv")
print("Feature importance saved in outputs/feature_importance.csv")

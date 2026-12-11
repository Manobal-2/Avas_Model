
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "raw"
OUTPUT_DIR = ROOT / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

files = list(RAW_DIR.glob("daily_item_sales_*.csv"))

if not files:
    raise FileNotFoundError(
        "No daily_item_sales_*.csv files found in data/raw"
    )

required_columns = [
    "transaction_date",
    "outlet_id",
    "item_name",
    "item_code",
    "quantity",
    "net_amount",
    "status",
    "category"
]

frames = []

for file in files:
    df = pd.read_csv(file, dtype={"item_code": str})

    missing = [c for c in required_columns if c not in df.columns]

    if missing:
        raise ValueError(f"{file.name} is missing columns: {missing}")

    df = df[required_columns].copy()

    df["transaction_date"] = pd.to_datetime(
        df["transaction_date"], errors="coerce"
    )

    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
    df["net_amount"] = pd.to_numeric(df["net_amount"], errors="coerce")

    df["item_name"] = df["item_name"].astype(str).str.strip()
    df["item_code"] = df["item_code"].fillna("").astype(str).str.strip()
    df["outlet_id"] = df["outlet_id"].astype(str).str.strip()
    df["category"] = df["category"].fillna("Unknown").astype(str).str.strip()

    df["status"] = df["status"].fillna("").astype(str).str.lower().str.strip()

    df = df.dropna(subset=[
        "transaction_date",
        "quantity",
        "net_amount"
    ])

    df = df[
        (df["item_name"] != "") &
        (df["item_name"].str.lower() != "nan")
    ]

    excluded_statuses = [
        "cancelled",
        "canceled",
        "void",
        "refunded"
    ]

    df = df[~df["status"].isin(excluded_statuses)]

    frames.append(df)

sales = pd.concat(frames, ignore_index=True)

sales["date"] = sales["transaction_date"].dt.normalize()

sales = sales.rename(columns={
    "item_name": "item",
    "quantity": "qty",
    "net_amount": "revenue"
})

sales["item_code"] = sales["item_code"].fillna("")

daily = (
    sales.groupby(
        ["date", "outlet_id", "item", "item_code", "category"],
        as_index=False
    )
    .agg(
        qty=("qty", "sum"),
        revenue=("revenue", "sum")
    )
)

daily = daily.sort_values(
    ["outlet_id", "item", "item_code", "date"]
).reset_index(drop=True)

daily.to_csv(
    OUTPUT_DIR / "daily_item_sales.csv",
    index=False
)

summary = (
    daily.groupby(
        ["outlet_id", "item", "item_code", "category"],
        as_index=False
    )
    .agg(
        total_qty=("qty", "sum"),
        total_revenue=("revenue", "sum"),
        active_days=("date", "nunique")
    )
)

summary.to_csv(
    OUTPUT_DIR / "item_sales_summary.csv",
    index=False
)

print("\nDaily sales preparation completed")

print("Source files:", len(files))
print("Raw records:", len(sales))
print("Daily item records:", len(daily))
print("Unique items:", daily["item"].nunique())
print("Date range:", daily["date"].min().date(), "to", daily["date"].max().date())
print("Outlets:", daily["outlet_id"].unique())

print("\nTotal quantity:", round(daily["qty"].sum(), 2))
print("Total revenue:", round(daily["revenue"].sum(), 2))

print("\nFiles saved:")
print("data/processed/daily_item_sales.csv")
print("data/processed/item_sales_summary.csv")

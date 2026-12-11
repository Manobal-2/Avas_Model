"""
Output: data/raw/daily_sales.csv  with columns: date, item, qty
Run   : python src/00_make_sample_data.py
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
dates = pd.date_range("2025-03-01", "2026-12-07")
fest = pd.read_csv("data/festivals.csv", parse_dates=["date"])

# item name -> (average daily qty, is it a festival-heavy item)
items = {"Delhi Samosa": (60, False), "Ghee Jalebi": (12, False), "Motichoor Laddu": (10, True),
         "Kaju Katli": (5, True), "Rasgulla": (15, False), "Thekua": (4, True),
         "Khasta Kachori": (30, False), "Sundae": (8, False)}

rows = []
for item, (base, festive) in items.items():
    for d in dates:
        mult = 1.3 if d.dayofweek >= 5 else 1.0              # weekend bump
        near = (fest["date"] - d).dt.days                     # days until each festival
        if festive and ((near >= 0) & (near <= 7)).any():
            mult *= 2.5                                       # week before festival
        qty = rng.poisson(base * mult)
        rows.append((d, item, qty))

pd.DataFrame(rows, columns=["date", "item", "qty"]).to_csv("data/raw/daily_sales.csv", index=False)
print("saved data/raw/daily_sales.csv", len(rows), "rows")

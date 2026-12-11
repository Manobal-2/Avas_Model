import pandas as pd
import matplotlib.pyplot as plt

items = pd.read_csv("data/processed/item_sales_summary.csv")
cats = pd.read_csv("data/processed/category_sales.csv")

# ---- top 15 items by revenue ----
top = items.sort_values("revenue", ascending=False).head(15)
print(top[["item", "qty", "revenue"]])

plt.figure(figsize=(9, 6))
plt.barh(top["item"][::-1], top["revenue"][::-1])
plt.title("Top 15 items by revenue (1 Mar - 7 Dec 2026)")
plt.xlabel("Revenue (Rs)")
plt.tight_layout()
plt.savefig("outputs/top_items.png")
plt.close()

# ---- how much of sales comes from the top items (80/20 check) ----
items = items.sort_values("revenue", ascending=False)
items["cum_share"] = items["revenue"].cumsum() / items["revenue"].sum()
n80 = (items["cum_share"] <= 0.8).sum() + 1
print(f"\n{n80} of {len(items)} items give 80% of revenue")

# ---- category share ----
cats["share_pct"] = cats["net_amount"] / cats["net_amount"].sum() * 100
cats = cats.sort_values("net_amount", ascending=False)
print(cats[["category", "net_amount", "share_pct"]].head(10))

plt.figure(figsize=(9, 6))
plt.barh(cats["category"].head(12)[::-1], cats["net_amount"].head(12)[::-1])
plt.title("Top 12 categories by net amount")
plt.tight_layout()
plt.savefig("outputs/top_categories.png")
plt.close()

# ---- festival categories (picked by name) ----
words = ["holi", "ganesh", "karwa", "festiv", "gifting", "seasonal", "winter"]
mask = cats["category"].str.lower().apply(lambda c: any(w in c for w in words))
fest = cats[mask]
print("\nFestival categories:")
print(fest[["category", "net_amount", "orders"]])
print("Festival total:", round(fest["net_amount"].sum()), "Rs")

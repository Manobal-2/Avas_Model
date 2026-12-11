# Magadhi Mewa Inventory Forecasting (Sarjapur shop)

Goal: forecast daily sales per item so we can plan production and purchase, and reduce waste and sold-out days.

Status: code is ready and tested on FAKE sample data. Real data so far is only period totals (1 Mar to 7 Dec 2026), which is enough for exploring but not for forecasting. The model starts working properly when we get the bill-wise daily export.

## What I took from the M5 Walmart work

I read the GitHub repo (keshusharmamrt/M5-Walmart-Sales-Forecasting). The Kaggle starter notebook page did not load for me, so for that one I only used the general approach of the M5 starter notebooks (EDA by category, weekday and month).

| M5 idea | What we do here |
|---|---|
| Wide sales table turned into one row per day and item | 02_prepare_daily_data.py |
| Calendar columns (weekday, month, week, month start) | 03_features.py |
| SNAP / event days as columns | Festival columns (days to festival, flag per festival) |
| Lag and rolling mean features, shifted so no future data leaks | Lags 7, 14, 21, 28 and rolling means, shifted 7 days (our horizon is 7 days, M5 used 28) |
| LightGBM model | LightGBM with Tweedie loss |
| Time based validation (last days as test) | Last 8 weeks as test, never shuffle |
| WRMSSE metric | WAPE and Bias, simpler and easy to explain to the shop |
| Hierarchy (store, category, item) | Later, when we have more shops |


## Folder

```
mm-forecast/
  data/
    raw/                  real exports go here (not pushed to GitHub)
    processed/            cleaned files
    festivals.csv         festival dates (please check and extend)
  src/
    00_make_sample_data.py   fake daily data for testing only
    01_explore_reports.py    charts from the current Petpooja totals
    02_prepare_daily_data.py clean bills to one row per date and item
    03_features.py           calendar, festival, lag columns
    04_train_model.py        baseline vs LightGBM, results and charts
  outputs/                charts and predictions
  requirements.txt
  .gitignore
  README.md
```

## Run order

```
python src/01_explore_reports.py        # works on real totals now
python src/00_make_sample_data.py       # only until real daily data arrives
python src/02_prepare_daily_data.py
python src/03_features.py
python src/04_train_model.py
```

On the sample data (fake) the model got WAPE 0.18 against 0.25 for the baseline. This only proves the code runs. The numbers mean nothing for the shop.



## What to do next

1. Petpooja: export Item Wise Sales Detail (bill-wise, with date and time) for all the dates available. The Item Wise Sales Report we have is a total only. Save in `data/raw/daily_sales.csv`.
2. Change `COLUMN_MAP` in `02_prepare_daily_data.py` to the real column names. Remove cancelled and void bills there.
3. Fix item names and pack sizes (Delhi Samosa 1 pc and 5 pcs, 250 gm and 500 gm jalebi). Decide per item whether to forecast pieces or kg.
4. Check `festivals.csv` dates and add past years once older data comes.
5. Note the days an item sold out. Sales on those days are lower than real demand.
6. Start with the top 30 to 50 items (170 items make 80 percent of revenue). Slow items later.
7. Run steps 02 to 04 on real data. If LightGBM does not beat the baseline on the last 8 weeks, keep the baseline for that item.
8. Add production and wastage logs so we can set stock to avoid waste, not only predict sales.
9. Next code files to add: `05_forecast_next_7_days.py` (future dates, using the latest sales) and `06_ingredients.py` (forecast times recipe quantity, from the Petpooja conversion recipes).
10. Test next to the current method for 4 weeks before using it for real.
11. When other shops and more years arrive, add `shop` as a column and train one model for all.

## Known limits

- Festival effect cannot be learned well from one year. With 2 to 3 years it will improve. Until then, check festival weeks by hand.
- Sample data in this repo is fake.
- Festival dates are from my knowledge, please verify them against a calendar.

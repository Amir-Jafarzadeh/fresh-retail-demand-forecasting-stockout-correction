"""Step 1 - I loaded the dataset, checked it and prepared it for the next steps.

FreshRetailNet-50K comes as one table that is already joined (sales, stock status, discount, promotion,
holiday and weather). It has two files with the same columns: train (90 days) and eval (the next 7 days).
I put them in one table with one row per store, product and day, because the models need the full timeline.

I checked the data before I used it, because the next steps only work if no day is missing or repeated.
The script stops if one of these checks fails.

Output: data/processed/daily.parquet (one row per store x product x day, 97 days)
        data/processed/hourly_sales.npy, hourly_stock.npy  (rows x 24 hours, same row order)
Report: reports/tables/data_quality.csv   the result of every check
"""
import numpy as np
import pandas as pd

from config import KEYS, PROCESSED, SOURCE_EVAL, SOURCE_TRAIN, TAB


def main():
    # I put the history and the test week together in order to prepare all 97 days in the same way.
    df = pd.concat([pd.read_parquet(SOURCE_TRAIN), pd.read_parquet(SOURCE_EVAL)], ignore_index=True)
    # The date comes as text, so I converted it in order to sort and compare the days.
    df["date"] = pd.to_datetime(df["dt"], format="%Y-%m-%d")
    # I sorted by series and day because the next steps read the table as series x days.
    key = KEYS + ["date"]
    df = df.sort_values(key).reset_index(drop=True)

    # I put the hourly values into two tables (rows x 24) because it is much faster to calculate on them.
    hs = np.stack(df["hours_sale"].to_numpy()).astype(np.float32)
    st = np.stack(df["hours_stock_status"].to_numpy()).astype(np.int8)

    # I counted the out-of-stock hours in trading hours (06:00-22:00) and in the full day. I mostly use
    # the first one, because an empty shelf at night does not lose sales.
    df["stockout_hours_open"] = st[:, 6:22].sum(1).astype("int8")
    df["stockout_hours_24"] = st.sum(1).astype("int8")

    # ---------------- checks ----------------
    n_series = len(df[KEYS].drop_duplicates())
    n_days = (df["date"].max() - df["date"].min()).days + 1
    checks = {
        "rows": len(df),
        "series (store x product)": n_series,
        "days": n_days,
        "duplicate rows (same store, product and day)": int(df.duplicated(key).sum()),
        # Every series should have every day, so I compared the rows I have with the rows I expect.
        "missing rows (series x days - rows)": n_series * n_days - len(df),
        "empty values": int(df.isna().sum().sum()) + int(np.isnan(hs).sum()),
        "negative sales": int((df["sale_amount"] < 0).sum()) + int((hs < 0).sum()),
        # The 24 hourly sales should add up to the daily sales. I allowed a small difference for rounding.
        "rows where hourly sales do not add up to daily sales": int((np.abs(hs.sum(1) - df["sale_amount"]) > 0.001).sum()),
        # The dataset has its own count of out-of-stock trading hours, so I compared it with mine.
        "rows where my stockout hours differ from the dataset": int((df["stockout_hours_open"] != df["stock_hour6_22_cnt"]).sum()),
    }
    report = pd.DataFrame({"check": list(checks), "value": list(checks.values())})
    report.to_csv(TAB / "data_quality.csv", index=False)
    print(report.to_string(index=False))
    # The first three are only sizes. All the others count problems, so they have to be 0.
    problems = {k: v for k, v in list(checks.items())[3:] if v != 0}
    assert not problems, f"the data has problems: {problems}"

    # I dropped the columns I replaced above in order to keep the file small.
    df = df.drop(columns=["dt", "hours_sale", "hours_stock_status", "stock_hour6_22_cnt"])
    df.to_parquet(PROCESSED / "daily.parquet", index=False)
    np.save(PROCESSED / "hourly_sales.npy", hs)
    np.save(PROCESSED / "hourly_stock.npy", st)


if __name__ == "__main__":
    main()

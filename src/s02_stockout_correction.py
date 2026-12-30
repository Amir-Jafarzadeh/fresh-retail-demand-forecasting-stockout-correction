"""Step 2 - I found the out-of-stock hours and estimated the demand they hid.

I did this because when a product is out of stock, sales are lower than what customers wanted.
If I train on raw sales, the model learns that those days had low demand, which is wrong.

How I did it (by hour):
 1. I calculated how each series usually sells over the day. I used only the hours when the item
    was in stock, because the empty hours would make the pattern wrong. When a series had few
    in-stock hours, I moved its pattern closer to the average of its category.
 2. For a day with stockouts, I checked what share (p) of a normal day the in-stock hours cover.
    I divided the sales of those hours by p in order to get the full-day demand. For example,
    3 units sold in hours that usually make 60% of the day means 3 / 0.6 = 5 units of demand.
    I never went below what was really sold.
 3. If p was under 0.3 (P_MIN), I did not trust that day because it has too little information.
    I used the average of the well-stocked days in the 14 days before it.

I used only past data, because in real life I would not have the sales of the week I am forecasting:
 - I made the correction two times, once for the validation week and once for the test week. Each one
   calculates the hourly pattern only with data up to its own forecast start.
 - The average in point 3 looks only back. In my first version the window also looked 7 days ahead, so
   some sales from the forecast week got into the training data. I changed it in order to fix this.
 - At the end I changed all the sales after the forecast start and checked that nothing before it
   moved, in order to prove that no future data gets in.

How I checked it: I took days that were fully in stock, hid some hours using real stockout
patterns from other days, and measured how much of the hidden sales I got back.

Output: data/processed/daily_corrected.parquet (adds demand_corrected_val, demand_corrected_test,
        in_stock_share, stockout_day)
"""
import matplotlib
# I used Agg because I only save the charts to files and do not open a window.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import FIG, FOLDS, PROCESSED, SEED, TAB, TRAIN_END, WARMUP
from metrics import bias, wape

P_MIN = 0.3        # under this in-stock share I use the days before it, because the day has too little data
SHRINK_K = 10.0    # I gave the category pattern the weight of 10 days, in order to help series with little data


LOOKBACK = 14      # I looked 14 days back because it is 2 full weeks, so every weekday counts the same


def hourly_profiles(hs, st, train_mask, cat):
    """I calculated the share of daily demand in each hour for every series (24 values that sum to 1).

    hs = hourly sales, st = hourly stockout flag (1 = out of stock), both series x days x 24.
    """
    # I kept only the in-stock hours up to the day the forecast starts.
    inst = (1 - st) * train_mask[None, :, None]
    sales_in = (hs * inst).sum(1)                   # (S,24)
    n_in = inst.sum(1).astype(np.float64)           # (S,24)
    # I divided by the number of in-stock hours in order to get the average sales per hour.
    # I used "where" because some hours were never in stock and I cannot divide by zero.
    rate = np.divide(sales_in, n_in, out=np.zeros_like(sales_in, dtype=np.float64), where=n_in > 0)
    # I turned each series into shares before I averaged the category, because otherwise the big
    # sellers would decide the whole pattern.
    tot = rate.sum(1, keepdims=True)
    shape = np.divide(rate, tot, out=np.full_like(rate, 1 / 24), where=tot > 0)
    cat_shape = pd.DataFrame(shape).groupby(cat).transform("mean").to_numpy()
    # I mixed the series pattern with the category pattern. The more in-stock days a series has,
    # the more I trust its own pattern.
    series_shape = (n_in * shape + SHRINK_K * cat_shape) / (n_in + SHRINK_K)
    return series_shape / series_shape.sum(1, keepdims=True)


def recover(hs, st, prof):
    """I estimated the full-day demand from the in-stock hours. I returned the demand and the share p."""
    inst = 1 - st
    # p = how much of a normal day the in-stock hours cover.
    p = (prof[:, None, :] * inst).sum(2)                         # (S,D)
    obs_in = (hs * inst).sum(2)
    # I scaled the in-stock sales up to a full day.
    rate = np.divide(obs_in, p, out=np.zeros_like(obs_in), where=p > 0)
    est_h = rate[..., None] * prof[:, None, :]
    # I changed only the out-of-stock hours, and I took the bigger value because demand cannot be
    # lower than what was sold.
    filled = np.where(st == 1, np.maximum(hs, est_h), hs)
    return filled.sum(2), p


def local_level(demand, clean):
    """I took the average of the well-stocked days in the 14 days before each day.

    I left out the day itself and all the later days, because I want to use only what I would know in real life.
    """
    x = pd.DataFrame(np.where(clean, demand, np.nan).T)
    past = x.shift(1)
    lvl = past.rolling(LOOKBACK, min_periods=2).mean()
    # I used all the earlier well-stocked days when the last 14 days had fewer than 2 of them.
    lvl = lvl.fillna(past.expanding(min_periods=1).mean())
    # At the start of the history there can be no earlier day. There I used the other days of the first
    # 28 days. This is safe because no forecast starts before day 28.
    first = x.iloc[:WARMUP]
    others = (first.sum() - first.fillna(0)) / (first.notna().sum() - first.notna()).replace(0, np.nan)
    lvl = lvl.fillna(others)
    return np.nan_to_num(lvl.T.to_numpy(), nan=0.0)


def correct(hs, st, prof):
    """I put both methods together: scale up when there is enough data, recent average when there is not."""
    dem, p = recover(hs, st, prof)
    obs = hs.sum(2)
    # I called a day well stocked when at least 80% of its normal demand hours were in stock.
    clean = p >= 0.8
    lvl = local_level(dem, clean)
    low = p < P_MIN
    dem = np.where(low, np.maximum(obs, lvl), dem)
    return dem, p


def check_no_future(hs, st, cat, last_day):
    """I changed everything after the forecast start and checked that the corrected history stays the same.

    If it moved, some future data would be getting in, so I stop the script.
    """
    past = np.arange(hs.shape[1]) <= last_day
    hs2, st2 = hs.copy(), st.copy()
    hs2[:, ~past] = hs2[:, ~past] * 5 + 1
    st2[:, ~past] = 1 - st2[:, ~past]
    before = correct(hs, st, hourly_profiles(hs, st, past.astype(float), cat))[0]
    after = correct(hs2, st2, hourly_profiles(hs2, st2, past.astype(float), cat))[0]
    assert np.array_equal(before[:, past], after[:, past]), "future data changed the corrected history"


def main():
    rng = np.random.default_rng(SEED)
    df = pd.read_parquet(PROCESSED / "daily.parquet")
    hs_flat = np.load(PROCESSED / "hourly_sales.npy").astype(np.float64)
    st_flat = np.load(PROCESSED / "hourly_stock.npy")
    dates = np.sort(df["date"].unique())
    # I reshaped the data to series x days x hours because step 1 saved it in that order.
    S, D = len(df) // len(dates), len(dates)
    hs, st = hs_flat.reshape(S, D, 24), st_flat.reshape(S, D, 24)
    train_mask = (dates <= np.datetime64(TRAIN_END)).astype(np.float64)
    cat = df["third_category_id"].to_numpy()[::D]

    # I made one correction per week I forecast. The test one comes last, and I also use it for the summary,
    # the masking test and the charts below, because it covers the full history.
    for fold in ("val", "test"):
        past = dates <= np.datetime64(FOLDS[fold])
        prof = hourly_profiles(hs, st, past.astype(np.float64), cat)
        dem, p = correct(hs, st, prof)
        df[f"demand_corrected_{fold}"] = dem.ravel().astype(np.float32)
        # I checked 5,000 series because it is enough to find a mistake in the code and it is fast.
        check_no_future(hs[::10], st[::10], cat[::10], int(np.flatnonzero(past)[-1]))
        print(f"[{fold}] no future data in the corrected history", flush=True)
    df["in_stock_share"] = p.ravel().astype(np.float32)
    # I marked a day as a stockout day if at least one trading hour was out of stock.
    df["stockout_day"] = (df["stockout_hours_open"] > 0).astype("int8")
    df.to_parquet(PROCESSED / "daily_corrected.parquet", index=False)

    # ---------------- summary ----------------
    # I used only history here because I want to describe the past, not the test week.
    hist = df["date"] <= TRAIN_END
    h = df[hist]
    so = h["stockout_day"] == 1
    summ = {
        "days with any stockout in trading hours (6-22h)": so.mean(),
        "days fully out of stock in trading hours": (h["stockout_hours_open"] == 16).mean(),
        "share of trading hours out of stock": h["stockout_hours_open"].sum() / (16 * len(h)),
        "observed sales (history, normalised units)": h["sale_amount"].sum(),
        "reconstructed demand (history)": h["demand_corrected_test"].sum(),
        "demand uplift overall": h["demand_corrected_test"].sum() / h["sale_amount"].sum() - 1,
        "demand uplift on stockout days": h.loc[so, "demand_corrected_test"].sum() / h.loc[so, "sale_amount"].sum() - 1,
        "days rebuilt from recent level (in-stock share < 0.3)": (h["in_stock_share"] < P_MIN).mean(),
        "mean sales: stockout days / in-stock days (raw)": h.loc[so, "sale_amount"].mean() / h.loc[~so, "sale_amount"].mean(),
        "mean demand: stockout days / in-stock days (corrected)": h.loc[so, "demand_corrected_test"].mean() / h.loc[~so, "demand_corrected_test"].mean(),
    }

    # ---------------- masking test ----------------
    # I cannot see the true demand on real stockout days. So I took days where I know it, hid some
    # hours myself and tried to get them back, in order to check my method.
    tm = train_mask.astype(bool)
    clean_idx = np.argwhere((st[:, tm, 6:22].sum(2) == 0))           # days with no stockout, so I know the true demand
    # I took 300,000 random days because it is enough for a stable result and still fast.
    pick = clean_idx[rng.choice(len(clean_idx), size=min(300_000, len(clean_idx)), replace=False)]
    so_idx = np.argwhere(st[:, tm, 6:22].sum(2) > 0)
    # I copied the stockout hours from real days because random hours would not look realistic.
    donors = so_idx[rng.choice(len(so_idx), size=len(pick), replace=True)]
    true_h = hs[pick[:, 0], pick[:, 1]]                                # (N,24)
    mask = st[donors[:, 0], donors[:, 1]]                               # the real stockout hours I copied
    # I deleted the sales in those hours, like a real stockout does.
    cens_h = true_h * (1 - mask)
    pr = prof[pick[:, 0]]
    # I treated each day as its own small series in order to reuse the same function.
    rec, pp = recover(cens_h[:, None, :], mask[:, None, :], pr)
    rec, pp = rec[:, 0], pp[:, 0]
    # I used the recent average when p was too low, same as in the real correction. The average never
    # includes the tested day itself, because that would make the test too easy.
    lvl = local_level(dem, p >= 0.8)[pick[:, 0], pick[:, 1]]
    rec = np.where(pp < P_MIN, np.maximum(cens_h.sum(1), lvl), rec)
    truth, cens = true_h.sum(1), cens_h.sum(1)
    hidden = mask[:, 6:22].sum(1)
    rows = []
    # I split the result by how many hours were hidden, because long stockouts are harder to recover.
    for name, sel in [("all", np.ones(len(truth), bool)), ("1-4 h out", (hidden >= 1) & (hidden <= 4)),
                      ("5-10 h out", (hidden >= 5) & (hidden <= 10)), ("11-16 h out", hidden >= 11)]:
        lost = truth[sel].sum() - cens[sel].sum()
        rows.append({"stockout pattern": name, "days": int(sel.sum()),
                     "censored WAPE": wape(truth[sel], cens[sel]), "censored bias": bias(truth[sel], cens[sel]),
                     "recovered WAPE": wape(truth[sel], rec[sel]), "recovered bias": bias(truth[sel], rec[sel]),
                     "share of hidden demand recovered": (rec[sel].sum() - cens[sel].sum()) / lost if lost > 0 else np.nan})
    val = pd.DataFrame(rows)
    val.to_csv(TAB / "stockout_recovery_validation.csv", index=False, float_format="%.4f")
    pd.Series(summ).to_csv(TAB / "stockout_summary.csv", header=["value"], float_format="%.4f")
    print(pd.Series(summ).round(4).to_string())
    print(val.round(4).to_string(index=False))

    # ---------------- charts ----------------
    plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
    # 1. I plotted stockouts and demand by hour in order to see when the shelves are empty.
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    hours = np.arange(24)
    ax.bar(hours, st[:, tm].mean((0, 1)), color="#c8ccd4", label="share of item-days out of stock")
    ax2 = ax.twinx()
    ax2.plot(hours, prof.mean(0), color="#2a6fdb", lw=2, label="in-stock demand profile")
    ax.set_xlabel("hour of day"); ax.set_ylabel("out-of-stock share"); ax2.set_ylabel("share of daily demand")
    ax2.spines["top"].set_visible(False)
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, -0.01), ncol=2, frameon=False)
    ax.set_title("Stockouts build up through the afternoon and evening", loc="left")
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(FIG / "stockout_by_hour.png"); plt.close(fig)

    # 2. I plotted one series before and after the correction in order to make it easy to understand.
    # I picked a good seller with stockouts on 40-70% of its days because the effect is clear there.
    so_rate = (st[:, tm, 6:22].sum(2) > 0).mean(1)
    mean_sales = hs[:, tm].sum(2).mean(1)
    cand = np.flatnonzero((so_rate > 0.4) & (so_rate < 0.7) & (mean_sales > np.quantile(mean_sales, 0.8)))
    s = cand[0]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    x = dates[tm]
    obs_s, dem_s, so_s = hs[s, tm].sum(1), dem[s, tm], st[s, tm, 6:22].sum(1)
    for i in np.flatnonzero(so_s > 0):
        ax.axvspan(x[i] - np.timedelta64(12, "h"), x[i] + np.timedelta64(12, "h"), color="#f3d9d0", lw=0, alpha=min(1, 0.25 + so_s[i] / 16))
    ax.plot(x, obs_s, color="#8a8f98", lw=1.4, label="observed sales")
    ax.plot(x, dem_s, color="#2a6fdb", lw=1.6, label="reconstructed demand")
    ax.set_title("One store-product: shaded days had stockouts (darker = more hours out)", loc="left")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(FIG / "stockout_example_series.png"); plt.close(fig)

    # 3. I plotted the error of raw sales vs my estimate in order to show the result of the masking test.
    # I skipped the first row because it is the total.
    fig, ax = plt.subplots(figsize=(6.5, 3))
    v = val.iloc[1:]
    xx = np.arange(len(v))
    ax.bar(xx - 0.2, v["censored WAPE"], 0.4, color="#c8ccd4", label="raw censored sales")
    ax.bar(xx + 0.2, v["recovered WAPE"], 0.4, color="#2a6fdb", label="reconstructed demand")
    ax.set_xticks(xx, v["stockout pattern"]); ax.set_ylabel("WAPE vs true demand")
    ax.set_title("Masking test: error against known demand", loc="left")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(FIG / "stockout_recovery_validation.png"); plt.close(fig)


if __name__ == "__main__":
    main()

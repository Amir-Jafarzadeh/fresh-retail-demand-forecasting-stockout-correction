"""I turned the daily table into arrays (series x days) and built the features here,
because all the models need the same data. I kept it in one file in order to not repeat it.
"""
import numpy as np
import pandas as pd

from config import FOLDS, PROCESSED, HORIZON

# These columns do not change over time, so I only need one value per series.
STATIC = ["store_id", "product_id", "city_id", "management_group_id",
          "first_category_id", "second_category_id", "third_category_id"]


def load_panel(cache=True):
    """I saved the arrays to a file after the first load because reading the full table again is slow."""
    f = PROCESSED / "panel.npz"
    if cache and f.exists():
        z = np.load(f, allow_pickle=True)
        return {k: z[k] for k in z.files}
    df = pd.read_parquet(PROCESSED / "daily_corrected.parquet")
    # I can reshape directly because step 1 gave me a complete grid sorted by series and date.
    dates = np.sort(df["date"].unique())
    D = len(dates)
    S = len(df) // D

    def m(c, dt=np.float32):
        return df[c].to_numpy().astype(dt).reshape(S, D)

    # I kept both raw sales and corrected demand in order to compare them later.
    # "clean" = no stockout in trading hours.
    P = {
        "dates": dates,
        "y_raw": m("sale_amount"),
        "promo": m("activity_flag"),
        "discount": m("discount"),
        "holiday": m("holiday_flag")[0],
        "temp": m("avg_temperature"),
        "precpt": m("precpt"),
        "so_hours": m("stockout_hours_open"),
        "clean": m("stockout_hours_open") == 0,
    }
    # I loaded one corrected demand per week I forecast, because each one uses only data up to its own start day.
    for fold in FOLDS:
        P[f"y_corr_{fold}"] = m(f"demand_corrected_{fold}")
    for c in STATIC:
        # I took every D-th row because each series has D rows with the same static values.
        P[c] = df[c].to_numpy()[::D]
    np.savez(f, **P)
    return P


def origin_index(P, date_str):
    """I converted the date to its position in the arrays, because the models work with positions."""
    return int(np.flatnonzero(P["dates"] == np.datetime64(date_str))[0])


def _slope(Y):
    """I fitted a straight line per series and kept the slope in order to measure the trend."""
    n = Y.shape[1]
    x = np.arange(n) - (n - 1) / 2
    return (Y * x).sum(1) / (x ** 2).sum()


def make_features(P, y, o, series=None):
    """I built the features for the 7 days after day o.

    I used the target only up to day o, because the later days are what I want to forecast.
    For the 7 target days I used promotion, discount, holiday and weather as known values.
    Note: the weather is the actual weather of those days, in real life it would be a forecast.

    I divided the sales features by the 28-day average of the series, in order to train one model
    on both small and big sellers. I returned one table with one row per series and day ahead.
    """
    idx = np.arange(y.shape[0]) if series is None else series
    Y = y[idx, : o + 1].astype(np.float64)
    last28, last7, last14 = Y[:, -28:], Y[:, -7:], Y[:, -14:]
    # I added 0.05 because some series have almost no sales and I did not want to divide by zero.
    scale = last28.mean(1) + 0.05
    s = scale[:, None]
    promo_hist = P["promo"][idx, o - 27: o + 1]
    hol_hist = np.broadcast_to(P["holiday"][o - 27: o + 1], last28.shape)
    so_hist = P["so_hours"][idx, o - 6: o + 1]

    # I compared average sales with the flag on vs off, in order to see how much each series reacts
    # to a promotion or a holiday. I used 1 (no effect) when there was nothing to compare.
    def lift(flag):
        on = np.where(flag == 1, last28, np.nan)
        off = np.where(flag == 0, last28, np.nan)
        with np.errstate(all="ignore"):
            r = np.nanmean(on, 1) / (np.nanmean(off, 1) + 0.05)
        return np.clip(np.nan_to_num(r, nan=1.0), 0, 5)

    # These features are the same for all 7 target days, so I calculated them once.
    base = {
        "level7": last7.mean(1) / scale,
        "level14": last14.mean(1) / scale,
        "std28": last28.std(1) / scale,
        "last": Y[:, -1] / scale,
        "trend28": _slope(last28) / scale,
        "trend14": _slope(last14) / scale,
        "promo_lift28": lift(promo_hist),
        "holiday_lift28": lift(hol_hist),
        "promo_share28": promo_hist.mean(1),
        "stockout_hours7": so_hist.mean(1),
        "log_scale": np.log(scale),
    }
    dow_hist = (P["dates"][o - 27: o + 1].astype("datetime64[D]").view("int64") - 4) % 7  # I shifted by 4 so Monday = 0
    frames = []
    # I made one block per day ahead, because lag, weekday and promotion change with the target day.
    for h in range(1, HORIZON + 1):
        t = o + h
        dow = int((P["dates"][t].astype("datetime64[D]").view("int64") - 4) % 7)
        # I picked the same weekdays from the last 28 days because sales have a weekly pattern.
        same = last28[:, dow_hist == dow]
        f = dict(base)
        f.update({
            "h": np.full(len(idx), h),
            "dow": np.full(len(idx), dow),
            "lag7": Y[:, t - 7] / scale,
            "lag14": Y[:, t - 14] / scale,
            "dow_mean28": same.mean(1) / scale,
            "holiday": np.full(len(idx), P["holiday"][t]),
            "promo": P["promo"][idx, t],
            "discount": P["discount"][idx, t],
            "discount_vs_avg": P["discount"][idx, t] - P["discount"][idx, o - 27: o + 1].mean(1),
            "temp": P["temp"][idx, t],
            "precpt": P["precpt"][idx, t],
            "first_category_id": P["first_category_id"][idx],
            "second_category_id": P["second_category_id"][idx],
            "third_category_id": P["third_category_id"][idx],
            "city_id": P["city_id"][idx],
            "series": idx,
            "t": np.full(len(idx), t),
        })
        frames.append(pd.DataFrame(f))
    X = pd.concat(frames, ignore_index=True)
    # I kept the scale in order to turn the predictions back to real units later.
    X["scale"] = np.tile(scale, HORIZON)
    return X


# This is the final list of columns I gave to the models. I left out series, t and scale because
# they are only helpers.
FEATURES = ["h", "dow", "level7", "level14", "std28", "last", "trend28", "trend14", "lag7", "lag14", "dow_mean28",
            "promo_lift28", "holiday_lift28", "promo_share28", "stockout_hours7", "log_scale",
            "holiday", "promo", "discount", "discount_vs_avg", "temp", "precpt",
            "first_category_id", "second_category_id", "third_category_id", "city_id"]

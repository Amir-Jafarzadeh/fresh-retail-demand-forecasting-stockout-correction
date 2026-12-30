"""Step 6 - I scored all the models with WAPE, MAPE, R2, MAE and RMSE and picked the best one.

I compared the forecasts with the observed sales. My main scores use only the in-stock days (no
stockout between 06:00 and 22:00), because on the other days the sales are lower than the real demand. I also reported the scores on all days.

I made two comparisons:
  * all 50,000 series: only the models that ran on every series
  * the sample (2,000 series in run_all.sh): all eight methods on the same series and days
I picked the model with the lowest WAPE on the validation week (06-19..06-25). I used the test
week (06-26..07-02) only to confirm it, because choosing on the test week would not be fair.

I also saved every forecast in data/processed/predictions_{val,test}.parquet, in order to calculate
other metrics later without training again.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import FIG, FOLDS, HORIZON, PROCESSED, TAB
from metrics import bias, mae, mape, r2, rmse, wape
from panel import load_panel, origin_index

PRED = PROCESSED / "preds"
# I wrote readable names in order to use them in the tables and charts.
NAMES = {"linear_regression": "Linear Regression", "random_forest": "Random Forest", "xgboost": "XGBoost",
         "lstm": "LSTM", "sarima": "SARIMA(X)", "ets": "ETS (Holt-Winters)", "theta": "Theta",
         "seasonal_naive": "Seasonal naive"}
KIND = {"linear_regression": "ML", "random_forest": "ML", "xgboost": "ML", "lstm": "ML",
        "sarima": "Statistical", "ets": "Statistical", "theta": "Statistical", "seasonal_naive": "Statistical"}
FULL = ["linear_regression", "random_forest", "xgboost", "lstm", "seasonal_naive"]
# I ran these only on the sample because they are slow.
SAMPLE_ONLY = ["sarima", "ets", "theta"]
# I trained these on recorded sales too, in order to compare.
RAW_TARGET = ["seasonal_naive", "linear_regression", "xgboost"]


def truth(P, O):
    """I returned the real sales of the 7 days and marked the days I can trust (in stock)."""
    sl = slice(O + 1, O + 1 + HORIZON)
    y = P["y_raw"][:, sl]
    instock = P["clean"][:, sl]
    return y, instock


def load(fold, m, idx=None, suffix=""):
    """I loaded the forecasts, and kept only the sample series when I passed idx."""
    if m in SAMPLE_ONLY:
        return np.load(PRED / f"{fold}__{m}__sample.npy")
    p = np.load(PRED / f"{fold}__{m}{suffix}.npy")
    return p if idx is None else p[idx]


def score(y, p, mask):
    """I calculated all the metrics only on the days in the mask."""
    y, p = y[mask], p[mask]
    return {"WAPE": wape(y, p), "MAPE": mape(y, p), "R2": r2(y, p), "MAE": mae(y, p), "RMSE": rmse(y, p),
            "Bias": bias(y, p)}


def save_predictions(P, fold, O, idx):
    """I saved one row per series and day with the real sales and every forecast next to each other."""
    y, instock = truth(P, O)
    S = len(y)
    d = {"store_id": np.repeat(P["store_id"], HORIZON), "product_id": np.repeat(P["product_id"], HORIZON),
         "date": np.tile(P["dates"][O + 1: O + 1 + HORIZON], S), "sales": y.ravel(), "in_stock": instock.ravel(),
         "in_sample": np.repeat(np.isin(np.arange(S), idx), HORIZON)}
    for m in FULL:
        d[m] = load(fold, m).ravel()
    for m in SAMPLE_ONLY:
        # These models ran only on the sample, so I left the other series empty.
        full = np.full(y.shape, np.nan, dtype=np.float32)
        full[idx] = load(fold, m)
        d[m] = full.ravel()
    for m in RAW_TARGET:
        d[f"{m}__trained_on_recorded_sales"] = load(fold, m, suffix="__rawtarget").ravel()
    pd.DataFrame(d).to_parquet(PROCESSED / f"predictions_{fold}.parquet", index=False)


def main():
    P = load_panel()
    idx = np.load(PROCESSED / "sample_series.npy")
    folds = {fold: origin_index(P, day) for fold, day in FOLDS.items()}
    # I scored every model on both weeks, on in-stock days and on all days, in order to see if the
    # ranking stays the same.
    rows = []
    for fold, O in folds.items():
        save_predictions(P, fold, O, idx)
        y, inst = truth(P, O)
        allm = np.ones_like(inst)
        for m in FULL:
            p = load(fold, m)
            for days, mask in [("in-stock days", inst), ("all days", allm)]:
                rows.append({"scope": "full panel (50,000)", "fold": fold, "days": days, "model": m, **score(y, p, mask)})
        for m in FULL + SAMPLE_ONLY:
            p = load(fold, m, idx)
            for days, mask in [("in-stock days", inst[idx]), ("all days", allm[idx])]:
                rows.append({"scope": f"sample ({len(idx):,})", "fold": fold, "days": days, "model": m,
                             **score(y[idx], p, mask)})
    res = pd.DataFrame(rows)
    res.to_csv(TAB / "model_scores_long.csv", index=False, float_format="%.6f")

    def wide(scope, days):
        """I turned the long table into one row per model, because it is easier to read."""
        r = res[(res["scope"] == scope) & (res["days"] == days)]
        w = r.pivot_table(index="model", columns="fold", values=["WAPE", "MAPE", "R2", "MAE", "RMSE", "Bias"])
        w.columns = [f"{b} {a}" for a, b in w.columns]
        w = w[["val WAPE", "test WAPE", "val MAPE", "test MAPE", "val R2", "test R2", "val MAE", "test MAE",
               "val RMSE", "test RMSE", "test Bias"]].sort_values("val WAPE")
        w.insert(0, "type", [KIND[m] for m in w.index])
        w.index = [NAMES[m] for m in w.index]
        return w

    sample_scope = f"sample ({len(idx):,})"
    tables = {
        "results_sample_instock": wide(sample_scope, "in-stock days"),
        "results_full_instock": wide("full panel (50,000)", "in-stock days"),
        "results_sample_alldays": wide(sample_scope, "all days"),
        "results_full_alldays": wide("full panel (50,000)", "all days"),
    }
    for k, t in tables.items():
        t.to_csv(TAB / f"{k}.csv", float_format="%.6f")
        print(f"\n== {k} ==\n{t.round(4).to_string()}")

    # ---------------- model selection ----------------
    # The tables are sorted by validation WAPE, so the first row is my choice. I added its test rank
    # in order to see if it is also the best on the new week.
    full = tables["results_full_instock"]
    samp = tables["results_sample_instock"]
    best = samp.index[0]
    sel = pd.DataFrame({
        "best on sample (val WAPE)": [best],
        "its test WAPE": [samp.loc[best, "test WAPE"]],
        "rank on test (sample)": [int(samp["test WAPE"].rank().loc[best])],
        "best on full panel (val WAPE)": [full.index[0]],
        "its test WAPE (full)": [full.loc[full.index[0], "test WAPE"]],
        "rank on test (full)": [int(full["test WAPE"].rank().loc[full.index[0]])],
    })
    sel.to_csv(TAB / "model_selection.csv", index=False, float_format="%.6f")
    print("\n", sel.T.to_string())

    # ---------------- how to read R2 ----------------
    # I scored one very simple forecast: the average recorded sales of each item in the last 28 days. It knows
    # nothing about weekdays or promotions, so its R2 comes only from knowing which items sell more.
    ref = []
    for fold, O in folds.items():
        y, inst = truth(P, O)
        flat = np.repeat(P["y_raw"][:, O - 27: O + 1].mean(1)[:, None], HORIZON, axis=1)
        for scope, sel in [("full panel (50,000)", slice(None)), (sample_scope, idx)]:
            ref.append({"scope": scope, "fold": fold, "model": "28-day item average",
                        **score(y[sel], flat[sel], inst[sel])})
    ref = pd.DataFrame(ref)
    ref.to_csv(TAB / "r2_reference.csv", index=False, float_format="%.6f")
    print("\n", ref.round(4).to_string(index=False))

    # ---------------- raw sales vs corrected demand ----------------
    # I compared the same model trained on raw sales and on corrected demand, in order to see what the
    # stockout correction changes. I looked at bias too because WAPE alone does not show it.
    O = folds["test"]
    y, inst = truth(P, O)
    rr = []
    ycorr = P["y_corr_test"][:, O + 1: O + 1 + HORIZON]
    allm = np.ones_like(inst)
    for m in RAW_TARGET:
        for tgt, suf in [("raw sales", "__rawtarget"), ("reconstructed demand", "")]:
            p = load("test", m, suffix=suf)
            a, b, c = score(y, p, inst), score(y, p, allm), score(ycorr, p, allm)
            rr.append({"model": NAMES[m], "trained on": tgt,
                       "WAPE in-stock days": a["WAPE"], "R2 in-stock days": a["R2"],
                       "MAE in-stock days": a["MAE"], "RMSE in-stock days": a["RMSE"], "Bias in-stock days": a["Bias"],
                       "WAPE all days vs sales": b["WAPE"], "Bias all days vs sales": b["Bias"],
                       "WAPE all days vs reconstructed demand": c["WAPE"], "Bias all days vs reconstructed demand": c["Bias"]})
    rr = pd.DataFrame(rr)
    rr.to_csv(TAB / "raw_vs_corrected_target.csv", index=False, float_format="%.6f")
    print("\n", rr.round(4).to_string(index=False))

    # ---------------- by day ahead, promotion and holiday ----------------
    # I split the error by day ahead because the later days are usually harder to forecast.
    hz = []
    for m in FULL:
        p = load("test", m)
        for h in range(HORIZON):
            hz.append({"model": NAMES[m], "h": h + 1, "WAPE": wape(y[:, h][inst[:, h]], p[:, h][inst[:, h]])})
    hz = pd.DataFrame(hz)
    hz.pivot(index="h", columns="model", values="WAPE").to_csv(TAB / "wape_by_horizon_test.csv", float_format="%.6f")
    # I split it by promotion and holiday in order to see where the models have more problems.
    promo = P["promo"][:, O + 1: O + 1 + HORIZON] == 1
    hol = np.broadcast_to(P["holiday"][O + 1: O + 1 + HORIZON], y.shape) == 1
    seg = []
    for m in FULL:
        p = load("test", m)
        for name, msk in [("promo days", promo), ("non-promo days", ~promo), ("holiday days", hol), ("non-holiday days", ~hol)]:
            mm = inst & msk
            seg.append({"model": NAMES[m], "segment": name, "WAPE": wape(y[mm], p[mm])})
    seg = pd.DataFrame(seg).pivot(index="model", columns="segment", values="WAPE")
    seg.to_csv(TAB / "wape_by_segment_test.csv", float_format="%.6f")
    print("\n", seg.round(4).to_string())

    # ---------------- charts ----------------
    plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
    # I plotted all the models together: bars = test week, dots = validation week, blue = ML, orange = statistical.
    t = samp.sort_values("test WAPE")
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    yy = np.arange(len(t))[::-1]
    colors = ["#2a6fdb" if k == "ML" else "#e07b39" for k in t["type"]]
    ax.barh(yy, t["test WAPE"], color=colors, height=0.6)
    ax.scatter(t["val WAPE"], yy, color="#222", s=14, zorder=3, label="validation week")
    for yi, v, vv in zip(yy, t["test WAPE"], t["val WAPE"]):
        ax.text(max(v, vv) + 0.006, yi, f"{v:.3f}", va="center", fontsize=8)
    ax.set_yticks(yy, t.index)
    ax.set_xlabel("WAPE on in-stock days (lower is better)")
    ax.set_title(f"Test-week WAPE (bars) vs validation week (dots), {len(idx):,}-series sample", loc="left")
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1, 1.02))
    ax.set_xlim(0, t[["test WAPE", "val WAPE"]].max().max() * 1.22)
    fig.tight_layout(); fig.savefig(FIG / "model_comparison_wape.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    # I plotted the error by day ahead in order to see how it changes over the week.
    pv = hz.pivot(index="h", columns="model", values="WAPE")
    for c in pv.columns:
        ax.plot(pv.index, pv[c], marker="o", ms=3, lw=1.5, label=c)
    ax.set_xlabel("days ahead"); ax.set_ylabel("WAPE (in-stock days)")
    ax.set_title("Error by forecast horizon, test week, all 50,000 series", loc="left")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(FIG / "wape_by_horizon.png"); plt.close(fig)

    # I plotted 3 random series in order to look at real forecasts and not only at the scores.
    rng = np.random.default_rng(3)
    ex = rng.choice(idx, 3, replace=False)
    fig, axes = plt.subplots(3, 1, figsize=(8, 6.5), sharex=True)
    d = P["dates"]
    for ax, s in zip(axes, ex):
        hist = slice(O - 27, O + 1)
        ax.plot(d[hist], P["y_raw"][s, hist], color="#8a8f98", lw=1.2, label="observed sales")
        ax.plot(d[hist], P["y_corr_test"][s, hist], color="#222", lw=1.2, ls="--", label="reconstructed demand")
        fut = d[O + 1: O + 1 + HORIZON]
        ax.plot(fut, P["y_raw"][s, O + 1: O + 1 + HORIZON], color="#8a8f98", lw=1.2, marker="o", ms=3)
        # I looked up the position in the sample, because the statistical models have only the sample rows.
        j = int(np.flatnonzero(idx == s)[0])
        for m, c in [("xgboost", "#2a6fdb"), ("lstm", "#7b4fd6"), ("sarima", "#e07b39")]:
            p = load("test", m)[s] if m not in SAMPLE_ONLY else load("test", m)[j]
            ax.plot(fut, p, color=c, lw=1.6, label=NAMES[m])
        # I drew a line where the forecast starts.
        ax.axvline(d[O], color="#bbb", lw=0.8)
        ax.set_title(f"store {P['store_id'][s]}, product {P['product_id'][s]}", loc="left", fontsize=8)
    axes[0].legend(frameon=False, fontsize=7, ncol=3, loc="upper left")
    import matplotlib.dates as mdates
    axes[-1].xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.TU))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    fig.tight_layout(); fig.savefig(FIG / "example_forecasts.png"); plt.close(fig)


if __name__ == "__main__":
    main()

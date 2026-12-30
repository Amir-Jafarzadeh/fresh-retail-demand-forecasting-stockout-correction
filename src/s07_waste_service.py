"""Step 7 - I compared the models on waste (overstock) and service level (demand met).

WAPE treats a forecast that is too high and one that is too low in the same way. For a store they are
different problems: too high means waste, too low means customers who find an empty shelf. So I
imagined a store that stocks exactly what the model predicts, in order to see both sides:
  * overstock  = units stocked but not sold / total sales
  * demand met = units the customers could buy / total sales

This is a simple simulation. No stock is left for the next day and there is no safety stock. I used
only the in-stock days, because on the other days I do not know the real demand.

I did not need the forecasts again, because WAPE and bias already contain the answer:
  WAPE = overstock + unmet demand   and   bias = overstock - unmet demand
So overstock = (WAPE + bias) / 2 and unmet demand = (WAPE - bias) / 2.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import FIG, TAB
from s06_evaluate import KIND, NAMES


def split_error(wape, bias):
    """I split the total error into the too-high part (overstock) and the too-low part (unmet demand)."""
    return (wape + bias) / 2, (wape - bias) / 2


def cost_range(t, model):
    """I calculated when a model is the cheapest choice, because waste and missed sales can cost different amounts.

    The result is a range for (cost of one missed unit) / (cost of one wasted unit).
    """
    low, high = 0.0, np.inf
    for other in t.index.drop(model):
        more_waste = t.loc[other, "overstock"] - t.loc[model, "overstock"]
        more_met = t.loc[other, "demand met"] - t.loc[model, "demand met"]
        if more_met > 0:
            # The other model meets more demand, so it wins only when a missed unit is expensive enough.
            high = min(high, more_waste / more_met)
        elif more_met < 0:
            # The other model meets less demand, so it wins only when a missed unit is cheap enough.
            low = max(low, more_waste / more_met)
        elif more_waste < 0:
            # Same demand met with less waste, so the other model is always better.
            high = -np.inf
    # I returned empty values when no cost makes this model the cheapest.
    return (low, high) if low <= high else (np.nan, np.nan)


def main():
    res = pd.read_csv(TAB / "model_scores_long.csv")
    # I used the sample because it is the only place where all eight methods have the same series and days.
    res = res[res["scope"].str.startswith("sample") & (res["days"] == "in-stock days")].copy()
    res["overstock"], unmet = split_error(res["WAPE"], res["Bias"])
    res["demand met"] = 1 - unmet

    # ---------------- all eight methods ----------------
    w = res.pivot(index="model", columns="fold", values=["overstock", "demand met", "WAPE"])
    w.columns = [f"{fold} {name}" for name, fold in w.columns]
    w = w[["val overstock", "test overstock", "val demand met", "test demand met", "val WAPE", "test WAPE"]]
    # I sorted by validation WAPE in order to keep the same order as in the model comparison.
    w = w.sort_values("val WAPE")
    w.insert(0, "type", [KIND[m] for m in w.index])
    w.index = pd.Index([NAMES[m] for m in w.index], name="model")
    w.to_csv(TAB / "waste_service_sample.csv", float_format="%.6f")
    print(w.round(4).to_string())

    # ---------------- when is each model the cheapest? ----------------
    rows = []
    for fold in ["val", "test"]:
        t = w[[f"{fold} overstock", f"{fold} demand met"]].set_axis(["overstock", "demand met"], axis=1)
        for m in t.index:
            low, high = cost_range(t, m)
            rows.append({"week": fold, "model": m, "cheapest from": low, "cheapest to": high})
    costs = pd.DataFrame(rows).dropna()
    costs.to_csv(TAB / "waste_service_cost_range.csv", index=False, float_format="%.2f")
    print("\ncost of a missed unit / cost of a wasted unit\n", costs.round(2).to_string(index=False))

    # ---------------- recorded sales vs corrected demand ----------------
    # I added the versions trained on recorded sales, because a store without a model would repeat its
    # recorded sales. These ran on all 50,000 series.
    r = pd.read_csv(TAB / "raw_vs_corrected_target.csv")
    out = r[["model", "trained on"]].copy()
    out["overstock"], unmet = split_error(r["WAPE in-stock days"], r["Bias in-stock days"])
    out["demand met"] = 1 - unmet
    # I also compared with my estimated demand on all days, because in-stock days are the easier days.
    out["overstock, all days (est. demand)"], unmet = split_error(
        r["WAPE all days vs reconstructed demand"], r["Bias all days vs reconstructed demand"])
    out["demand met, all days (est. demand)"] = 1 - unmet
    out.to_csv(TAB / "waste_service_raw_vs_corrected.csv", index=False, float_format="%.6f")
    print("\n", out.round(4).to_string(index=False))

    # ---------------- chart ----------------
    # I plotted waste against demand met, because one bar chart per measure would hide the trade-off.
    plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
    kinds = w["type"].mask(w.index == "Seasonal naive", "Baseline")
    colors = {"ML": "#2a6fdb", "Statistical": "#e07b39", "Baseline": "#8a8f98"}
    labels = {"ML": "machine learning", "Statistical": "statistical", "Baseline": "baseline"}
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for kind, color in colors.items():
        p = w[kinds == kind]
        ax.scatter(p["test overstock"] * 100, p["test demand met"] * 100, s=60, color=color, label=labels[kind], zorder=3)
    for m, row in w.iterrows():
        # I put these two names below their dots because they were on top of the names next to them.
        below = m in ("ETS (Holt-Winters)", "Linear Regression")
        ax.annotate(m, (row["test overstock"] * 100, row["test demand met"] * 100), xytext=(0, -16 if below else 8),
                    textcoords="offset points", ha="center", fontsize=8,
                    fontweight="bold" if m == "XGBoost" else "normal")
    # I calculated the limits from the data, because fixed ones can cut off a model when the results change.
    x, y = w["test overstock"] * 100, w["test demand met"] * 100
    ax.set_xlim(x.min() - 1.5, x.max() + 1.5)
    ax.set_ylim(y.min() - 1, y.max() + 1)
    ax.grid(color="#e8eaee", lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("overstock (% of sales, lower is better)")
    ax.set_ylabel("demand met (%, higher is better)")
    ax.set_title("Waste vs demand met if the store stocks the forecast, test week", loc="left")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(FIG / "waste_vs_service.png"); plt.close(fig)


if __name__ == "__main__":
    main()

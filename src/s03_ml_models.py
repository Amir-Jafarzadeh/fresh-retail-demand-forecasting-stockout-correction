"""Step 3 - I trained the machine learning models: Linear Regression, Random Forest and XGBoost.

I trained one model on all 50,000 series, and not one model per series, because each series has
only 90 days of history and the model can learn more from all of them together.

I went back to many past days, built the features from the sales up to that day and used the next
7 days as the target. I did this in order to train in the same way as I forecast.

Two weeks to check the models:
  val  = I forecast 06-19..06-25 from 06-18, in order to choose the model
  test = I forecast 06-26..07-02 from 06-25 (the eval week), in order to confirm it
I trained on the corrected demand, and each week has its own version that uses only data up to its start day. I also trained some models on raw sales in order to compare.

Output: data/processed/preds/{fold}__{model}.npy  (50,000 x 7)
"""
import time

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

from config import FOLDS, HORIZON, PROCESSED, SEED
from panel import FEATURES, load_panel, make_features, origin_index

PRED = PROCESSED / "preds"
PRED.mkdir(exist_ok=True)
# I dropped these from Linear Regression because they are codes, and a straight line would read them as
# amounts. I add weekday and days ahead back below as 0/1 columns.
LR_DROP = ["first_category_id", "second_category_id", "third_category_id", "city_id", "dow", "h"]


def lr_design(X):
    """I prepared the columns for Linear Regression, because it needs more help than the tree models."""
    Z = X[[c for c in FEATURES if c not in LR_DROP]].copy()
    # I made 0/1 columns and skipped the first value, because the others already tell the model about it.
    for d in range(1, 7):
        Z[f"dow_{d}"] = (X["dow"] == d).astype(float)
    for h in range(2, HORIZON + 1):
        Z[f"h_{h}"] = (X["h"] == h).astype(float)
    # I multiplied the flag by the past effect, because a promotion does not help every series the same
    # and Linear Regression cannot find this alone.
    Z["promo_x_lift"] = X["promo"] * X["promo_lift28"]
    Z["holiday_x_lift"] = X["holiday"] * X["holiday_lift28"]
    return Z


def training_set(P, y, fold_origin, step=5):
    """I built the training rows from many past start days.

    I started 7 days before the forecast start, because then all the target days are already known.
    I went back 5 days each time in order to get different weekdays and keep the table small enough.
    I stopped at day 28 because the features need 28 days of history.
    """
    frames = []
    for o in range(fold_origin - HORIZON, 27, -step):
        X = make_features(P, y, o)
        X["target"] = y[X["series"].to_numpy(), X["t"].to_numpy()]
        X["origin"] = o
        frames.append(X)
    return pd.concat(frames, ignore_index=True)


def to_matrix(X, pred):
    """I put the predictions in a series x 7 days table and cut negatives to 0, because sales cannot be negative."""
    out = np.zeros((X["series"].max() + 1, HORIZON), dtype=np.float32)
    out[X["series"].to_numpy(), X["h"].to_numpy() - 1] = np.clip(pred, 0, None)
    return out


def fit_predict(name, tr, te, rng):
    """I trained one model and returned its forecast in real units."""
    # I divided the target by the series level in order to have all series on the same scale. I used
    # the level as weight because WAPE cares more about the big sellers.
    ytr = (tr["target"] / tr["scale"]).to_numpy()
    w = tr["scale"].to_numpy()
    t0 = time.time()
    if name == "linear_regression":
        m = LinearRegression().fit(lr_design(tr), ytr, sample_weight=w)
        p = m.predict(lr_design(te))
    elif name == "random_forest":
        # I used 600,000 random rows because Random Forest is slow on the full table.
        sub = rng.choice(len(tr), size=min(600_000, len(tr)), replace=False)
        m = RandomForestRegressor(n_estimators=120, max_depth=18, min_samples_leaf=40, max_features=0.5,
                                  n_jobs=-1, random_state=SEED)
        m.fit(tr[FEATURES].iloc[sub], ytr[sub], sample_weight=w[sub])
        p = m.predict(te[FEATURES])
    elif name == "xgboost":
        last = tr["origin"] == tr["origin"].max()           # I kept the most recent start day aside in order to know when to stop
        dtr = xgb.DMatrix(tr.loc[~last, FEATURES], ytr[~last], weight=w[~last])
        dva = xgb.DMatrix(tr.loc[last, FEATURES], ytr[last], weight=w[last])
        # I used absolute error because it is close to WAPE, which is my main metric.
        params = dict(objective="reg:absoluteerror", eta=0.08, max_depth=8, min_child_weight=50, subsample=0.8,
                      colsample_bytree=0.8, tree_method="hist", nthread=-1, seed=SEED)
        b = xgb.train(params, dtr, 1500, evals=[(dva, "val")], early_stopping_rounds=50, verbose_eval=False)
        # I trained again on all the rows with the best number of rounds, because I did not want to lose
        # the most recent days.
        dall = xgb.DMatrix(tr[FEATURES], ytr, weight=w)
        b = xgb.train(params, dall, b.best_iteration + 1)
        p = b.predict(xgb.DMatrix(te[FEATURES]))
        # I saved the feature importance in order to explain what drives the forecast.
        imp = pd.Series(b.get_score(importance_type="gain")).sort_values(ascending=False)
        imp.to_csv(PROCESSED / "xgb_importance.csv", header=["gain"])
    print(f"    {name}: {time.time() - t0:.0f}s", flush=True)
    # I multiplied by the scale in order to go back to real units.
    return p * te["scale"].to_numpy()


def main():
    P = load_panel()
    rng = np.random.default_rng(SEED)
    # I ran the raw-sales version only for two models, because it is just for the before/after comparison.
    runs = [("corr", "linear_regression"), ("corr", "random_forest"), ("corr", "xgboost"),
            ("raw", "linear_regression"), ("raw", "xgboost")]
    for fold, o_str in FOLDS.items():
        O = origin_index(P, o_str)
        for target in ("corr", "raw"):
            y = P[f"y_corr_{fold}"] if target == "corr" else P["y_raw"]
            tr = training_set(P, y, O)
            # These are the rows I really want to forecast (the 7 days after the start day).
            te = make_features(P, y, O)
            print(f"[{fold}] target={target}: {len(tr):,} training rows", flush=True)
            for tgt, name in runs:
                if tgt != target:
                    continue
                pred = fit_predict(name, tr, te, rng)
                suffix = "" if target == "corr" else "__rawtarget"
                np.save(PRED / f"{fold}__{name}{suffix}.npy", to_matrix(te, pred))
            # I repeated last week as the forecast in order to have a simple baseline. A good model must beat it.
            sn = y[:, O - 6: O + 1]  # last 7 days, so each day gets the same weekday
            suffix = "" if target == "corr" else "__rawtarget"
            np.save(PRED / f"{fold}__seasonal_naive{suffix}.npy", sn.astype(np.float32))


if __name__ == "__main__":
    main()

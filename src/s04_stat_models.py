"""Step 4 - I fitted the statistical models, one series at a time.

  SARIMAX   (1,0,1)(0,1,1)7, I added promotion, discount and holiday as extra inputs
  ETS       Holt-Winters with a damped trend and a weekly pattern
  Theta     Theta method, I removed the weekly pattern first and added it back
  Seasonal naive is my baseline and I calculated it in step 3.

I used a random sample of series because fitting 50,000 series one by one is very slow. I kept
the same category mix in the sample in order to represent all the products. In step 6 I compared
all the models on this same sample, because otherwise the comparison would not be fair.

Output: data/processed/preds/{fold}__{model}__sample.npy and sample_series.npy
"""
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.forecasting.theta import ThetaModel
from statsmodels.tsa.statespace.sarimax import SARIMAX

from config import FOLDS, HORIZON, PROCESSED, SEED
from panel import load_panel, origin_index

PRED = PROCESSED / "preds"
# I made the sample size an option. The default is 1000, but run_all.sh uses 2000 and my results are from 2000.
N_SAMPLE = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
# I kept the data in a global variable in order to load it once per process and not once per series.
_P = None


def sample_series(P, n):
    """I picked the sample once and saved it, because every model must use the same series."""
    f = PROCESSED / "sample_series.npy"
    if f.exists() and len(np.load(f)) == n:
        return np.load(f)
    rng = np.random.default_rng(SEED)
    cat = pd.Series(P["first_category_id"])
    frac = n / len(cat)
    # I took the same percentage from each category, and at least one series from each.
    idx = cat.groupby(cat).apply(lambda g: g.sample(max(1, round(len(g) * frac)), random_state=SEED)).index.get_level_values(1)
    idx = np.sort(rng.choice(np.asarray(idx), size=min(n, len(idx)), replace=False))
    np.save(f, idx)
    return idx


def _init():
    """I loaded the data at the start of each process because they do not share memory."""
    global _P
    _P = load_panel()


def fit_one(args):
    """I fitted the three models on one series and forecasted 7 days."""
    s, O, fold = args
    y = _P[f"y_corr_{fold}"][s, : O + 1].astype(float)
    # I used promotion, discount and holiday because I know them before the week starts.
    ex = np.column_stack([_P["promo"][s], _P["discount"][s], _P["holiday"]]).astype(float)
    ex_tr, ex_fc = ex[: O + 1], ex[O + 1: O + 1 + HORIZON]
    # I dropped the inputs that never change in this series, because SARIMAX cannot learn from them.
    keep = ex_tr.std(0) > 0
    out = {}
    with warnings.catch_warnings():
        # I hid the warnings because thousands of fits would fill the screen.
        warnings.simplefilter("ignore")
        # If a model fails, I used last week as the forecast in order to keep every series in the comparison.
        try:
            m = SARIMAX(y, exog=ex_tr[:, keep] if keep.any() else None, order=(1, 0, 1), seasonal_order=(0, 1, 1, 7))
            r = m.fit(disp=False, maxiter=200)
            out["sarima"] = r.forecast(HORIZON, exog=ex_fc[:, keep] if keep.any() else None)
        except Exception:
            out["sarima"] = y[-7:]
        try:
            r = ExponentialSmoothing(y, trend="add", damped_trend=True, seasonal="add", seasonal_periods=7,
                                     initialization_method="estimated").fit()
            out["ets"] = r.forecast(HORIZON)
        except Exception:
            out["ets"] = y[-7:]
        try:
            r = ThetaModel(y, period=7, deseasonalize=True, method="additive").fit()
            out["theta"] = np.asarray(r.forecast(HORIZON))
        except Exception:
            out["theta"] = y[-7:]
    # I replaced empty values with 0 and cut negatives to 0, because sales cannot be negative.
    return {k: np.clip(np.nan_to_num(np.asarray(v, float), nan=0.0), 0, None) for k, v in out.items()}


def main():
    P = load_panel()
    idx = sample_series(P, N_SAMPLE)
    print(f"sample: {len(idx)} series", flush=True)
    # I ran 4 processes in parallel in order to finish faster.
    with Pool(4, initializer=_init) as pool:
        for fold, o_str in FOLDS.items():
            O = origin_index(P, o_str)
            t0 = time.time()
            res = pool.map(fit_one, [(s, O, fold) for s in idx], chunksize=8)
            for k in ("sarima", "ets", "theta"):
                np.save(PRED / f"{fold}__{k}__sample.npy", np.stack([r[k] for r in res]).astype(np.float32))
            print(f"[{fold}] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

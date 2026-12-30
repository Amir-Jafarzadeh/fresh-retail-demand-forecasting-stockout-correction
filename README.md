# Fresh-retail demand forecasting with stockout correction

I built this project on **FreshRetailNet-50K** in order to forecast daily demand for fresh products. The data has 50,000 store × product series (898 stores, 865 products, 18 cities). It covers 90 days of history (2024-03-28 to 06-25) and one test week (06-26 to 07-02). It includes hourly sales, hourly stock status, discounts, promotions, holidays and weather.

**Data source:** [FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) by Dingdong-Inc, on Hugging Face.

I did two things:

1. **Stockout correction.** I found the out-of-stock hours and estimated the demand they hid, because lost sales look like low demand in the raw data.
2. **Forecasting.** I made 7-day forecasts per item and compared 4 machine learning and 4 statistical methods on WAPE, MAPE, R², MAE and RMSE, in order to choose the best one.

The dataset comes as one table that is already joined and complete, so I did not need to combine or repair any data. I only checked and prepared it.

All the numbers below come from `run_all.sh` (about 30 minutes on a 4-core CPU).

**Start here:** I made one notebook, [`demand_forecasting_walkthrough.ipynb`](demand_forecasting_walkthrough.ipynb), in order to show the whole project with charts on one page. It loads the saved results, so you do not need to run anything.

---

## Results at a glance

| | |
|---|---|
| Data | 4.85M store-product-days (50,000 series × 97 days), with no missing or repeated days |
| Stockouts | 44% of item-days had at least one stockout hour, covering 20% of all trading hours |
| Demand hidden by stockouts | +25% demand overall, +54% on stockout days |
| Reconstruction check | I got back 99.6% of the demand I hid on purpose (bias −0.2%). This is a total, the error on single days was 22% WAPE |
| Best model | **XGBoost**, lowest WAPE on both the validation and the test week |
| XGBoost vs the rest (test week) | WAPE 0.291, R² 0.93, MAE 0.37, RMSE 0.58. The WAPE is 31% lower than seasonal naive, 11% lower than the best statistical model (SARIMAX), 5% lower than the runner-up (Random Forest) and 14% lower than the average of the other 7 models. |
| Waste and service level (simulation) | If the store stocked the XGBoost forecast, it would meet 89.6% of the demand with 18.6% overstock. Repeating last week's recorded sales would meet 80.2% with 19.1% overstock. |

### Model comparison (2,000-series sample, in-stock days, lower is better)

I scored all eight methods on the same 2,000 random series and the same days, because otherwise the comparison would not be fair. I kept the same category mix in the sample.

| Model | Type | Val WAPE | Test WAPE | Val MAPE | Test MAPE | Test bias |
|---|---|---|---|---|---|---|
| **XGBoost** | ML | **0.291** | **0.291** | **0.476** | **0.557** | +8.3% |
| Random Forest | ML | 0.299 | 0.306 | 0.537 | 0.629 | +12.1% |
| LSTM | ML | 0.312 | 0.307 | 0.491 | 0.561 | +1.0% |
| Linear Regression | ML | 0.324 | 0.326 | 0.558 | 0.642 | +7.4% |
| Theta | Statistical | 0.328 | 0.344 | 0.609 | 0.697 | +14.9% |
| ETS (Holt-Winters, damped) | Statistical | 0.332 | 0.352 | 0.606 | 0.689 | +15.4% |
| SARIMAX (1,0,1)(0,1,1)₇ + promo, discount, holiday | Statistical | 0.342 | 0.327 | 0.570 | 0.611 | +7.8% |
| Seasonal naive (same day last week) | Baseline | 0.406 | 0.421 | 0.695 | 0.802 | +17.3% |

**R², MAE and RMSE** on the same series and days. For R² higher is better, for MAE and RMSE lower is better:

| Model | Val R² | Test R² | Val MAE | Test MAE | Val RMSE | Test RMSE |
|---|---|---|---|---|---|---|
| **XGBoost** | 0.916 | **0.933** | **0.350** | **0.365** | 0.554 | **0.578** |
| Random Forest | **0.917** | 0.928 | 0.359 | 0.384 | **0.549** | 0.599 |
| LSTM | 0.897 | 0.915 | 0.375 | 0.386 | 0.613 | 0.650 |
| Linear Regression | 0.896 | 0.913 | 0.389 | 0.408 | 0.615 | 0.658 |
| Theta | 0.897 | 0.910 | 0.393 | 0.431 | 0.613 | 0.668 |
| ETS (Holt-Winters) | 0.893 | 0.903 | 0.399 | 0.441 | 0.625 | 0.695 |
| SARIMAX | 0.878 | 0.915 | 0.411 | 0.410 | 0.667 | 0.652 |
| Seasonal naive | 0.846 | 0.863 | 0.487 | 0.528 | 0.749 | 0.826 |

- **R²** shows how much of the ups and downs in sales the model explains. 1 is perfect and 0 is the same as always predicting the average.
- **MAE** is the average error per day and **RMSE** punishes big mistakes more. Both are in the normalised sales units of the dataset. The average item sold 1.26 units per day in these test rows.
- **I do not use R² alone, because it looks high very easily here.** Some items always sell much more than others, so a model gets credit just for knowing that. I tested this with a very simple forecast, the average sales of each item in the last 28 days. It already had an R² of 0.85 on the test week (`reports/tables/r2_reference.csv`).
- **The same simple forecast is a strong baseline.** Its test WAPE was 0.357, which is better than seasonal naive. XGBoost was 18% lower than that.

I also scored the models that ran on all 50,000 series:

| Model | Val WAPE | Test WAPE | Val MAPE | Test MAPE |
|---|---|---|---|---|
| **XGBoost** | **0.297** | **0.289** | **0.493** | **0.552** |
| Random Forest | 0.307 | 0.304 | 0.556 | 0.622 |
| LSTM | 0.319 | 0.309 | 0.506 | 0.556 |
| Linear Regression | 0.328 | 0.327 | 0.577 | 0.636 |
| Seasonal naive | 0.417 | 0.429 | 0.720 | 0.807 |

| Model | Val R² | Test R² | Val MAE | Test MAE | Val RMSE | Test RMSE |
|---|---|---|---|---|---|---|
| **XGBoost** | **0.907** | **0.932** | **0.351** | **0.358** | **0.559** | **0.554** |
| Random Forest | 0.906 | 0.929 | 0.362 | 0.376 | 0.563 | 0.567 |
| LSTM | 0.885 | 0.916 | 0.376 | 0.382 | 0.623 | 0.615 |
| Linear Regression | 0.885 | 0.911 | 0.387 | 0.405 | 0.622 | 0.636 |
| Seasonal naive | 0.827 | 0.853 | 0.492 | 0.531 | 0.762 | 0.814 |

**How I chose the model.** I picked the model with the lowest WAPE on the validation week (06-19 to 06-25). I used the test week (the dataset's own eval file) only to confirm it, because choosing on the test week would not be fair. XGBoost had the lowest WAPE on both weeks, on the sample and on all series.

**Where XGBoost is not the best.** The top models are close, so I checked this too:
- On the validation week of the sample, Random Forest had a slightly better R² and RMSE. So it made fewer very big mistakes there.
- On all days, not only in-stock days (`reports/tables/results_*_alldays.csv`), XGBoost and the LSTM were almost equal on the test week, on the sample (0.334 and 0.335) and on all 50,000 series (0.342 and 0.347).

![model comparison](reports/figures/model_comparison_wape.png)

### Waste and service level (`s07`)

WAPE treats a forecast that is too high and one that is too low in the same way. For a store, too high means waste and too low means customers who find an empty shelf. So I imagined a store that stocks exactly what the model predicts, in order to see both sides. I used the same 2,000 series and in-stock days:

| Model | Overstock, val | Overstock, test | Demand met, val | Demand met, test |
|---|---|---|---|---|
| **XGBoost** | 14.0% | 18.7% | 84.9% | 89.6% |
| Random Forest | 16.3% | 21.3% | 86.4% | **90.7%** |
| LSTM | **11.9%** | **15.9%** | 80.7% | 85.1% |
| Linear Regression | 16.2% | 20.0% | 83.8% | 87.4% |
| Theta | 19.6% | 24.6% | **86.8%** | 90.3% |
| ETS (Holt-Winters) | 19.8% | 25.3% | 86.5% | 90.1% |
| SARIMAX | 17.6% | 20.2% | 83.3% | 87.5% |
| Seasonal naive | 23.0% | 29.7% | 82.4% | 87.6% |

Both numbers are a share of total sales. Overstock should be low and demand met should be high.

![waste vs demand met](reports/figures/waste_vs_service.png)

- **XGBoost is not the best on each measure alone.** On the test week the LSTM wasted less and Random Forest met more demand. A higher forecast meets more demand but also wastes more.
- **XGBoost is the best balance when waste and missed sales cost about the same.** It has the smallest total of the two, because that total is the WAPE.
- **The choice depends on the costs.** On the test week XGBoost was the cheapest choice when one missed unit costs between 0.6 and 2.3 times one wasted unit (0.5 to 1.5 on the validation week). Above that Random Forest was cheaper, and below that the LSTM was cheaper.
- **Against a store without a model**, on all 50,000 series, XGBoost met 89.6% of the demand and repeating last week's recorded sales met 80.2%, with slightly less overstock (18.6% and 19.1%).

This is a simulation and not real waste: no stock is left for the next day and there is no safety stock. It uses only in-stock days, which are the easier days. Compared with my estimated demand on all days, XGBoost met about 82% and repeating the recorded sales met about 71% (`reports/tables/waste_service_raw_vs_corrected.csv`).

---

## 1. Preparing the data (`s01`)

FreshRetailNet-50K comes as one table that is already joined. It has two files with the same columns: 90 days of history and the next 7 days. I put them in one table with one row per store, product and day, because the models need the full timeline.

I checked the data before I used it, because the next steps only work if no day is missing or repeated. The script stops if one of these checks fails (`reports/tables/data_quality.csv`):

| Check | Result |
|---|---|
| Rows | 4,850,000 = 50,000 series × 97 days |
| Missing or repeated days | 0 |
| Empty values | 0 |
| Negative sales | 0 |
| Rows where the 24 hourly sales do not add up to the daily sales | 0 |
| Rows where my count of stockout hours is different from the count in the dataset | 0 |

The data was already clean, so I did not change any value. I only converted the dates, sorted the rows and counted the stockout hours per day.

## 2. Out-of-stock detection and demand reconstruction (`s02`)

Each day has 24 hourly stock flags, so **I found the stockouts per hour**. I called a day a *stockout day* if at least one hour between 06:00 and 22:00 was out of stock.

- 44.3% of item-days had a stockout, and 19.9% of all trading hours were out of stock. 4.0% of days were out of stock for the entire trading day.
- Stockouts build up through the afternoon and evening, after the morning demand peak:

![stockouts by hour](reports/figures/stockout_by_hour.png)

**Why I did this.** In the raw sales, stockout days look like normal days: their average sales are 1.06× those of in-stock days. If I train on raw sales, the model learns that these days had normal or low demand, but customers wanted more than what was on the shelf.

**How I did it:**
1. **Hourly pattern.** I calculated the share of daily demand in each hour for every series. I used only in-stock hours, because stockouts would make the pattern wrong. When a series had few in-stock hours, I moved its pattern closer to its category.
2. **Scale up.** For a day with stockouts, `p` is the share of a normal day that the in-stock hours cover. I calculated `sales_in_stock_hours / p` in order to get the full-day demand. Each out-of-stock hour gets `max(observed, rate × profile[h])`, because demand cannot be lower than what was sold.
3. **When there is too little data.** If `p < 0.3`, I did not trust the day. I used the average of the well-stocked days in the 14 days before it. This was 7.6% of the days.

**I used only past data here.** I made the correction two times, once for the validation week and once for the test week. Each one uses only data up to its own forecast start, because in real life I would not have the later sales. I also changed all the sales after the forecast start on purpose and checked that the corrected history stayed exactly the same.

**Result:** my estimated demand is 25% higher than the observed sales overall and 54% higher on stockout days. Stockout days now show 1.61× the demand of in-stock days. This makes sense because items sell out on high-demand days, and the raw data hid that.

![example series](reports/figures/stockout_example_series.png)

**How I checked it (masking test).** I took 300,000 item-days with no stockout in trading hours, because I know their real demand. I copied stockout patterns from other days, deleted the sales in those hours and tried to get them back:

| Hours hidden | Raw (censored) WAPE | Reconstructed WAPE | Reconstructed bias | Hidden demand recovered |
|---|---|---|---|---|
| All | 0.419 | **0.223** | −0.2% | 99.6% |
| 1–4 h | 0.127 | 0.099 | −0.6% | 95% |
| 5–10 h | 0.400 | 0.239 | −2.0% | 95% |
| 11–16 h | 0.843 | 0.357 | +4.0% | 105% |

![validation](reports/figures/stockout_recovery_validation.png)

**What it changed in the forecasts.** I trained the same model on raw sales and on my estimated demand in order to compare them. On in-stock days the forecast went from too low to a bit too high. Test week, XGBoost:

| Trained on | WAPE, in-stock days | Bias, in-stock days | WAPE vs reconstructed demand, all days | Bias vs reconstructed demand |
|---|---|---|---|---|
| Raw sales | 0.291 | −5.8% | 0.334 | −19.8% |
| Reconstructed demand | **0.289** | +8.2% | **0.294** | −5.7% |

I can only see the true demand on in-stock days. These days usually have lower demand, because an item stays in stock when customers did not buy everything. So any demand forecast looks a bit too high there. The models trained on raw sales are about 20% lower than my estimated demand. That gap is the lost sales that would be read as low demand when ordering new stock. The full table for three models is in `reports/tables/raw_vs_corrected_target.csv`.

### I found a leak in my first version and fixed it

In my first version, the average for low-stock days used 7 days before **and 7 days after** each day. So days just before a forecast start were partly filled with sales from the week I was forecasting. The hourly patterns for the validation week also used later data. In real life I would not have this data, so I changed all of it to use only the past and ran every model again:

| | First version | Fixed version |
|---|---|---|
| XGBoost WAPE, validation / test | 0.287 / 0.290 | 0.291 / 0.291 |
| Seasonal naive WAPE, validation / test | 0.401 / 0.418 | 0.406 / 0.421 |
| Best statistical model on test (SARIMAX) | 0.328 | 0.327 |
| Hidden demand (estimate) | +27% | +25% |
| Masking test, error after my correction | 0.214 | 0.223 |

The leak was small and XGBoost is still my choice. The demand estimate went down mostly because sales were growing in the first weeks, and an average of earlier days is lower when sales are growing.

## 3. Forecasting (`s03`–`s06`)

**Setup.** I forecasted the next 7 days for each store-product and trained on the estimated demand. I used two weeks:
- **Validation:** I forecasted 06-19 to 06-25 from 06-18, in order to choose the model.
- **Test:** I forecasted 06-26 to 07-02 from 06-25, in order to confirm it.

**Features.** I built the sales features only from days up to the forecast start. I divided them by the 28-day average of the series, because I wanted one model to work for small and big sellers. The stockout correction also uses only past data. The only future data that is not a plan is the weather, and I explained it in [Limitations](#limitations). The features are:
- **Trend and level:** 7/14/28-day levels, 14- and 28-day slope, volatility, last value
- **Seasonality:** day of week, same weekday last week and two weeks ago, 28-day weekday mean
- **Holiday:** holiday flag for the target day, plus the series' historical holiday lift
- **Promotion:** promo flag and discount for the target day, discount vs the series' average, historical promo lift, promo frequency
- **Other:** recent stockout hours, weather, and the category and city hierarchy

**Models:**
- **Linear Regression, Random Forest, XGBoost.** I trained one model on all 50K series, because each series alone has only 90 days. I used about 11 past start days × 7 days ahead (3.9M rows).
  - For XGBoost I used absolute error weighted by the series level, because it is close to WAPE. I used the most recent start day in order to know when to stop training.
  - For Random Forest I used 600K random rows because it is slow on the full table.
- **LSTM** (PyTorch). I also trained it on all 50K series, in order to compare with a deep learning model.
  - It reads 28 days of history (demand, promo, discount, holiday, day of week, stockout hours).
  - I added what is known about the next 7 days, the category and the size of the series. It forecasts all 7 days at once.
  - I used absolute error in real units as the loss, and I stopped training based on the last known week.
- **SARIMAX, ETS (Holt-Winters with damped trend and weekly pattern), Theta.** I fitted these one series at a time (statsmodels) on the 2,000-series sample, because all 50K would take too long. I gave SARIMAX promotion, discount and holiday as inputs.
- **Seasonal naive.** I repeated the same weekday of last week for all series, in order to have a simple baseline.

**Metrics:**
- WAPE = Σ|y − ŷ| / Σy
- MAPE = mean(|y − ŷ| / y) over days with y > 0
- R² = 1 − Σ(y − ŷ)² / Σ(y − mean(y))², over all items and days together
- MAE = mean(|y − ŷ|)
- RMSE = √mean((y − ŷ)²)

My main scores use only in-stock days, because on those days nothing stopped the customers from buying.

**What drives XGBoost** (gain): holiday flag, 7-day level, day of week, discount vs its usual level, the series' holiday lift, same weekday last week, discount.

![error by horizon](reports/figures/wape_by_horizon.png)
![example forecasts](reports/figures/example_forecasts.png)

---

## Running it

```bash
pip install -r requirements.txt
# I read train.parquet and eval.parquet from the paths in src/config.py, change them if needed
./run_all.sh
```

| Script | What it does |
|---|---|
| `src/s01_prepare_data.py` | I loaded, checked and sorted the data → `data/processed/daily.parquet` |
| `src/s02_stockout_correction.py` | I found the stockouts, estimated the hidden demand and tested it |
| `src/s03_ml_models.py` | I trained Linear Regression, Random Forest and XGBoost (plus the raw-sales versions and seasonal naive) |
| `src/s04_stat_models.py` | I fitted SARIMAX, ETS and Theta on the sample |
| `src/s05_lstm.py` | I trained the LSTM |
| `src/s06_evaluate.py` | I scored the models, picked the best one, saved every forecast and made the charts |
| `src/s07_waste_service.py` | I compared the models on waste (overstock) and service level (demand met) |

To run only the notebook, `pip install notebook pandas matplotlib` is enough, because it reads the saved files in `reports/` and does not need the dataset.

Outputs: `reports/tables/*.csv` and `reports/figures/*.png`. I did not add `data/` to git because `run_all.sh` creates it again.

## Limitations

- I used the actual weather of the forecast days in Linear Regression, Random Forest and XGBoost. In real life it would be a weather forecast.
- In the masking test, the hourly pattern of a series includes the tested day. It is one day out of 90, so I expect only a small effect.
- R², MAE and RMSE are calculated on all items together. R² looks better because some items always sell more than others, so it is not the same as following the ups and downs of one item.
- Sales are in normalised units, so MAPE is high on small daily values. This is why I used WAPE as my main metric.
- The waste and service level numbers are a simulation on one week. The dataset has no real waste, orders or costs, so I could not check them.
- I ran the statistical models on 2,000 series only, because fitting them one by one is slow. I compared all eight methods on that same sample.

# Hourly Day-Ahead Market price forecast (Ukraine) — 1 day ahead

> **Real market data.** All prices are real hourly prices of the Ukrainian electricity market from [Ukrenergo, balancing market results](https://ua.energy/uchasnikam_rinku/rezultaty-balansuyuchogo-rynku-2/#1664533607454-cd3a1ced-5300).

Every day at 00:00 the model forecasts the 24 hourly prices of the **Ukrainian Day-Ahead Market (DAM)** for that day, using **only the price history**.

The project is a time-series study:
- a wide range of models, from baselines to an LSTM;
- an honest walk-forward evaluation;
- a test of the frozen model on 2026, a year in which the market changed under wartime conditions.

## Market context

Russian attacks on Ukraine's energy system shape the prices:
- **Winter 2025 – 2026:** massive strikes, a state of emergency in the power system, outages and record imports. The DAM price rose above 10 000 UAH/MWh in several weeks of January and February.
- **Spring and summer 2026:** fewer attacks and a lot of solar generation, so lower prices and many near-zero midday hours.
- **Autumn 2026:** a new wave of attacks, and electricity exports stopped in November.

These shocks move the price level in ways the price history cannot anticipate, so the model loses most in the attack months.

## Results (1 day ahead)

**Final model:** the median of naive 24 ("same hour yesterday"), XGBoost on lag features and a direct LSTM, plus three forecast rules (below).

**Main measure:** the gain over naive 24, `1 − MAE(model) / MAE(naive 24)`. Both forecasts face the same market, so the gain can be compared across years.

1-day MAE in UAH/MWh, January – November, gain over naive 24 in brackets:

| Model | 2024 (validation) | 2025 (test) | 2026 (new year) |
|---|---|---|---|
| Naive 24 | 759 | 946 | 1 652 |
| XGBoost | 815 (−7.4 %) | 940 (+0.6 %) | 1 696 (−2.7 %) |
| LSTM | 812 (−7.0 %) | 956 (−1.1 %) | 1 790 (−8.4 %) |
| Ensemble (median) | 720 (+5.2 %) | 880 (+6.9 %) | 1 635 (+1.0 %) |
| **Ensemble + rule 1 (final)** | **718 (+5.4 %)** | **873 (+7.7 %)** | **1 627 (+1.5 %)** |

- **Single models rarely beat "yesterday" at 1 day,** but their median does in every year.
- **The gain held from validation to test,** so it is not an artefact of tuning.
- **2026 is much harder:** naive 24's error rose by 75 %. The model loses in the attack months: January −11 %, February −13 % and November −2 %.

## Forecast rules

Three simple rules fix the model's weak spots. Each uses only data known at 00:00 and changes only the next 24 hours.

1. **Near-zero hours (/3):** if an hour's price yesterday was below 100 UAH/MWh, today's forecast for that hour is divided by 3. The ensemble over-forecasts after sunny days with near-zero midday prices. The divisor was chosen on 2024 and tested on 2025, and the rule lowers the error on these hours by about 14 %.
2. **Evening on naive 24 (19 – 23 h):** at these hours the model loses to "yesterday" in every year, so the forecast is yesterday's price.
3. **Switch after a bad month:** if over the last 28 days the forecast was worse than naive 24, the whole next day is forecast with naive 24. It turns on only in extreme periods (almost never in 2024 – 2025).

Effect, 1-day MAE in UAH/MWh, whole years (2026: January – November), gain over naive 24 in brackets:

| Forecast | 2024 | 2025 | 2026 |
|---|---|---|---|
| Final model (with rule 1) | 711 (+5.4 %) | 892 (+6.2 %) | 1 610 (+2.5 %) |
| + rule 2 | 702 (+6.6 %) | 885 (+7.0 %) | 1 596 (+3.4 %) |
| **+ rule 3** | **705 (+6.3 %)** | **886 (+6.8 %)** | **1 561 (+5.5 %)** |

- **Rule 2** adds about 1 point in every year.
- **Rule 3** repairs February 2026 (from −14 % to 0 %) but reacts only after four bad weeks.
- **Caveat:** rules 2 and 3 were chosen with 2026 data, so 2027 is their honest test.

## Approach

- **Analysis:** seasonality, the solar midday dip, near-zero hours and price caps; stationarity tests and ACF / PACF.
- **Evaluation:** walk-forward backtest with a forecast every day at 00:00. Models are refitted monthly on earlier data only.
- **Models:**
  - naive and window baselines;
  - exponential smoothing, Theta, Prophet, SARIMA;
  - Ridge, gradient boosting, XGBoost and MLP on 14 daily + 3 weekly lags;
  - a direct LSTM;
  - ensembles of the best 3 – 5 models.
- **Model choice and tuning:**
  - the model is chosen by code on the 1-day MAE of 2024;
  - XGBoost is tuned with random search and Hyperopt (time-ordered splits);
  - a change is kept only if it improves the model by more than 1 %. None passed.
- **Test on 2025:** the frozen model. **2026** is tested in a separate notebook, which first reproduces the 2024 – 2025 backtests exactly.

## Repository

```
├── DAM_price_forecast.ipynb   # analysis, models, tuning, test 2025, saving the final model
├── 2026_testing.ipynb         # the frozen model on 2026, forecast rules, next-day forecast
├── func.py                    # functions used by both notebooks
├── final_config.json          # the frozen final model
└── prices.csv                 # hourly DAM prices
```

**Run:** Python 3.11, CPU only.

```bash
pip install darts torch pytorch-lightning xgboost scikit-learn statsmodels prophet hyperopt tqdm matplotlib jupyter
```

Run `DAM_price_forecast.ipynb`, then `2026_testing.ipynb`. To update, add new rows to `prices.csv` and rerun the second notebook. It extends the backtest and forecasts the day after the last date.

## Limitations and next steps

- **Price history only:** weather, solar output and outages are not used.
- **Faster reaction to shocks:** a faster trigger based on the price level was tested and did not help, because a one-day jump is often a spike, not a new level. Outage schedules (information about tomorrow) could help as a model feature (not tested yet).
- **Midday hours:** a two-stage model (probability of a near-zero price + regression) could replace the simple /3 rule.

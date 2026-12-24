# Hourly Day-Ahead Market price forecast (Ukraine) — 1 day ahead

> **Real market data.** All prices are real hourly prices of the Ukrainian electricity market from [Ukrenergo, balancing market results](https://ua.energy/uchasnikam_rinku/rezultaty-balansuyuchogo-rynku-2/#1664533607454-cd3a1ced-5300).

Every day at 00:00 the model forecasts the 24 hourly prices of the **Ukrainian Day-Ahead Market (DAM)** for that day, using **only the price history**.

The project is a time-series study:
- a wide range of models, from baselines to an LSTM;
- an honest walk-forward evaluation;
- a test of the frozen model on 2026, a year in which the market changed under wartime conditions.

## Repository

```
├── 1_data_and_eda.ipynb        # part 1, Steps 1 – 3: data, exploratory analysis, stationarity
├── 2_models_validation.ipynb   # part 2, Steps 4 – 7: all models on 2024, ensembles, choice of the best model
├── 3_tuning_and_test.ipynb     # part 3, Steps 8 – 11: tuning, test on 2025, rule 1, saving the final model
├── 4_2026_testing.ipynb        # part 4, Steps 12 – 21: the frozen model on 2026, rules 2 – 3, next-day forecast
├── func.py                     # functions used by all notebooks
├── final_config.json           # the frozen final model (written in Step 11)
├── prices.csv                  # hourly DAM prices
└── predictions/
    ├── final_model_2024.csv.gz # backtest of the final model, 2024 (Step 10)
    ├── final_model_2025.csv.gz # backtest of the final model, 2025 (Step 10)
    ├── metrics_all_models.csv  # metrics of all models, 2024 and 2025
    ├── weekly_plots_2024.pdf   # weekly views, 2024
    └── weekly_plots_2025.pdf   # weekly views, 2025
```

Each part ends with a short conclusion. Run the notebooks in order: each one uses what the previous one saved.

**Run only part 4:** the files in `predictions/` and `final_config.json` are enough. Part 4 first reproduces the two saved backtests (2024, 2025), then tests the frozen model on 2026.

**Files created when you run the notebooks** (not in the repository):

| Written by | Files | Used for |
|---|---|---|
| part 2 | `predictions/state_models.pkl.gz` | handing the models and results over to part 3 |
| part 4 | `predictions/yearly/` | yearly backtests of the frozen model and the weekly view of 2026 |
| part 4 | `forecasts/forecast_YYYYMMDD.csv` | forecast for the day after the last date in the data |

## Market context

Russian attacks on Ukraine's energy system shape the prices. 2026 (January – November) compared with 2025:
- **Prices rose by 22 %:** the mean was 6 441 against 5 292 UAH/MWh.
- **Much more volatile:** the coefficient of variation was 67 % against 59 %.
- **Near-zero hours more than doubled:** 6.6 % of all hours, against 2.6 %.

The heavy attack waves of winter 2025 – 2026 and autumn 2026 pushed the monthly mean price to **8 253 (January), 9 786 (February) and 9 050 UAH/MWh (November)**, the highest of the whole series.

"Yesterday" became a much worse guess: the error of naive 24 rose from 951 to 1 652 UAH/MWh (+74 %). These shocks move the price level in ways the price history cannot anticipate.

## Results (1 day ahead)

**Final model:** the median of naive 24 ("same hour yesterday"), XGBoost on lag features and a direct LSTM, plus forecast rules (below).

**Main measure:** the gain over naive 24, `1 − MAE(model) / MAE(naive 24)`. Both forecasts face the same market, so the gain can be compared across years.

1-day MAE in UAH/MWh, January – November, gain over naive 24 in brackets:

| Model | 2024 (validation) | 2025 (test) | 2026 (new year) |
|---|---|---|---|
| Naive 24 | 759 | 946 | 1 652 |
| XGBoost | 815 (−7.4 %) | 940 (+0.6 %) | 1 696 (−2.7 %) |
| LSTM | 812 (−7.0 %) | 956 (−1.1 %) | 1 790 (−8.4 %) |
| Ensemble (median) | 720 (+5.2 %) | 880 (+6.9 %) | 1 635 (+1.0 %) |
| **Ensemble + rule 1 (final model)** | **718 (+5.4 %)** | **873 (+7.7 %)** | **1 627 (+1.5 %)** |

- **Single models rarely beat "yesterday" at 1 day,** but their median does in every year.
- **The gain held from validation to test,** so it is not an artefact of tuning.
- **In 2026 the gain shrank to 1.5 %.** The model loses in the months of extreme prices: January −11.1 %, February −12.6 %, October −4.6 % and November −2.3 %.

## Forecast rules

Three simple rules fix the model's weak spots. Each uses only data known at 00:00 and changes only the next 24 hours.

**Rule 1 — near-zero hours (/3), part 3.** If an hour's price yesterday was below 100 UAH/MWh, today's forecast for that hour is divided by 3. After sunny days with near-zero midday prices, the ensemble still forecasts thousands. The divisor was chosen on 2024 and tested on 2025.

| | 2024 | 2025 | 2026 |
|---|---|---|---|
| Flagged hours (1 day ahead) | 92 (1.1 %) | 229 (2.9 %) | 532 (6.6 %) |
| MAE on flagged hours, without → with the rule | 872 → 734 | 885 → 618 | 795 → 683 |
| Overall 1-day MAE lower by | 0.2 % | 0.9 % | 0.5 % |

**Rule 2 — evening on naive 24 (19 – 23 h), part 4.** At these hours the model loses to "yesterday" in every year: −1 to −29 % per hour in 2024, −2 to −6 % at 19 – 22 h in 2025, and −1 to −9 % in 2026. So the forecast for these hours is yesterday's price.

**Rule 3 — switch after a bad month, part 4.** If over the last 28 days the forecast (after rules 1 – 2) was worse than naive 24 by more than 5 %, the whole next day is forecast with naive 24. The window and margin were chosen as the best mean 1-day gain over 2025 and 2026. The switch was on for 0.3 % of the days in 2024, never in 2025, and for 18.3 % of the days in 2026.

**Effect of the rules**, 1-day MAE in UAH/MWh, whole years (2026: January – November), gain over naive 24 in brackets:

| Forecast | 2024 | 2025 | 2026 |
|---|---|---|---|
| Final model (with rule 1) | 714 (+5.1 %) | 890 (+6.4 %) | 1 627 (+1.5 %) |
| + rule 2 | 705 (+6.2 %) | 882 (+7.2 %) | 1 610 (+2.5 %) |
| **+ rule 3** | **707 (+6.0 %)** | **882 (+7.2 %)** | **1 580 (+4.3 %)** |

In 2026, gain over naive 24 by month: final model → + rule 2 → + rule 3 (days on naive 24):

| 2026 | Final model | + rule 2 | + rule 3 |
|---|---|---|---|
| January | −11.1 % | −6.6 % | −4.3 % (8 days) |
| February | −12.6 % | −11.7 % | 0.0 % (28 days) |
| March | +6.1 % | +5.1 % | +9.3 % (14 days) |
| November | −2.3 % | +3.0 % | +0.1 % (11 days) |

- **Rule 2** adds about 1 point in every year.
- **Rule 3:**
  - It almost triples the 2026 gain, from 1.5 % to 4.3 % with both rules, and repairs February.
  - It costs 0.2 points in 2024 and nothing in 2025.
  - It reacts only after four bad weeks, so January is repaired only partly.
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
- **Test on 2025:** the frozen model (part 3).
- **Test on 2026:** part 4 first reproduces the saved 2024 – 2025 backtests of part 3 exactly, then tests the frozen model on 2026.

## Limitations and next steps

- **Price history only:** weather, solar output and outages are not used.
- **Midday hours:** a two-stage model (probability of a near-zero price + regression) could replace the simple /3 rule.

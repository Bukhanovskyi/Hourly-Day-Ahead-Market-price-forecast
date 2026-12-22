# Hourly Day-Ahead Market price forecast (Ukraine) — 1 day ahead

> **Real market data.** All prices are real hourly prices of the Ukrainian electricity market, taken from the files published by Ukrenergo on the [balancing market results page](https://ua.energy/uchasnikam_rinku/rezultaty-balansuyuchogo-rynku-2/#1664533607454-cd3a1ced-5300). No synthetic or simulated data are used.

The project forecasts the hourly prices of the Ukrainian **Day-Ahead Market (DAM)** for the **next day (24 hours)**, using **only the price history**. Every day at 00:00 the model forecasts the 24 hourly prices of that day. Forecasts 3 and 7 days ahead are made too, but the main goal and the focus of this README is the **1-day-ahead forecast**.

The project is a time-series study:
- analysis of the series;
- a wide range of models, from baselines to an LSTM;
- an honest walk-forward evaluation;
- a test of the frozen model on 2026, a year in which the market changed under wartime conditions;
- simple automatic rules that correct the 1-day forecast where the model is weak.

## Market context: a power system under attack

The data cover a power system at war. Since Russia's full-scale invasion in 2022, Ukraine's energy infrastructure has been attacked again and again, and the attacks shape the prices this project tries to forecast.

- **Winter 2025 – 2026:**
  - In January 2026 massive missile and drone attacks hit power plants, substations and transmission lines.
  - A state of emergency was declared in the power system, with emergency outages in many regions, record electricity imports and no commercial exports.
  - The average DAM price rose above 10 000 UAH/MWh in several weeks of January and February.
- **Spring and summer 2026:** with fewer systemic attacks and high solar output, prices fell (around 4 000 UAH/MWh in some weeks of May – June), and midday prices often dropped to near zero.
- **Autumn 2026:** a new wave of attacks targeted power plants and high-voltage substations, with hundreds of attacks since September. After a strike on 20 November, Ukraine stopped electricity exports.
- **The regulator changed the market rules too:** the price caps of the day-ahead market were raised several times (4 000 → 7 500 → 9 000 → 15 000 UAH/MWh over 2022 – 2025), and they changed again in 2026.

**Why this matters for forecasting:** the attacks cause sudden jumps in the price level that cannot be seen in the price history. A model trained on calmer periods pulls its forecast back towards "normal" prices, so it loses most in the months of the heaviest attacks (January, February and November 2026). This is the main reason for the corrections in the [Forecast rules](#forecast-rules) section.

## Key results (1 day ahead)

The final model is the **median of three forecasts**:
- naive "same hour yesterday" (naive 24);
- XGBoost on lag features;
- a direct multi-horizon LSTM.

On top of it, **three simple rules** correct the 1-day forecast (see [Forecast rules](#forecast-rules)).

The main measure is the **gain over naive 24**, the forecast "the price will be the same as yesterday at this hour":

`gain = 1 − MAE(model) / MAE(naive 24)`

Naive 24 lives through the same market, so this gain can be compared across years, even when the price level and the volatility change.

1-day forecast, January – November of every year (MAE in UAH/MWh):

| Year | Role | Naive 24 MAE | Final model MAE | Gain over naive 24 |
|---|---|---|---|---|
| 2024 | validation (model choice) | 759 | 718 | **+5.4 %** |
| 2025 | test (untouched) | 946 | 873 | **+7.7 %** |
| 2026 | new year, frozen model | 1 652 | 1 627 | **+1.5 %** |

- **The gain held from validation to test,** so it is not an artefact of tuning on 2024.
- **2026 is much harder:**
  - "Yesterday" became a much worse guess: naive 24's error rose by 75 %, from 946 to 1 652 UAH/MWh.
  - The frozen model still beats it, but only slightly.
  - It loses in the months of the heaviest attacks: January (−11 %), February (−13 %) and November (−2 %).
- **With the forecast rules,** the 1-day gain in 2026 rises by about 3 percentage points, and changes by less than 1 point in 2024 – 2025 (see below).
- For reference, the gain at 3 and 7 days ahead is larger (14 – 15 % in 2024 – 2025, 8 – 10 % in 2026). Yesterday's price says little about next week, while the models capture the weekly pattern and the level.

### Each model and the ensemble (1 day ahead)

1-day MAE, UAH/MWh, and gain over naive 24, January – November:

| Model | 2024 | 2025 | 2026 |
|---|---|---|---|
| Naive 24 | 759 | 946 | 1 652 |
| XGBoost (lag features) | 815 (−7.4 %) | 940 (+0.6 %) | 1 696 (−2.7 %) |
| LSTM (direct, 168 h) | 812 (−7.0 %) | 956 (−1.1 %) | 1 790 (−8.4 %) |
| Ensemble: median of naive 24 + XGBoost + LSTM | 720 (+5.2 %) | 880 (+6.9 %) | 1 635 (+1.0 %) |
| **Ensemble + previous-day rule /3 (final)** | **718 (+5.4 %)** | **873 (+7.7 %)** | **1 627 (+1.5 %)** |

- **Neither XGBoost nor the LSTM reliably beats "yesterday" on its own at 1 day.** Only XGBoost does in 2025, and by just 0.6 %.
- **Their median with naive 24 does, in every year.** The members make different errors, and the median cancels part of them.
- **The LSTM lost the most in 2026** (−8.4 %). It reacts slowly to sudden jumps in the price level.

## Forecast rules

The model is good at the *shape* of the next day, but it has three systematic weaknesses at 1 day ahead. Each weakness gets a simple rule that needs only data known at 00:00. All three change only the first 24 hours of the forecast.

### Rule 1 — previous-day rule (/3) for near-zero hours

- **Problem:** on sunny days the midday price often falls to near zero (solar generation). The ensemble still forecasts several thousand UAH/MWh for these hours the next day, because XGBoost and the LSTM pull it up.
- **Rule:** if the price of an hour *yesterday* was below **100 UAH/MWh**, the forecast for the same hour today is **divided by 3**.
- **How it was chosen:** the divisor (1 = no rule, 2 or 3) was chosen on 2024 and tested on 2025.
- **Effect:**
  - On the flagged hours the error falls by about 14 %.
  - It fires more often as near-zero hours become common: 229 hours in 2025, 532 in 2026.
  - Overall it adds 0.2 – 0.8 percentage points to the 1-day gain.

### Rule 2 — naive 24 in the evening (19 – 23 h)

- **Problem:** the analysis by hour of the day shows that the model loses to "yesterday" in the evening in **every** year. The evening peak is the hour of highest demand and the least solar, and yesterday's peak is a better guess than the models.
- **Rule:** for **19 – 23 h** the forecast is simply the price of the same hour yesterday.
- **Effect:** the 1-day gain rises by about **1 percentage point in every year**.

### Rule 3 — switch to naive 24 after a bad month

- **Problem:** in extreme months (the attack waves of winter 2026) the whole model is worse than "yesterday" for weeks.
- **Rule:**
  - Every day at 00:00, the 1-day MAE of the forecast (after rules 1 and 2) is compared with that of naive 24 over the **last 28 days**. All of these are known at that moment, and December of the previous year counts for January.
  - If the forecast was worse by more than a margin, the **whole next day** is forecast with naive 24.
  - The window of 28 days was the most stable option. The margin (0 % or 5 %) is chosen by code as the best mean gain over 2025 and 2026.
- **Effect:**
  - February 2026 goes from −14 % to 0 % against naive 24 (the whole month on naive 24), and January from −7 % to −4 %.
  - In normal months the switch almost never turns on. In 2024 – 2025 it costs only 0.2 – 0.3 points.
  - It reacts late: it needs about four bad weeks before it switches.

### Effect of the rules (1 day ahead, whole years; 2026: January – November)

| Forecast | 2024 | 2025 | 2026 |
|---|---|---|---|
| Final model (ensemble + rule 1) | 711 (+5.4 %) | 892 (+6.2 %) | 1 610 (+2.5 %) |
| + rule 2: naive 24 at 19 – 23 h | 702 (+6.6 %) | 885 (+7.0 %) | 1 596 (+3.4 %) |
| **+ rule 3: switch after a bad month** | **705 (+6.3 %)** | **886 (+6.8 %)** | **1 561 (+5.5 %)** |

MAE in UAH/MWh, gain over naive 24 in brackets. Rules 2 and 3 were chosen with 2026 data, so their effect on 2026 is not an independent test. The next year is their honest test.

## Data

- **Source:** real hourly DAM prices from the "actual imbalance prices" files of [Ukrenergo, balancing market results](https://ua.energy/uchasnikam_rinku/rezultaty-balansuyuchogo-rynku-2/#1664533607454-cd3a1ced-5300), January 2022 – November 2026 (UAH/MWh).
- **No weather, generation, outage or load data:** this is deliberate, to see how far price history alone can go.

## Approach

1. **Exploration:** trend, daily and weekly seasonality, the deepening midday dip caused by solar generation, near-zero hours and price caps.
2. **Stationarity:** decomposition, ADF / KPSS tests, log and seasonal differencing, ACF / PACF analysis.
3. **Evaluation protocol:** walk-forward backtest. Every day at 00:00 a forecast is made from data up to 23:00 of the previous day. Models are refitted on the 1st of every month, using earlier data only.
4. **Models**
   - Baselines: seasonal naive (24 h), mean of the same hour over the last 7 days.
   - Statistical: exponential smoothing, Theta, Prophet, SARIMA.
   - Machine learning on lag features (14 daily and 3 weekly lags, calendar features): Ridge, gradient boosting, XGBoost with absolute-error loss, MLP.
   - Deep learning: a direct multi-horizon LSTM, fine-tuned every month.
   - Ensembles: mean and median of the best 3, 4 and 5 models.
5. **Model choice:** made by code, on the **1-day MAE** of 2024.
6. **Tuning:** only the members of the best model are tuned.
   - XGBoost: base version, random search and Hyperopt (TPE), with time-ordered splits instead of random CV folds.
   - LSTM: refit every 2 weeks instead of every month.
   - A setting is changed only if it improves the best model by **more than 1 %**. Smaller gains are within the noise of one year.
7. **Test on 2025:** the frozen model, with no re-tuning, and the choice of rule 1.
8. **New year (2026), in a separate notebook:**
   - **Check:** the saved 2024 and 2025 backtests are reproduced exactly first.
   - **2026 analysis:**
     - how the market changed;
     - the gain over naive 24 by year, month and hour;
     - each ensemble member separately and together.
   - **Rules:** rules 2 and 3 are added.
   - **Next day:** a forecast for the day after the last date in the data.

## Main findings

- **"Yesterday" is a hard baseline for the next day's hourly prices.** Most single models (statistical, ML and LSTM) are not better than naive 24 at 1 day ahead. The gain comes from combining models whose errors differ.
- **Where the model wins and loses (1 day ahead):**
  - It wins most in the **morning ramp** (7 – 8 h: +20 – 35 %).
  - It loses in the **evening peak** (19 – 23 h, hence rule 2) and at **midday**, with its near-zero prices (hence rule 1).
- **Tuning brought less than 1 %.** The remaining error needs new information, not new parameters.
- **War-related shocks are the biggest source of error.** In the months of heavy attacks the price level jumps in ways that price history cannot anticipate. Simple rules (rule 3) limit the damage, but they react only after the fact.

## Repository structure

```
├── DAM_price_forecast.ipynb   # main notebook: analysis, models, tuning, test 2025, saving the final model (Steps 1 – 11)
├── 2026_testing.ipynb         # the frozen model on 2026: market change, comparison with 2024 – 2025 and naive 24, rules 2 – 3, next-day forecast
├── func.py                    # functions of the project (imported by both notebooks)
├── final_config.json          # the frozen final model (written by Step 11)
├── prices.csv                 # hourly DAM prices
├── predictions/               # saved backtests (created by the notebooks)
└── forecasts/                 # next-day forecasts (created by 2026_testing.ipynb)
```

## Limitations and next steps

- **Price history only:** outage schedules, attack reports, weather and solar output would be the next source of accuracy, especially in crisis months and at midday.
- **Midday hours:** a two-stage model, the probability of a near-zero price plus a regression for normal hours, could replace the simple /3 rule.
- **Honest test of the rules:** rules 2 and 3 were chosen with 2026 data. They need 2027 as an untouched test year.

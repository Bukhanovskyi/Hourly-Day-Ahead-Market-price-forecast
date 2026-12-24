"""Functions and classes of the DAM price forecast project (hourly DAM price forecast, Ukraine).
The notebooks 1_data_and_eda, 2_models_validation, 3_tuning_and_test and 4_2026_testing import them with `from func import *`.
Every function gets its data as parameters; none of them reads variables of a notebook."""
import warnings
warnings.filterwarnings("ignore")

import calendar, copy, json, logging, re, time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from numpy.lib.stride_tricks import sliding_window_view
from tqdm import tqdm
try:
    from IPython.display import display
except ImportError:                      # outside Jupyter
    display = print

import statsmodels.api as sm
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

from darts import TimeSeries
from darts.utils.missing_values import fill_missing_values
from darts.models import NaiveSeasonal, NaiveMovingAverage, ExponentialSmoothing, Theta, Prophet
from darts.utils.utils import SeasonalityMode

from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.inspection import permutation_importance
from xgboost import XGBRegressor

import torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# columns of the feature table (Step 6) that are not model inputs
NON_FEATURES = ("origin", "target_ts", "level", "y_true", "y_ratio")


# ====================================================================================================
# Step 1
# ====================================================================================================

# ====================================================================================================
# Step 2 — Exploratory analysis: trend, seasonality, decomposition
# ====================================================================================================

def zoom(dec, title, start=None, end=None):
    """The 4 parts of a decomposition for a short window (default: the first 3 weeks)."""
    start = dec.observed.index[0] if start is None else pd.Timestamp(start)
    end = start + pd.Timedelta(days=21) if end is None else pd.Timestamp(end)
    fig, axes = plt.subplots(4, 1, figsize=(14, 9), sharex=True)
    for ax, (name, comp) in zip(axes, [("observed", dec.observed), ("trend", dec.trend),
                                       ("seasonal", dec.seasonal), ("residual", dec.resid)]):
        comp.loc[start:end].plot(ax=ax); ax.set_ylabel(name)
    fig.suptitle(title, y=0.92); plt.show()


# ====================================================================================================
# Step 3 — Stationarity, transformations, ACF / PACF
# ====================================================================================================

def stationarity_report(s, name, maxlag=48, alpha=0.05):
    """ADF (H0: unit root) and KPSS (H0: stationary) for one series."""
    s = s.dropna()
    adf_p = adfuller(s, maxlag=maxlag, autolag="AIC")[1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")      # KPSS p-value is capped to the 0.01 - 0.10 table range
        kpss_p = kpss(s, regression="c", nlags="auto")[1]
    return {"series": name,
            "ADF p": adf_p,
            "KPSS p (capped 0.01-0.1)": kpss_p,
            "verdict": "stationary" if (adf_p < alpha and kpss_p >= alpha)
                       else "non-stationary" if (adf_p >= alpha and kpss_p < alpha)
                       else "mixed / check"}


def acf_pacf(s, title, lags=24 * 8, period=24):
    """ACF and PACF side by side; a red line at every multiple of `period`."""
    s = s.dropna()
    fig, axes = plt.subplots(1, 2, figsize=(15, 4))
    plot_acf(s,  lags=lags, ax=axes[0], zero=False, auto_ylims=True)
    plot_pacf(s, lags=lags, ax=axes[1], zero=False, method="ywm", auto_ylims=True)
    axes[0].set_title(f"ACF — {title}"); axes[1].set_title(f"PACF — {title}")
    for ax in axes:
        for k in range(period, lags + 1, period): ax.axvline(k, color="red", alpha=0.15)
    plt.tight_layout(); plt.show()


# ====================================================================================================
# Step 4 — Baselines, metrics and multi-day backtesting
# ====================================================================================================

@dataclass
class Setup:
    """A box with everything one walk-forward backtest needs: the data and the rules.
    Every helper gets it as its FIRST argument, so no helper reads global variables.
    For another dataset or another period just make a new Setup."""
    y: pd.Series                                     # regular hourly series; nothing after y.index[-1] is ever used
    start: pd.Timestamp                              # first forecast origin (00:00)
    horizons: dict                                   # name -> hours ahead
    stride: int = 24                                 # hours between two forecast origins
    out_dir: Path = Path("predictions")              # where files are written
    pred_store: dict = field(default_factory=dict)   # (stage, model, horizon) -> forecasts table
    results: list = field(default_factory=list)      # one metrics row per (stage, model, horizon)
    ft: pd.DataFrame = None                          # feature table of Step 6 (filled by add_features)
    features: list = None                            # its feature columns
    last_fit: dict = field(default_factory=dict)     # last fitted ML model per name
    ensembles: dict = field(default_factory=dict)    # ensemble name -> (members, "mean" / "median"), filled by ensemble()

    def __post_init__(self):
        self.start = pd.Timestamp(self.start)
        self.out_dir = Path(self.out_dir)
        self.series = TimeSeries.from_series(self.y, freq="h")      # the same data for the Darts models

    @property
    def end(self):          # last known hour
        return self.y.index[-1]

    @property
    def h_max(self):        # the longest horizon
        return max(self.horizons.values())

    @property
    def origins(self):      # all forecast origins (some are dropped later for long horizons)
        return pd.date_range(self.start, self.end.normalize(), freq=f"{self.stride}h")


def add_model(models, name, run, spec=None, setup=None, stage="before_tuning"):
    """Remember how a model is made: run(setup, stage) computes its backtest. The test year (Step 9) calls the same
    function, so validation and test use exactly the same models. `spec` = its settings for the final forecast
    forecast functions of the next-year test (None = the model cannot be used there). With `setup` the backtest is run at once."""
    models[name] = {"run": run, "spec": spec}
    if setup is not None:
        run(setup, stage)
    return name


def matrix_to_table(y, origin_pos, pred):
    """Forecasts as a matrix (one row per origin, one column per lead hour) -> the same long table.
    `origin_pos` = positions of the origins in y; all forecast hours must lie inside y."""
    origin_pos = np.asarray(origin_pos); n_o, h = pred.shape
    pos = (origin_pos[:, None] + np.arange(h)[None, :]).ravel()
    return pd.DataFrame({"origin": np.repeat(y.index[origin_pos], h),
                         "step": np.tile(np.arange(1, h + 1), n_o),
                         "timestamp": y.index[pos],
                         "y_true": y.to_numpy(float)[pos],
                         "y_pred": np.asarray(pred, float).ravel()})


def register(setup, name, forecasts, hname, stage="before_tuning"):
    """Store the forecasts of one model for one horizon and compute its metrics.
    `forecasts` = list of Darts forecasts or a ready table with origin, step, timestamp, y_true, y_pred."""
    if isinstance(forecasts, pd.DataFrame):
        df = forecasts
    else:                                                       # list of Darts forecasts -> origin, step, timestamp, y_true, y_pred
        lens = [len(f) for f in forecasts]
        ts = pd.DatetimeIndex(np.concatenate([f.time_index.values for f in forecasts]))
        df = pd.DataFrame({"origin": np.repeat(pd.DatetimeIndex([f.start_time() for f in forecasts]), lens),
                           "step": np.concatenate([np.arange(1, n + 1) for n in lens]),
                           "timestamp": ts, "y_true": setup.y.reindex(ts).to_numpy(),
                           "y_pred": np.concatenate([f.values().ravel() for f in forecasts])})
    e = df["y_pred"] - df["y_true"]
    setup.pred_store[(stage, name, hname)] = df
    setup.results.append({"stage": stage, "model": name, "horizon": hname, "n_forecasts": df["origin"].nunique(),
                          "MAE": e.abs().mean(), "RMSE": np.sqrt((e ** 2).mean()),
                          "sMAPE": (200 * e.abs() / (df["y_true"].abs() + df["y_pred"].abs())).mean(),
                          "nMAE %": 100 * e.abs().mean() / df["y_true"].mean()})


def results_table(setup, stage="before_tuning", metric="MAE", order=None):
    """Table of one metric: rows = models, columns = horizons. `order` = optional list of models."""
    r = pd.DataFrame(setup.results)
    r = r[r["stage"] == stage].drop_duplicates(["model", "horizon"], keep="last")
    t = r.pivot(index="model", columns="horizon", values=metric)[list(setup.horizons)]
    return t if order is None else t.loc[order]


def show_results(setup, stage="before_tuning", metrics=("MAE", "RMSE", "sMAPE", "nMAE %")):
    """Show a table for each metric: the best model first (by its best MAE), the best value of each column in green.
    Returns the MAE table in this order (used later for charts)."""
    titles = {"MAE": "MAE", "RMSE": "RMSE", "sMAPE": "sMAPE, %", "nMAE %": "nMAE, % of the mean price"}
    mae = results_table(setup, stage, "MAE"); order = mae.min(axis=1).sort_values().index
    for m in metrics:
        nd = 0 if m in ("MAE", "RMSE") else 1                        # prices without decimals, percentages with one
        print(titles.get(m, m))
        display(results_table(setup, stage, m, order).round(nd).style.highlight_min(color="lightgreen", axis=0).format(f"{{:.{nd}f}}"))
    return mae.loc[order]


def backtest_darts(setup, model, name, stage="before_tuning", retrain=True, **kwargs):
    """Rolling-origin backtest of a Darts model for all horizons of the setup."""
    for hname, h in setup.horizons.items():
        fc = model.historical_forecasts(setup.series, start=setup.start, forecast_horizon=h, stride=setup.stride,
                                        retrain=retrain, last_points_only=False, verbose=False, **kwargs)
        register(setup, name, fc, hname, stage)
    print(f"done: {name}")


def seasonal_mean_backtest(setup, name, period, n, stage="before_tuning", stat="mean"):
    """Custom baseline: forecast = mean (or median) of the same hour over the previous `n` seasons
    (period=24 -> previous days, period=168 -> same weekday in previous weeks).
    Only values that were already known at the forecast origin are used. Vectorised: no loop over origins."""
    vals = setup.y.to_numpy(float)
    pos0 = setup.y.index.get_indexer(setup.origins)                    # position of every origin in y
    agg = np.mean if stat == "mean" else np.median
    for hname, h in setup.horizons.items():
        p = pos0[pos0 + h <= len(vals)]                                 # the whole horizon must be known
        k = np.arange(h)
        lags = period * (k[None, :] // period + 1 + np.arange(n)[:, None])        # (n, h) hours back, always before the origin
        idx = p[:, None, None] + k[None, None, :] - lags[None, :, :]               # (origins, n, h)
        ref = np.where(idx >= 0, vals[np.clip(idx, 0, None)], np.nan)
        register(setup, name, matrix_to_table(setup.y, p, agg(ref, axis=1)), hname, stage)
    print(f"done: {name}")


def plot_lead_time(setup, names, hname="7 days", stage="before_tuning", title=None, bold=(), dashed=(), smooth=6):
    """MAE as a function of the lead hour (smoothed over `smooth` hours), one line per model.
    `bold` / `dashed` = models drawn with a thick / dashed line."""
    fig, ax = plt.subplots(figsize=(14, 4.5))
    for name in names:
        d = setup.pred_store[(stage, name, hname)]
        ((d["y_pred"] - d["y_true"]).abs().groupby(d["step"]).mean()
            .rolling(smooth, center=True, min_periods=1).mean()
            .plot(ax=ax, label=name, lw=2.3 if name in bold or name in dashed else 1.2, ls="--" if name in dashed else "-"))
    for dd in range(24, setup.horizons[hname] + 1, 24): ax.axvline(dd, color="grey", alpha=0.2)
    ax.set_xlabel("lead time, hours"); ax.set_ylabel(f"MAE ({smooth}-h smoothed)")
    ax.set_title(title or f"MAE vs lead time, {hname} forecasts ({stage})"); ax.legend(fontsize=7); plt.show()


# ====================================================================================================
# Step 5 — Statistical models
# ====================================================================================================

def register_matrix(setup, name, origins, pred, stage):
    """Forecasts of all origins as a matrix (rows = origins, columns = the longest horizon) -> register every horizon."""
    pos0 = setup.y.index.get_indexer(pd.DatetimeIndex(origins)); pred = np.asarray(pred, float)
    for hn, h in setup.horizons.items():
        keep = pos0 + h <= len(setup.y)                            # = keep_origin
        register(setup, name, matrix_to_table(setup.y, pos0[keep], pred[keep, :h]), hn, stage)


def backtest_local(setup, make_model, name, window_days=56, stage="before_tuning"):
    """Refit a local model on the last `window_days` before every origin and forecast the longest horizon;
    shorter horizons are its first hours."""
    preds = []
    for origin in tqdm(setup.origins, desc=name):
        train = setup.series.slice(origin - pd.Timedelta(days=window_days), origin - pd.Timedelta(hours=1))
        model = make_model()
        model.fit(train)
        preds.append(np.clip(model.predict(setup.h_max).values().ravel(), 0, None))      # price can't be negative
    register_matrix(setup, name, setup.origins, preds, stage)
    print(f"done: {name}")


def backtest_sarimax(setup, name, order, seasonal_order, use_exog=False, window_days=28, refit_every=7,
                     stage="before_tuning"):
    """SARIMA(X) on the log price of the last `window_days`; parameters re-estimated every `refit_every` origins,
    in between only the state is updated with the newest data."""
    fitted, preds, h = None, [], setup.h_max
    for i, origin in enumerate(tqdm(setup.origins, desc=name)):
        win = np.log(setup.y.loc[origin - pd.Timedelta(days=window_days): origin - pd.Timedelta(hours=1)])
        fut_idx = pd.date_range(origin, periods=h, freq="h")
        ex_win = pd.DataFrame({"weekend": (win.index.dayofweek >= 5).astype(float)}, index=win.index) if use_exog else None
        ex_fut = pd.DataFrame({"weekend": (fut_idx.dayofweek >= 5).astype(float)}, index=fut_idx) if use_exog else None
        if i % refit_every == 0:                                    # re-estimate parameters
            fitted = sm.tsa.SARIMAX(win, exog=ex_win, order=order, seasonal_order=seasonal_order).fit(disp=False, maxiter=50)
            res = fitted
        else:                                                       # keep parameters, update the state
            res = fitted.apply(win, exog=ex_win, refit=False)
        preds.append(np.clip(np.exp(np.asarray(res.forecast(h, exog=ex_fut))), 0, None))
    register_matrix(setup, name, setup.origins, preds, stage)
    print(f"done: {name}")


# ====================================================================================================
# Step 6 — Machine learning on lag and calendar features
# ====================================================================================================

def min_history(n_day_lags=14, n_week_lags=3, level_hours=168):
    """Hours of history needed before the first origin."""
    return max(24 * n_day_lags, 168 * n_week_lags, level_hours)


def build_feature_table(y, origins, h=168, n_day_lags=14, n_week_lags=3):
    """One row per (origin, lead step). Uses only values strictly before the origin
    (the part of y after the origin may be NaN; it is only used for the target y_true)."""
    assert h <= 168, "week lag 1 would be after the origin for h > 168"
    vals, idx, n = y.to_numpy(float), y.index, len(y)
    p0 = idx.get_indexer(pd.DatetimeIndex(origins))                    # position of each origin in the series
    assert (p0 >= min_history(n_day_lags, n_week_lags)).all(), "not enough history before the first origin"
    k = np.arange(h)
    Pos = p0[:, None] + k[None, :]                                      # position of every target hour
    m = k // 24 + 1                                                     # days back to the nearest *known* same hour
    win168 = sliding_window_view(vals, 168)[p0 - 168]                   # last week before every origin (no Python loop)
    level = win168.mean(axis=1)[:, None]
    L = np.broadcast_to(level, Pos.shape)

    f = {}
    for j in range(n_day_lags):
        f[f"d{j+1}"] = vals[Pos - 24 * (m[None, :] + j)] / L          # same hour, m+j days back (always before the origin)
    for i in range(n_week_lags):
        f[f"w{i+1}"] = vals[Pos - 168 * (i + 1)] / L                  # same weekday and hour, i+1 weeks back
    D = np.stack([f[f"d{j+1}"] for j in range(n_day_lags)])
    f["d_mean7"]  = D[:7].mean(0)
    f["d_mean14"] = D.mean(0)
    f["d_med14"]  = np.median(D, 0)
    f["d_std14"]  = D.std(0)
    f["last24_ratio"] = np.broadcast_to(win168[:, -24:].mean(axis=1)[:, None], Pos.shape) / L
    f["last_ratio"]   = np.broadcast_to(vals[p0 - 1][:, None], Pos.shape) / L
    f["vol7_ratio"]   = np.broadcast_to(win168.std(axis=1)[:, None], Pos.shape) / L

    ft = pd.DataFrame({c: v.ravel() for c, v in f.items()})
    target_ts = idx[0] + pd.to_timedelta(Pos.ravel(), unit="h")
    ft["hour"], ft["dow"] = target_ts.hour, target_ts.dayofweek
    ft["weekend"]   = (target_ts.dayofweek >= 5).astype(int)
    ft["step"]      = np.tile(k + 1, len(p0))
    ft["day_ahead"] = (ft["step"] - 1) // 24
    ft["origin"], ft["target_ts"], ft["level"] = np.repeat(pd.DatetimeIndex(origins), h), target_ts, L.ravel()
    ft["y_true"]  = np.where(Pos < n, vals[np.minimum(Pos, n - 1)], np.nan).ravel()
    ft["y_ratio"] = ft["y_true"] / ft["level"]
    return ft


def feature_names(ft, non_features=NON_FEATURES):
    return [c for c in ft.columns if c not in non_features]


def add_features(setup, n_day_lags=14, n_week_lags=3):
    """Build the feature table for every day of setup.y (from the first day with enough history) and store it in the setup."""
    first = setup.y.index[min_history(n_day_lags, n_week_lags)].ceil("D")
    origins = pd.date_range(first, setup.end.normalize(), freq="D")
    setup.ft = build_feature_table(setup.y, origins, setup.h_max, n_day_lags, n_week_lags)
    setup.features = feature_names(setup.ft)
    return setup


def backtest_ml(setup, make_model, name, stage="before_tuning", halflife_days=None, weight_param="sample_weight"):
    """Walk-forward backtest of an ML model on the feature table of the setup (add_features first).
    make_model(features) must return a new, unfitted model.
    The model is refitted on the 1st of every month on all rows whose target is already known.
    halflife_days: optional recency weights (rows `halflife_days` old count half)."""
    ft, feats = setup.ft, setup.features
    month_starts = pd.date_range(setup.start.replace(day=1).normalize(), setup.end.normalize(), freq="MS")
    origins, preds = [], []
    for ms in tqdm(month_starts, desc=name):
        me = ms + pd.offsets.MonthBegin(1)
        train = ft[(ft["target_ts"] < ms) & ft["y_true"].notna()]                         # only targets that are already known
        test  = ft[(ft["origin"] >= max(ms, setup.start)) & (ft["origin"] < me) & ft["origin"].isin(setup.origins)]
        if test.empty:
            continue
        model = make_model(feats)
        fit_kw = {}
        if halflife_days:                                   # optional: recent rows count more (exponential decay)
            age_days = (ms - train["target_ts"]).dt.total_seconds().to_numpy() / 86400
            fit_kw[weight_param] = 0.5 ** (age_days / halflife_days)
        model.fit(train[feats], train["y_ratio"], **fit_kw)
        pred = np.clip(model.predict(test[feats]) * test["level"].to_numpy(), 0, None)    # back from ratio to price
        origins.append(test["origin"].to_numpy()[::setup.h_max])                            # the table is sorted: origin, step
        preds.append(pred.reshape(-1, setup.h_max))
        setup.last_fit[name] = (model, test)
    register_matrix(setup, name, np.concatenate(origins), np.vstack(preds), stage)
    print(f"done: {name}")


def make_ridge(features, alpha=1.0, cat=("hour", "dow")):
    """Ridge on the features: one-hot for the categorical ones, scaling for the others."""
    cat = [c for c in cat if c in features]
    num = [c for c in features if c not in cat]
    pre = ColumnTransformer([("onehot", OneHotEncoder(handle_unknown="ignore"), cat),
                             ("scale",  StandardScaler(), num)])
    return make_pipeline(pre, Ridge(alpha=alpha))


def make_histgb(features, loss="squared_error", cat=("hour", "dow")):
    """HistGradientBoosting; the columns in `cat` are treated as categories."""
    return HistGradientBoostingRegressor(loss=loss, categorical_features=[features.index(c) for c in cat if c in features],
                                         random_state=0)


def make_xgb(objective, base, **params):
    """Returns a model factory for backtest_ml: settings = `base`, changed by `params` (used by the tuning).
    XGBoost does not need the feature names, so the `features` argument is not used."""
    settings = {**base, **params}
    return lambda features=None: XGBRegressor(objective=objective, **settings, tree_method="hist", n_jobs=-1, random_state=0)


# ====================================================================================================
# Step 7 — Neural networks
# ====================================================================================================

def lstm_windows(y, origins, lookback=168, hmax=168, n_mean=7):
    """Network inputs for forecasts made at the positions `origins` of the hourly series y.
    A forecast made at position p knows only y[:p]; its targets are y[p : p+hmax] (NaN where unknown).
    All prices are divided by `level` (mean of the last `lookback` hours), so the network never sees the absolute
    price level and does not go 'out of range' when prices rise from year to year."""
    vals, idx, n = y.to_numpy(float), y.index, len(y)
    origins = np.asarray(origins)
    assert origins.min() >= max(lookback, 24 * ((hmax - 1) // 24 + n_mean)), "not enough history before the first origin"
    hour, dow = idx.hour.to_numpy(), idx.dayofweek.to_numpy()
    hist  = sliding_window_view(vals, lookback)[origins - lookback]                       # (n, lookback)
    level = hist.mean(axis=1, keepdims=True)                                             # (n, 1)
    h0  = hour[origins - lookback][:, None] + np.arange(lookback)                         # hours since midnight of the first history day
    hrs = h0 % 24                                                                        # hour of every history step
    wd  = (dow[origins - lookback][:, None] + h0 // 24) % 7                              # weekday of every history step
    x = np.stack([(hist / level).clip(0, 5), np.sin(2*np.pi*hrs/24), np.cos(2*np.pi*hrs/24),
                  np.sin(2*np.pi*wd/7), np.cos(2*np.pi*wd/7)], axis=-1).astype("float32")        # (n, lookback, 5)
    rows = np.arange(len(origins))
    ctx = np.zeros((len(origins), 31), dtype="float32")                                  # when the forecast is made: hour + weekday
    ctx[rows, hour[origins]] = 1
    ctx[rows, 24 + dow[origins]] = 1
    k = np.arange(hmax); m = k // 24 + 1                                                 # days back to the nearest known same hour
    pos = origins[:, None] + k[None, :]
    base = np.mean([vals[pos - 24 * (m[None, :] + j)] for j in range(n_mean)], axis=0) / level   # "mean of last 7 days"
    tgt = np.where(pos < n, vals[np.minimum(pos, n - 1)], np.nan) / level
    return x, ctx, base.astype("float32"), tgt.astype("float32"), level.astype("float32")


class DirectLSTM(nn.Module):
    def __init__(self, hidden=64, hmax=168, n_inputs=5, n_ctx=31):
        super().__init__()
        self.lstm = nn.LSTM(input_size=n_inputs, hidden_size=hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + n_ctx, 128), nn.ReLU(), nn.Linear(128, hmax))
    def forward(self, x, ctx, base):
        out, _ = self.lstm(x)                                                    # (batch, lookback, hidden)
        return base + self.head(torch.cat([out[:, -1, :], ctx], dim=1))          # baseline + learned correction


def lstm_train(model, y, train_origins, val_origins=None, epochs=40, lr=1e-3, patience=6, batch=128,
               lookback=168, hmax=168, verbose=True):
    x, ctx, base, tgt, level = [torch.from_numpy(a) for a in lstm_windows(y, train_origins, lookback, hmax)]
    dl = DataLoader(TensorDataset(x, ctx, base, tgt, level), batch_size=batch, shuffle=True)
    Xv = [torch.from_numpy(a) for a in lstm_windows(y, val_origins, lookback, hmax)] if val_origins is not None else None
    lstm_mae = lambda pred, tgt, lv: ((pred - tgt).abs() * lv).mean() / lv.mean()     # MAE in price units, scaled to ~1
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best, best_state, wait = float("inf"), None, 0
    for ep in range(epochs):
        model.train()
        for xb, cb, bb, tb, lb in dl:
            opt.zero_grad(); loss = lstm_mae(model(xb, cb, bb), tb, lb); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if Xv is None: continue
        model.eval()
        with torch.no_grad(): v = lstm_mae(model(Xv[0], Xv[1], Xv[2]), Xv[3], Xv[4]).item()
        if verbose: print(f"epoch {ep:2d}  train loss {loss.item():.4f}  validation loss {v:.4f}")
        if v < best - 1e-4: best, best_state, wait = v, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:                                                 # early stopping on the validation loss
                if verbose: print("early stop, best validation loss", round(best, 4))
                break
    if best_state is not None: model.load_state_dict(best_state)


def lstm_predict(model, y, origins, lookback=168, hmax=168):
    x, ctx, base, tgt, level = lstm_windows(y, origins, lookback, hmax)
    model.eval()
    with torch.no_grad(): pr = model(torch.from_numpy(x), torch.from_numpy(ctx), torch.from_numpy(base)).numpy()
    return pr, level


def lstm_full_fit(y, end, spec, verbose=True):
    """New network trained on the data before `end`; early stopping on the last `stop_months` months before `end`
    (their targets never reach `end`). The seed is fixed here, so the result does not depend on what ran before."""
    torch.manual_seed(spec["seed"]); np.random.seed(spec["seed"])
    idx, end = y.index, pd.Timestamp(end)
    p_end, p_stop = idx.searchsorted(end), idx.searchsorted(end - pd.DateOffset(months=spec["stop_months"]))
    model = DirectLSTM(spec["hidden"], spec["hmax"])
    lstm_train(model, y, np.arange(spec["min_origin"], p_stop - spec["hmax"] + 1, spec["stride_train"]),
               val_origins=np.arange(p_stop, p_end - spec["hmax"] + 1, 24), epochs=spec["epochs"], lr=spec["lr"],
               patience=spec["patience"], batch=spec["batch"], lookback=spec["lookback"], hmax=spec["hmax"], verbose=verbose)
    return model


def refit_dates(start, end, every="month"):
    """Dates of the LSTM refits from the month of `start` to `end`: the 1st of every month;
    every="2 weeks" adds the 15th, every="1 week" adds the 8th, 15th and 22nd (always also on the 1st, like the other members)."""
    start, end = pd.Timestamp(start), pd.Timestamp(end).normalize()
    ms = pd.date_range(start.replace(day=1).normalize(), end, freq="MS")
    days = [0] + {"month": [], "2 weeks": [14], "1 week": [7, 14, 21]}[every]
    dates = pd.DatetimeIndex(sorted(m + pd.Timedelta(days=d) for m in ms for d in days))
    return dates[dates <= end]


def lstm_finetune(model, y, end, spec):
    """A few more epochs on everything known before `end` (the refit). Seed fixed per refit date
    (on the 1st of a month the same seed as before, so the monthly refit gives the same result)."""
    end = pd.Timestamp(end)
    torch.manual_seed(spec["seed"] + 12 * end.year + end.month + (0 if end.day == 1 else 500 + end.day))
    lstm_train(model, y, np.arange(spec["min_origin"], y.index.searchsorted(end) - spec["hmax"] + 1, spec["stride_train"]),
               epochs=spec["ft_epochs"], lr=spec["ft_lr"], batch=spec["batch"], lookback=spec["lookback"], hmax=spec["hmax"],
               verbose=False)
    return model


def backtest_lstm(setup, spec, stage="before_tuning", names=("LSTM direct (no refit)", "LSTM direct (monthly refit)"),
                  verbose=True):
    """Walk-forward backtest of the LSTM: one fit on the data before setup.start, then
    (a) the same weights for the whole period (skipped when names[0] is None) and
    (b) fine-tuning on the refit dates: the 1st of every month, or also the 15th with spec["refit"] = "2 weeks"."""
    y, idx = setup.y, setup.y.index
    all_o = np.arange(idx.searchsorted(setup.start), len(y), setup.stride)      # forecast origins (00:00)
    model = lstm_full_fit(y, setup.start, spec, verbose)
    def to_table(o, pr, lv, h):                                    # back to prices; only origins whose whole horizon is known
        keep = o + h <= len(y)
        return matrix_to_table(y, o[keep], np.clip(pr[keep, :h] * lv[keep], 0, None))
    if names[0] is not None:
        pr, lv = lstm_predict(model, y, all_o, spec["lookback"], spec["hmax"])
        for hname, h in setup.horizons.items():
            register(setup, names[0], to_table(all_o, pr, lv, h), hname, stage)
    parts = []
    dates = refit_dates(setup.start, setup.end, spec.get("refit", "month"))
    for k, d in enumerate(dates):
        nxt = dates[k + 1] if k + 1 < len(dates) else d + pd.offsets.MonthBegin(1)
        lstm_finetune(model, y, d, spec)
        o = all_o[(all_o >= idx.searchsorted(d)) & (idx[all_o] < nxt)]
        if len(o):
            parts.append((o, *lstm_predict(model, y, o, spec["lookback"], spec["hmax"])))
    o_all, pr_all, lv_all = (np.concatenate([p[i] for p in parts]) for i in range(3))
    for hname, h in setup.horizons.items():
        register(setup, names[1], to_table(o_all, pr_all, lv_all, h), hname, stage)
    print("done:", ", ".join(n for n in names if n))


def mae_by_hour(setup, name, hname="1 day", stage="before_tuning"):
    d = setup.pred_store[(stage, name, hname)]
    return (d["y_pred"] - d["y_true"]).abs().groupby(d["timestamp"].dt.hour).mean()


def member_label(m):
    """Short label of a model for the name of an ensemble."""
    if m.startswith("Naive seasonal"): return "naive " + m.split()[-1]
    r = re.match(r"(Mean|Median) of last (\d+) days", m)
    if r: return f"{r.group(2)}-day {r.group(1).lower()}"
    for key in ("Ridge", "XGBoost", "MLP", "LSTM", "HistGB"):
        if m.startswith(key): return key
    return m


def ens_name(members, how="mean", tuned=False):
    """E.g. 'Ensemble: mean of 4 (naive 24 + 7-day mean + Ridge + XGBoost)': the name lists all members."""
    return f"Ensemble{' (tuned)' if tuned else ''}: {how} of {len(members)} ({' + '.join(member_label(m) for m in members)})"


def ensemble(setup, members, new_name, stage="before_tuning", how="mean"):
    """Combine already computed forecasts: plain average (how="mean") or median (how="median").
    The members are remembered in setup.ensembles, so the same ensemble can be rebuilt on the test year."""
    for hn in setup.horizons:
        base = setup.pred_store[(stage, members[0], hn)].copy()
        preds = pd.concat([setup.pred_store[(stage, m, hn)].set_index(["origin", "step"])["y_pred"] for m in members], axis=1)
        assert preds.notna().all().all(), "members have different sets of forecasts"
        base["y_pred"] = getattr(preds, how)(axis=1).reindex(pd.MultiIndex.from_frame(base[["origin", "step"]])).values
        register(setup, new_name, base, hn, stage)              # stores the forecasts and computes the metrics
    setup.ensembles[new_name] = (list(members), how)
    print("done:", new_name)


def member_matrix(setup, members, stage="before_tuning"):
    """One table per horizon: rows = (origin, step), columns = models; plus the actual values."""
    data = {}
    for hn in setup.horizons:
        P = pd.concat([setup.pred_store[(stage, m, hn)].set_index(["origin", "step"])["y_pred"] for m in members], axis=1, keys=members)
        y = setup.pred_store[(stage, members[0], hn)].set_index(["origin", "step"])["y_true"].reindex(P.index)
        data[hn] = (P, y)
    return data


def ens_mae(data, members, how="mean", hname="1 day", mask=None):
    """MAE of the ensemble of `members` at one horizon (optionally only for the origins selected by `mask`)."""
    P, y = data[hname]
    e = (getattr(P[list(members)], how)(axis=1) - y).abs()
    if mask is not None: e = e[mask(e.index.get_level_values("origin"))]
    return float(e.mean())


def rank_models(data, pool, hname="1 day", mask=None):
    """The models of the pool, best first (lowest MAE at `hname`)."""
    return sorted(pool, key=lambda m: ens_mae(data, [m], "mean", hname, mask))


def best_model(setup, names, stage="before_tuning", hname="1 day"):
    """The model with the lowest MAE at `hname` (day ahead) among `names`."""
    t = results_table(setup, stage, "MAE")
    return t.loc[[n for n in names if n in t.index], hname].idxmin()


def weekly_plots(d, actual, horizon="1 day", year=None, title="", label="", pdf_file=None,
                 weeks_per_figure=6, ncols=2, first_week=1, last_week=None, show=True):
    """Actual prices vs forecasts, one panel per calendar week (Monday - Sunday) of `year`.
    d        : forecasts table (origin, step, timestamp, y_pred, optional model)
    actual   : the hourly price series (pandas Series)
    year     : default = the year of the first forecast
    pdf_file : if given, all weeks are also saved to this PDF"""
    model_name = d["model"].iloc[0] if "model" in d else label
    year = d["timestamp"].iloc[0].year if year is None else year
    first_day, last_day = pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year}-12-31")
    mondays = pd.date_range(first_day - pd.Timedelta(days=first_day.weekday()), last_day, freq="W-MON")   # weeks start on Monday
    last_week = last_week or len(mondays)
    ymax = 1.05 * max(actual[str(year)].max(), d["y_pred"].max())               # common y-axis for all weeks
    if pdf_file: Path(pdf_file).parent.mkdir(parents=True, exist_ok=True)
    pdf = PdfPages(pdf_file) if pdf_file else None
    weeks = list(range(first_week, last_week + 1))
    for page in range(0, len(weeks), weeks_per_figure):
        chunk = weeks[page: page + weeks_per_figure]
        nrows = int(np.ceil(len(chunk) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(8 * ncols, 3.3 * nrows), sharey=True, squeeze=False)
        for ax, wk in zip(axes.ravel(), chunk):
            monday = mondays[wk - 1]
            start = max(monday, first_day)                                     # the first / last week of a year can be partial
            end = min(monday + pd.Timedelta(days=7), last_day + pd.Timedelta(days=1))
            hours = pd.date_range(start, end - pd.Timedelta(hours=1), freq="h")
            act = actual.reindex(hours)
            if horizon == "1 day":          # rolling day-ahead forecast: every hour has exactly one forecast
                f = d[(d["timestamp"] >= start) & (d["timestamp"] < end)].set_index("timestamp")["y_pred"]
            else:                           # one forecast issued on Monday 00:00 for the whole week
                f = d[d["origin"] == monday].set_index("timestamp")["y_pred"]
                f = f[f.index < end]
            f = f.reindex(hours)
            ax.step(hours, act, where="post", color="black", lw=1.6, label="actual")
            ax.step(hours, f, where="post", color="tab:red", lw=1.3, label="forecast")
            mae = (f - act).abs().mean()
            ax.set_title(f"Week {wk}: {start:%d %b} - {(end - pd.Timedelta(days=1)):%d %b}"
                         + (f"   MAE {mae:,.0f}" if pd.notna(mae) else "   (no forecast)"), fontsize=10)
            for dd in pd.date_range(start, end, freq="D"):
                ax.axvline(dd, color="grey", alpha=0.25, lw=0.8)
            days = pd.date_range(start, end - pd.Timedelta(days=1), freq="D")
            ax.set_xticks([x + pd.Timedelta(hours=12) for x in days])
            ax.set_xticklabels([x.strftime("%a %d") for x in days], fontsize=8)
            ax.set_xlim(start, end); ax.set_ylim(0, ymax); ax.grid(axis="y", alpha=0.3)
        for ax in axes.ravel()[len(chunk):]:
            ax.axis("off")
        axes[0, 0].legend(loc="upper left", fontsize=8)
        fig.suptitle(f"{title}, {horizon} ahead, {model_name} ({label})", y=1.0, fontsize=12)
        fig.tight_layout()
        if pdf: pdf.savefig(fig, bbox_inches="tight")
        if show: plt.show()
        plt.close(fig)
    if pdf: pdf.close()
    if pdf: print("saved:", pdf_file)


# ====================================================================================================
# Step 8 — Residual analysis and tuning
# ====================================================================================================

def pick_with_margin(table, current, score, margin):
    """The variant with the lowest score, but only if it beats `current` by more than `margin` (0.01 = 1 %);
    otherwise `current` is kept. Returns the choice and the table with the gain of every variant vs `current`."""
    table = table.copy()
    table["gain vs current, %"] = 100 * (1 - table[score] / table.loc[current, score])
    best = table[score].idxmin()
    return (best if table.loc[best, "gain vs current, %"] > 100 * margin else current), table


def xgb_trial(params, data, max_trees=600, early_stop=30):
    """One XGBoost fit with early stopping. Returns the settings, the number of trees, the MAE of XGBoost alone
    and the 1-day MAE of the best model with this XGBoost inside (the score used to choose)."""
    feats, sc = data["features"], data["score"]
    model = XGBRegressor(objective="reg:absoluteerror", n_estimators=max_trees, early_stopping_rounds=early_stop,
                         tree_method="hist", n_jobs=-1, random_state=0, **params)
    model.fit(data["fit"][feats], data["fit"]["y_ratio"], eval_set=[(data["stop"][feats], data["stop"]["y_ratio"])], verbose=False)
    pred = np.clip(model.predict(sc[feats]) * sc["level"].to_numpy(), 0, None)
    cols = [pred if m == data["slot"] else data["others"][m] for m in data["members"]]
    ens = getattr(np, data["how"])(np.column_stack(cols), axis=1)                   # np.mean or np.median, like the best model
    y = sc["y_true"].to_numpy()
    return {**params, "n_estimators": int(model.best_iteration) + 1,
            "XGBoost alone MAE": float(np.abs(pred - y).mean()), "best model MAE": float(np.abs(ens - y).mean())}


def clean_params(row):
    """The settings of one trial as plain Python numbers (they are saved to final_config.json in Step 11)."""
    keys = ["learning_rate", "max_depth", "min_child_weight", "subsample", "colsample_bytree", "gamma", "reg_alpha", "reg_lambda", "n_estimators"]
    return {k: int(row[k]) if k in ("max_depth", "n_estimators") else float(row[k]) for k in keys}


# ====================================================================================================
# Step 9 — Final test on 2025
# ====================================================================================================

def monthly_hourly_quality(forecasts, title="", show=True, metrics=("MAE", "nMAE, %", "RMSE", "mean error", "sMAPE, %")):
    """Quality of a forecasts table (timestamp, y_true, y_pred) by month x hour of the day (+ 'All' row / column).
    Returns the long table and one wide table per metric."""
    def aggregate(d, keys):
        """Metrics for every group of `keys`; e = actual - forecast (> 0: the forecast was too low)."""
        d = d.assign(e=d["y_true"] - d["y_pred"])
        d = d.assign(ae=d["e"].abs(), se=d["e"] ** 2, sm=200 * d["e"].abs() / (d["y_true"].abs() + d["y_pred"].abs()))
        if not keys:
            d, keys = d.assign(_all=1), ["_all"]
        g = d.groupby(keys).agg(n=("e", "size"), mean_price=("y_true", "mean"), MAE=("ae", "mean"),
                                mse=("se", "mean"), mean_error=("e", "mean"), sm=("sm", "mean")).reset_index()
        return pd.DataFrame({"n": g["n"], "mean price": g["mean_price"], "MAE": g["MAE"], "RMSE": np.sqrt(g["mse"]),
                             "mean error": g["mean_error"], "sMAPE, %": g["sm"],
                             "nMAE, %": 100 * g["MAE"] / g["mean_price"]}, index=g.index).join(g[[k for k in keys if k != "_all"]])

    months, hours, metrics = [calendar.month_abbr[m] for m in range(1, 13)], list(range(24)), list(metrics)
    d = forecasts.copy()
    d["Month"] = d["timestamp"].dt.month.map(lambda m: calendar.month_abbr[m])
    d["Hour"] = d["timestamp"].dt.hour
    long = pd.concat([aggregate(d, ["Month", "Hour"]),
                      aggregate(d, ["Month"]).assign(Hour="All"),
                      aggregate(d, ["Hour"]).assign(Month="All"),
                      aggregate(d, []).assign(Month="All", Hour="All")], ignore_index=True)
    long = long[["Month", "Hour", "n", "mean price"] + metrics]
    rows, cols = months + ["All"], hours + ["All"]
    tables = {m: long.pivot(index="Month", columns="Hour", values=m).reindex(index=rows, columns=cols) for m in metrics}
    rows_in = [m for m in months if m in set(d["Month"])]                        # months present in the file
    if show:
        for name, t in tables.items():
            print(f"{name}  (rows = month, columns = hour of day; {title})")
            cells = pd.IndexSlice[rows_in, hours]
            if name == "mean error":
                lim = t.loc[rows_in, hours].abs().max().max()
                sty = t.style.format("{:.0f}").background_gradient(cmap="RdBu", axis=None, vmin=-lim, vmax=lim, subset=cells)
            else:
                sty = t.style.format("{:.1f}" if "%" in name else "{:.0f}").background_gradient(cmap="YlOrRd", axis=None, subset=cells)
            display(sty)
    return long, tables


# ====================================================================================================
# Step 10 — Previous-day rule for very low prices
# ====================================================================================================

def mae_of(d, col, mask=None):
    e = (d["y_true"] - d[col]).abs()
    return (e if mask is None else e[mask]).mean()


def swp_mae(d, col):
    w = np.clip(np.sin(np.radians(d["elev"].to_numpy())), 0, None); day = d["timestamp"].dt.normalize().to_numpy()
    def daily(v):
        x = pd.DataFrame({"v": v * w, "w": w, "d": day}).groupby("d").sum(); return (x["v"] / x["w"]).to_numpy()
    a, f = daily(d["y_true"].to_numpy()), daily(d[col].to_numpy()); ok = ~np.isnan(a) & ~np.isnan(f)
    return np.abs(a - f)[ok].mean()


# ====================================================================================================
# The frozen final method: training and forecasts (used by 4_2026_testing.ipynb)
# ====================================================================================================

def to_hourly(path, target="DAM price", date_col="Date", hour_col="Start hour", verbose=True):
    """Prices file (date column, start hour column, ..., target) -> regular hourly pandas Series.
    Duplicated hours: the last row is kept. Missing hours (e.g. the summer-time change) are interpolated."""
    raw = pd.read_csv(path)
    raw["timestamp"] = pd.to_datetime(raw[date_col].astype(str) + " " + raw[hour_col].astype(str))
    raw = raw.dropna(subset=[target]).sort_values("timestamp")
    n_dup = int(raw["timestamp"].duplicated().sum())
    s = raw.drop_duplicates("timestamp", keep="last").set_index("timestamp")[target]
    full = s.asfreq("h")
    n_miss = int(full.isna().sum())
    if verbose:
        print(f"{path}: {len(raw):,} rows, {s.index[0]} .. {s.index[-1]} | duplicates removed: {n_dup} | missing hours interpolated: {n_miss}")
        if n_miss > 10:
            print("WARNING: more than 10 missing hours - the data have gaps, check the file")
    return full.interpolate()


def complete_days(y):
    """Cut an incomplete last day (the last hour must be 23:00)."""
    return y if y.index[-1].hour == 23 else y[: y.index[-1].normalize() - pd.Timedelta(hours=1)]


def member_title(col, spec):
    """Readable name of a member for the tables."""
    if spec["kind"] == "naive":  return "Naive 24 (yesterday)"
    if spec["kind"] == "window": return f"{spec['stat'].capitalize()} of last {spec['n']} days"
    if spec["kind"] == "ridge":  return f"Ridge (alpha {spec['alpha']:g})" + (f", half-life {spec['halflife']}d" if spec.get("halflife") else "")
    return {"xgb": "XGBoost", "lstm": "LSTM"}.get(spec["kind"], col)


def train_models(y, cfg, previous=None, verbose=False, lstm_only=False):
    """Train the learned members on all history in y (hourly Series): Ridge / XGBoost from scratch;
    the LSTM is fine-tuned from `previous` (the models of the month before, as in the backtest) or, without it,
    trained from scratch and then fine-tuned. Returns a dict with the fitted members and the settings used.
    lstm_only=True (with `previous`): only the LSTM is fine-tuned, the other members are kept (refits between the 1sts)."""
    y = y.asfreq("h")
    cutoff = y.index[-1] + pd.Timedelta(hours=1)
    if lstm_only and previous is not None:
        fitted = dict(previous["fitted"])
        for col, spec in cfg["members"].items():
            if spec["kind"] == "lstm":
                fitted[col] = lstm_finetune(copy.deepcopy(previous["fitted"][col]), y, cutoff, spec)
        return {**previous, "fitted": fitted, "trained_until": y.index[-1]}
    first = y.index[min_history(cfg["n_day_lags"], cfg["n_week_lags"])].ceil("D")
    origins = pd.date_range(first, y.index[-1].normalize(), freq="D")
    ft = build_feature_table(y, origins, cfg["h_max"], cfg["n_day_lags"], cfg["n_week_lags"])
    ft = ft[ft["y_true"].notna()]                            # only rows whose target is already known
    feats = feature_names(ft)
    fitted = {}
    for col, spec in cfg["members"].items():
        if spec["kind"] == "ridge":
            kw = {}
            if spec.get("halflife"):                         # recency weights, as in the backtest
                age_days = (cutoff - ft["target_ts"]).dt.total_seconds().to_numpy() / 86400
                kw["ridge__sample_weight"] = 0.5 ** (age_days / spec["halflife"])
            fitted[col] = make_ridge(feats, spec["alpha"]).fit(ft[feats], ft["y_ratio"], **kw)
        elif spec["kind"] == "xgb":
            fitted[col] = make_xgb("reg:absoluteerror", spec["params"])().fit(ft[feats], ft["y_ratio"])
        elif spec["kind"] == "lstm":
            prev = (previous or {}).get("fitted", {}).get(col)
            model = copy.deepcopy(prev) if prev is not None else lstm_full_fit(y, cutoff, spec, verbose)
            fitted[col] = lstm_finetune(model, y, cutoff, spec)
    return {"fitted": fitted, "features": feats, "cfg": cfg, "trained_until": y.index[-1], "n_rows": len(ft),
            "all_trained_until": y.index[-1]}                 # last time ALL members were trained


def member_forecasts(models, ft, y_ext):
    """Forecasts of all members for the rows of a feature table (price units, clipped at 0 as in the backtest).
    y_ext = the price series the table was built from (the LSTM reads its history from it)."""
    cfg, lvl, out = models["cfg"], ft["level"].to_numpy(), {}
    for col, spec in cfg["members"].items():
        kind = spec["kind"]
        if kind == "naive":
            p = ft["d1"].to_numpy() * lvl                                             # same hour yesterday
        elif kind == "window":
            D = ft[[f"d{j}" for j in range(1, spec["n"] + 1)]]                        # same hour, last n days
            p = getattr(D, spec["stat"])(axis=1).to_numpy() * lvl
        elif kind in ("ridge", "xgb"):
            p = models["fitted"][col].predict(ft[models["features"]]) * lvl
        elif kind == "lstm":
            assert spec["hmax"] == cfg["h_max"]
            pos = y_ext.index.get_indexer(pd.DatetimeIndex(ft["origin"].unique()))
            pr, lv = lstm_predict(models["fitted"][col], y_ext, pos, spec["lookback"], spec["hmax"])
            p = (pr * lv).ravel()                                                     # the table is sorted: origin, step
        out[col] = np.clip(p, 0, None)
    return pd.DataFrame(out, index=pd.DatetimeIndex(ft["target_ts"], name="timestamp"))


def final_forecast(members, steps, prev_price, combine="median", low_rule=True, low_price=100.0, divisor=3):
    """Combine the members, then the previous-day rule (only where the previous day is known: step <= 24).
    Returns a table with step, forecast, forecast_base, rule_flag and the members."""
    out = pd.DataFrame({"step": np.asarray(steps), "forecast_base": getattr(members, combine)(axis=1).to_numpy()},
                       index=members.index)
    out = pd.concat([out, members], axis=1)
    out["rule_flag"] = ((out["step"].to_numpy() <= 24) & (np.asarray(prev_price) < low_price)) if low_rule else False
    out["forecast"] = np.where(out["rule_flag"], out["forecast_base"] / divisor, out["forecast_base"])
    return out[["step", "forecast", "forecast_base", "rule_flag"] + list(members.columns)]


def check_new_data(y, new_from="2026-01-01", low_price=100.0):
    """Quick sanity report of the hourly series, with a look at the part after `new_from`."""
    new_from = pd.Timestamp(new_from)
    old, new = y[y.index < new_from], y[y.index >= new_from]
    print(f"series: {y.index[0]} .. {y.index[-1]}  ({len(y):,} hours)")
    if new.empty:
        print(f"no data from {new_from:%Y-%m-%d} on"); return
    full_days = int(new.groupby(new.index.normalize()).size().eq(24).sum())
    print(f"new part: {len(new):,} hours = {full_days} complete days, last hour {new.index[-1]}")
    print(f"price range of new data: {new.min():,.0f} .. {new.max():,.0f} | negative values: {int((new < 0).sum())}")
    last_year = old[old.index >= new_from - pd.DateOffset(years=1)]
    print(f"mean price: new {new.mean():,.0f} vs last 12 months of old data {last_year.mean():,.0f} "
          f"({100 * (new.mean() / last_year.mean() - 1):+.0f} %)")
    print(f"hours with price < {low_price:.0f}: new {100 * (new < low_price).mean():.1f} % of hours "
          f"| last 12 months {100 * (last_year < low_price).mean():.1f} %")
    cap = old.max()
    if new.max() > cap * 1.01:
        print(f"WARNING: new prices are above the old maximum ({cap:,.0f}) - the market cap may have changed")


def load_config(path="final_config.json"):
    """The frozen settings of the final method saved by Step 11 of 3_tuning_and_test.ipynb."""
    return json.loads(Path(path).read_text())


# ====================================================================================================
# Test of a new year (4_2026_testing.ipynb)
# ====================================================================================================

HORIZON_HOURS = {"1 day": 24, "3 days": 72, "7 days": 168}


def year_backtest(y, cfg, year, folder="predictions/yearly", rerun=False, verbose=False):
    """Walk-forward backtest of the frozen final method on one calendar year, with the protocol of the 2025 test:
    the models are first trained on the data before 1 January (the LSTM from scratch), refitted on the 1st of every
    month, and a 168-hour forecast is made every day at 00:00. Only data up to the end of `year` are used, so the year
    is judged exactly like the test year 2025. Saved to folder/final_<year>.csv.gz and loaded from there (rerun=False),
    unless new days were added to the data of that year: then the year is computed again."""
    path = Path(folder) / f"final_{year}.csv.gz"
    y_year = complete_days(y[: pd.Timestamp(f"{year}-12-31 23:00")])
    if path.exists() and not rerun:
        res = pd.read_csv(path, parse_dates=["origin", "timestamp"])
        if res["origin"].max() >= y_year.index[-1].normalize():          # the saved file covers all days with data
            return res
        print(f"{year}: new data after {res['origin'].max():%Y-%m-%d} -> the backtest of {year} is repeated")
    t0 = time.time()
    # --- walk-forward: refit on the 1st of each month on earlier data only (the LSTM fine-tuned from the month before;
    #     with spec["refit"] = "2 weeks" / "1 week" the LSTM alone is fine-tuned again in between) ---
    y_h, start, end = y_year.asfreq("h"), pd.Timestamp(f"{year}-01-01"), y_year.index[-1].normalize()
    every = next((sp.get("refit", "month") for sp in cfg["members"].values() if sp["kind"] == "lstm"), "month")
    rows, models = [], None
    dates = refit_dates(start, end, every)
    for k, m0 in enumerate(dates):
        nxt = dates[k + 1] if k + 1 < len(dates) else m0 + pd.offsets.MonthBegin(1)
        days = pd.date_range(max(m0, start), min(nxt - pd.Timedelta(days=1), end), freq="D")
        models = train_models(y_h[: m0 - pd.Timedelta(hours=1)], cfg, previous=models,   # only data before the refit date
                              lstm_only=m0.day != 1)                                      # in between: only the LSTM
        if verbose: print(f"{m0:%Y-%m-%d}: models trained on {models['n_rows']:,} rows, {len(days)} forecast days")
        if len(days) == 0:
            continue
        # pad y with NaN so that every forecast hour has a place (features use only hours before each origin)
        ext = y_h.reindex(pd.date_range(y_h.index[0], max(y_h.index[-1], days[-1] + pd.Timedelta(hours=cfg["h_max"] - 1)), freq="h"))
        ft = build_feature_table(ext, days, cfg["h_max"], cfg["n_day_lags"], cfg["n_week_lags"])
        members = member_forecasts(models, ft, ext)
        prev = y_h.reindex(members.index - pd.Timedelta(hours=24)).to_numpy()   # the rule uses it only for step <= 24 (before the origin)
        f = final_forecast(members, ft["step"], prev, cfg["combine"], True, cfg["low_price"], cfg["divisor"]).reset_index()
        f.insert(0, "origin", ft["origin"].to_numpy())
        if "naive24" not in f:
            f["naive24"] = ft["d1"].to_numpy() * ft["level"].to_numpy()          # reference only, not a member
        rows.append(f)
    res = pd.concat(rows, ignore_index=True)
    res["y_true"] = y_h.reindex(res["timestamp"]).to_numpy()
    res = res.dropna(subset=["y_true"]).reset_index(drop=True)                # hours not known yet
    member_cols = [c for c in cfg["members"] if c != "naive24"]
    res = res[["origin", "step", "timestamp", "y_true", "naive24"] + member_cols + ["forecast_base", "rule_flag", "forecast"]]
    path.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(path, index=False)
    print(f"{year}: {res['origin'].nunique()} forecast days, {(time.time() - t0) / 60:.1f} min -> {path}")
    return res


def compare_with_saved(res, path):
    """Does the backtest reproduce a saved one (Step 10 files of part 3: columns base, flagged, final)?
    Returns the largest differences of the base forecast and the final forecast, and whether the flags agree."""
    saved = pd.read_csv(path, parse_dates=["origin", "timestamp"])
    m = saved.merge(res, on=["origin", "step"], how="inner")
    return {"compared rows": len(m), "saved rows": len(saved),
            "max |base - saved base|": float((m["forecast_base"] - m["base"]).abs().max()),
            "max |final - saved final|": float((m["forecast"] - m["final"]).abs().max()),
            "flags equal": bool((m["rule_flag"].astype(bool) == m["flagged"].astype(bool)).all())}


def market_stats(y, years, low_price=100.0, months=None):
    """How the market looks in every year: price level and spread, near-zero hours, the cap, the daily shape,
    and how far "yesterday" is from today (the MAE of naive 24 on all hours). months = only these months (1-12)."""
    rows = {}
    for yr in years:
        s = y.loc[str(yr)] if months is None else y.loc[str(yr)][y.loc[str(yr)].index.month.isin(months)]
        if s.empty:
            continue
        day = s.groupby(s.index.normalize())
        hour = s.groupby(s.index.hour).mean()
        yesterday = y.reindex(s.index - pd.Timedelta(hours=24)).to_numpy()
        rows[yr] = {"hours": len(s), "mean price": s.mean(), "median": s.median(), "std": s.std(),
                    "CV, %": 100 * s.std() / s.mean(), "95 % quantile": s.quantile(0.95), "max": s.max(),
                    f"hours < {low_price:g}, %": 100 * (s < low_price).mean(),
                    "hours at the year's max, %": 100 * (s >= s.max() - 1e-9).mean(),
                    "mean daily range (max - min)": (day.max() - day.min()).mean(),
                    "midday 10-15 h / evening 18-21 h": hour.loc[10:15].mean() / hour.loc[18:21].mean(),
                    "|today - yesterday| (naive 24 MAE)": np.nanmean(np.abs(s.to_numpy() - yesterday)),
                    "naive 24 MAE, % of mean price": 100 * np.nanmean(np.abs(s.to_numpy() - yesterday)) / s.mean()}
    return pd.DataFrame(rows)


def _months_mask(res, months):
    return pd.Series(True, index=res.index) if months is None else res["timestamp"].dt.month.isin(months)


def skill_table(results, horizons=None, months=None):
    """For every year and horizon: MAE of naive 24, of the final model without and with the rule, and how much
    better the final model is than naive 24 (%). results = {year: backtest table}; months = only these months."""
    horizons = horizons or HORIZON_HOURS
    rows = []
    for yr, res in results.items():
        r = res[_months_mask(res, months)]
        for hn, h in horizons.items():
            d = r[r["step"] <= h]
            mae = {c: (d[c] - d["y_true"]).abs().mean() for c in ("naive24", "forecast_base", "forecast")}
            rows.append({"year": yr, "horizon": hn, "mean price": d["y_true"].mean(),
                         "naive 24 MAE": mae["naive24"], "final model MAE (no rule)": mae["forecast_base"],
                         "final MAE (+ rule)": mae["forecast"],
                         "gain vs naive 24, % (no rule)": 100 * (1 - mae["forecast_base"] / mae["naive24"]),
                         "gain vs naive 24, % (+ rule)": 100 * (1 - mae["forecast"] / mae["naive24"]),
                         "final nMAE, %": 100 * mae["forecast"] / d["y_true"].mean()})
    return pd.DataFrame(rows).set_index(["year", "horizon"])


def member_skill(results, cfg, horizons=None, months=None):
    """Every model of the ensemble separately and the ensemble itself, for every year and horizon.
    Returns two tables (rows = year, horizon; columns = models): the MAE and the gain over naive 24 (%).
    Columns: naive 24, the other members, the ensemble without the rule and the ensemble with the rule (= final)."""
    horizons = horizons or HORIZON_HOURS
    cols = {"naive24": "Naive 24", **{c: member_title(c, s) for c, s in cfg["members"].items() if c != "naive24"},
            "forecast_base": f"Ensemble ({cfg['combine']})", "forecast": f"Ensemble + rule /{cfg['divisor']}"}
    mae, gain = {}, {}
    for yr, res in results.items():
        r = res[_months_mask(res, months)]
        for hn, h in horizons.items():
            d = r[r["step"] <= h]
            m = {name: (d[c] - d["y_true"]).abs().mean() for c, name in cols.items()}
            mae[(yr, hn)] = m
            gain[(yr, hn)] = {name: 100 * (1 - v / m["Naive 24"]) for name, v in m.items()}
    idx = lambda t: t.rename_axis(["year", "horizon"])
    return idx(pd.DataFrame(mae).T), idx(pd.DataFrame(gain).T)

def monthly_skill(results, low_price=100.0, h=24):
    """Month by month (forecasts up to `h` hours ahead): mean price, share of near-zero hours, MAE of naive 24 and
    of the final model, and the gain over naive 24 (%)."""
    rows = []
    for yr, res in results.items():
        d = res[res["step"] <= h].assign(month=lambda t: t["timestamp"].dt.to_period("M"))
        for month, g in d.groupby("month"):
            n, f = (g["naive24"] - g["y_true"]).abs().mean(), (g["forecast"] - g["y_true"]).abs().mean()
            rows.append({"month": month.to_timestamp(), "mean price": g["y_true"].mean(),
                         f"hours < {low_price:g}, %": 100 * (g["y_true"] < low_price).mean(),
                         "naive 24 MAE": n, "final MAE": f, "gain vs naive 24, %": 100 * (1 - f / n),
                         "flagged hours": int(g["rule_flag"].sum())})
    return pd.DataFrame(rows).set_index("month")


def hourly_skill(results, h=24, months=None):
    """Gain of the final model over naive 24 (%) by hour of the day, one column per year."""
    out = {}
    for yr, res in results.items():
        d = res[_months_mask(res, months) & (res["step"] <= h)]
        g = d.assign(hour=d["timestamp"].dt.hour, en=(d["naive24"] - d["y_true"]).abs(),
                     ef=(d["forecast"] - d["y_true"]).abs()).groupby("hour")[["en", "ef"]].mean()
        out[yr] = 100 * (1 - g["ef"] / g["en"])
    return pd.DataFrame(out)


def to_forecast_table(res, model_name, h=24, col="forecast"):
    """The forecasts in column `col` up to `h` hours ahead in the layout of weekly_plots / monthly_hourly_quality."""
    d = res[res["step"] <= h][["origin", "step", "timestamp", "y_true", col]].rename(columns={col: "y_pred"})
    return d.assign(model=model_name)


def next_day_forecast(y, cfg, horizon=24, folder="forecasts"):
    """Forecast after the last day in the data: the models are trained on ALL complete days (the LSTM from scratch,
    then fine-tuned, as at the start of a backtest year) and forecast `horizon` hours from 00:00 of the next day.
    Returns the forecast table (step, final forecast, ensemble, rule flag, members) and saves it as a csv."""
    y = complete_days(y).asfreq("h")
    t0 = time.time()
    models = train_models(y, cfg)
    assert horizon <= cfg["h_max"]
    origin = y.index[-1] + pd.Timedelta(hours=1)                                   # 00:00 of the next day
    ext = y.reindex(pd.date_range(y.index[0], origin + pd.Timedelta(hours=cfg["h_max"] - 1), freq="h"))   # future = NaN
    ft = build_feature_table(ext, pd.DatetimeIndex([origin]), cfg["h_max"], cfg["n_day_lags"], cfg["n_week_lags"])
    assert not ft[models["features"]].isna().any().any(), "gaps in the history before the origin"
    members = member_forecasts(models, ft, ext)
    prev = y.reindex(members.index - pd.Timedelta(hours=24)).to_numpy()
    fc = final_forecast(members, ft["step"], prev, cfg["combine"], True, cfg["low_price"], cfg["divisor"]).iloc[:horizon]
    Path(folder).mkdir(parents=True, exist_ok=True)
    path = Path(folder) / f"forecast_{origin:%Y%m%d}.csv"
    fc.to_csv(path)
    print(f"trained on data until {y.index[-1]} ({(time.time() - t0) / 60:.1f} min) -> forecast "
          f"{origin:%Y-%m-%d %H:%M} .. {fc.index[-1]:%Y-%m-%d %H:%M} saved to {path}")
    return fc


# ====================================================================================================
# Switch to naive 24 after a bad period (4_2026_testing.ipynb)
# ====================================================================================================

def daily_errors(results, h=24):
    """1-day MAE of the final forecast and of naive 24 for every forecast day of all years (one table, in time order)."""
    d = pd.concat(results.values())
    d = d[d["step"] <= h]
    return d.assign(ef=(d["forecast"] - d["y_true"]).abs(), en=(d["naive24"] - d["y_true"]).abs()) \
            .groupby("origin")[["ef", "en"]].mean().sort_index()


def apply_switch(results, n_days=28, margin=0.0, h=24):
    """The backtests with the switch: column naive_switch (per row) and forecast_switch = naive 24 on switched days
    for the first `h` hours (no previous-day rule on naive 24, it does not help there), otherwise the final forecast.
    Rule: over the previous `n_days` forecast days (all known at 00:00, the years are joined so January sees December),
    the 1-day MAE of the final forecast was higher than that of naive 24 by more than `margin` (0.05 = 5 %)."""
    roll = daily_errors(results, h).rolling(n_days, min_periods=n_days).mean().shift(1)   # only days before the origin
    sw = roll["ef"] > roll["en"] * (1 + margin)
    out = {}
    for yr, res in results.items():
        r = res.copy()
        r["naive_switch"] = r["origin"].map(sw).fillna(False).astype(bool) & (r["step"] <= h)
        r["forecast_switch"] = np.where(r["naive_switch"], r["naive24"], r["forecast"])
        out[yr] = r
    return out


def switch_grid(results, n_list=(7, 14, 28), margins=(0.0, 0.05), h=24, months=None):
    """1-day gain over naive 24 (%) of the final model with the switch, for every window and margin, per year,
    and the share of switched days. The first row is the final model without the switch."""
    rows = []
    for n, m in [(None, None)] + [(n, m) for n in n_list for m in margins]:
        res = results if n is None else apply_switch(results, n, m, h)
        col = "forecast" if n is None else "forecast_switch"
        row = {"window, days": "no switch" if n is None else n, "margin, %": "" if n is None else round(100 * m)}
        for yr, r in res.items():
            d = r[_months_mask(r, months) & (r["step"] <= h)]
            row[f"{yr} gain, %"] = 100 * (1 - (d[col] - d["y_true"]).abs().mean() / (d["naive24"] - d["y_true"]).abs().mean())
            row[f"{yr} naive days, %"] = 0.0 if n is None else 100 * d.groupby("origin")["naive_switch"].any().mean()
        rows.append(row)
    return pd.DataFrame(rows).set_index(["window, days", "margin, %"])


def switch_now(results, n_days=28, margin=0.0, h=24):
    """Is the switch on for the day after the last backtest day? (uses the last `n_days` forecast days)"""
    e = daily_errors(results, h).tail(n_days)
    return bool(len(e) == n_days and e["ef"].mean() > e["en"].mean() * (1 + margin))


def apply_hours_naive(results, hours=(19, 20, 21, 22, 23), h=24):
    """Naive 24 instead of the final forecast at the given hours of the day, in the first `h` hours of every forecast.
    The final forecast before this change is kept in column forecast_model; column hours_naive marks the changed rows.
    Returns new tables with the changed `forecast`, so every other function (skill tables, switch) works on them."""
    out = {}
    for yr, res in results.items():
        r = res.copy()
        r["forecast_model"] = r["forecast"]
        r["hours_naive"] = (r["step"] <= h) & r["timestamp"].dt.hour.isin(list(hours))
        r["forecast"] = np.where(r["hours_naive"], r["naive24"], r["forecast"])
        out[yr] = r
    return out

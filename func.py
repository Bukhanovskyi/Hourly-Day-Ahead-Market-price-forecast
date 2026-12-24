"""Functions and classes of the DAM price forecast project (hourly DAM price forecast, Ukraine).
The notebooks 1_data_and_eda, 2_models_validation, 3_tuning_and_test and 4_2026_testing import them with `from func import *`.
Every function gets its data as parameters; none of them reads variables of a notebook."""
from __future__ import annotations          # annotations are not evaluated at run time (types can be named before they are defined)

import warnings
warnings.filterwarnings("ignore")

import calendar, copy, json, logging, re, time
from collections.abc import Callable, Hashable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeAlias

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from numpy.lib.stride_tricks import sliding_window_view
from tqdm import tqdm
try:
    from IPython.display import display
except ImportError:                      # outside Jupyter
    display = print                      # type: ignore[assignment]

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
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.inspection import permutation_importance
from xgboost import XGBRegressor

import torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

if TYPE_CHECKING:                            # only for the type hints, not imported at run time
    from darts.models.forecasting.forecasting_model import ForecastingModel
    from statsmodels.tsa.seasonal import DecomposeResult

# ---- type aliases used in the hints ----
TimeLike: TypeAlias = str | pd.Timestamp                          # a date / time: "2025-01-01" or pd.Timestamp
Spec: TypeAlias = dict[str, Any]                                  # settings of one model (e.g. the LSTM spec, a member of final_config.json)
Config: TypeAlias = dict[str, Any]                                # the frozen final method (final_config.json)
Models: TypeAlias = dict[str, Any]                                # fitted members + settings, returned by train_models
Results: TypeAlias = dict[int, pd.DataFrame]                      # year -> backtest table of the final method
MemberData: TypeAlias = dict[str, tuple[pd.DataFrame, pd.Series]] # horizon -> (forecasts of the members, actual prices), from member_matrix
Regressor: TypeAlias = Any                                        # a model with fit / predict (scikit-learn pipeline, XGBRegressor, ...)
OriginMask: TypeAlias = Callable[[pd.Index], np.ndarray]          # origins -> True / False (which forecasts to use)

# columns of the feature table (Step 6) that are not model inputs
NON_FEATURES: tuple[str, ...] = ("origin", "target_ts", "level", "y_true", "y_ratio")


# ====================================================================================================
# Step 1
# ====================================================================================================

# ====================================================================================================
# Step 2 — Exploratory analysis: trend, seasonality, decomposition
# ====================================================================================================

def zoom(dec: DecomposeResult, title: str, start: TimeLike | None = None, end: TimeLike | None = None) -> None:
    """The 4 parts of a decomposition for a short window (default: the first 3 weeks).

    Args:
        dec: Result of statsmodels seasonal_decompose.
        title: Title of the figure.
        start: First time shown; None = the first hour of the series.
        end: Last time shown; None = start + 21 days.
    Returns:
        None (shows the figure).
    Example:
        dec_add = seasonal_decompose(y_eda, model="additive", period=24)
        zoom(dec_add, "Additive decomposition, period = 24 (3 weeks zoom)", "2024-03-04", "2024-03-24")
    """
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

def stationarity_report(s: pd.Series, name: str, maxlag: int = 48, alpha: float = 0.05) -> dict[str, Any]:
    """ADF (H0: unit root) and KPSS (H0: stationary) for one series.

    Args:
        s: The series to test (NaN values are dropped).
        name: Name of the series in the report.
        maxlag: Largest lag of the ADF test (the lag is then chosen by AIC).
        alpha: Significance level of both tests.
    Returns:
        One report row: series, ADF p, KPSS p and the verdict (stationary / non-stationary / mixed).
    Example:
        stationarity_report(y_eda, "raw price")
        # -> {"series": "raw price", "ADF p": ..., "KPSS p (capped 0.01-0.1)": 0.01, "verdict": ...}
    """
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


def acf_pacf(s: pd.Series, title: str, lags: int = 24 * 8, period: int = 24) -> None:
    """ACF and PACF side by side; a red line at every multiple of `period`.

    Args:
        s: The series (NaN values are dropped).
        title: Text added to the titles of both plots.
        lags: Number of lags shown.
        period: Distance between the red lines (24 = daily).
    Returns:
        None (shows the figure).
    Example:
        acf_pacf(np.log(y_eda), "log price (8 days)", lags=24 * 8, period=24)
    """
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
    start: pd.Timestamp                              # first forecast origin (00:00); a string like "2024-01-01" is converted in __post_init__
    horizons: dict[str, int]                         # name -> hours ahead
    stride: int = 24                                 # hours between two forecast origins
    out_dir: Path | str = Path("predictions")        # where files are written
    pred_store: dict[tuple[str, str, str], pd.DataFrame] = field(default_factory=dict)   # (stage, model, horizon) -> forecasts table
    results: list[dict[str, Any]] = field(default_factory=list)                          # one metrics row per (stage, model, horizon)
    ft: pd.DataFrame | None = None                   # feature table of Step 6 (filled by add_features)
    features: list[str] | None = None                # its feature columns
    last_fit: dict[str, tuple[Regressor, pd.DataFrame]] = field(default_factory=dict)    # last fitted ML model (+ its test rows) per name
    ensembles: dict[str, tuple[list[str], str]] = field(default_factory=dict)            # ensemble name -> (members, "mean" / "median")

    def __post_init__(self) -> None:
        """Convert `start` and `out_dir` and make the Darts copy of the series (Setup.series).

        Returns:
            None.
        Example:
            VAL = Setup(y=y_tv, start="2024-01-01", horizons={"1 day": 24, "3 days": 72, "7 days": 168})
            # __post_init__ runs here: VAL.start is now pd.Timestamp("2024-01-01")
        """
        self.start = pd.Timestamp(self.start)
        self.out_dir = Path(self.out_dir)
        self.series = TimeSeries.from_series(self.y, freq="h")      # the same data for the Darts models

    @property
    def end(self) -> pd.Timestamp:
        """The last known hour of the series.

        Returns:
            Timestamp of the last hour of setup.y.
        Example:
            VAL.end          # -> Timestamp("2024-12-31 23:00:00")
        """
        return self.y.index[-1]

    @property
    def h_max(self) -> int:
        """The longest horizon of the setup, in hours.

        Returns:
            The largest value of setup.horizons.
        Example:
            VAL.h_max        # -> 168
        """
        return max(self.horizons.values())

    @property
    def origins(self) -> pd.DatetimeIndex:
        """All forecast origins from `start` to the last day, every `stride` hours.

        Returns:
            DatetimeIndex of the origins (some are dropped later for long horizons).
        Example:
            VAL.origins      # -> DatetimeIndex(["2024-01-01", "2024-01-02", ...])
        """
        return pd.date_range(self.start, self.end.normalize(), freq=f"{self.stride}h")


def add_model(models: dict[str, dict[str, Any]], name: str, run: Callable[[Setup, str], None], spec: Spec | None = None,
              setup: Setup | None = None, stage: str = "before_tuning") -> str:
    """Remember how a model is made: run(setup, stage) computes its backtest. The test year (Step 9) calls the same
    function, so validation and test use exactly the same models.

    Args:
        models: The model registry {name: {"run": ..., "spec": ...}}; changed in place.
        name: Name of the model.
        run: Function run(setup, stage) that computes and registers the backtest of the model.
        spec: Settings of the model for the final forecast (None = the model cannot be used there).
        setup: If given, the backtest is run at once on this setup.
        stage: Backtest stage the results belong to ("before_tuning", "tuning", "after_tuning", "test").
    Returns:
        The name of the model.
    Example:
        add_model(MODELS, "Naive seasonal 24",
                  lambda s, st: backtest_darts(s, NaiveSeasonal(K=24), "Naive seasonal 24", st),
                  spec={"kind": "naive"}, setup=VAL)
    """
    models[name] = {"run": run, "spec": spec}
    if setup is not None:
        run(setup, stage)
    return name


def matrix_to_table(y: pd.Series, origin_pos: np.ndarray, pred: np.ndarray) -> pd.DataFrame:
    """Forecasts as a matrix (one row per origin, one column per lead hour) -> the same as a long table.

    Args:
        y: Regular hourly price series (pandas Series with a DatetimeIndex).
        origin_pos: Positions of the origins in y (all forecast hours must lie inside y).
        pred: Forecasts, shape (number of origins, hours ahead).
    Returns:
        Table with origin, step, timestamp, y_true, y_pred (one row per origin and lead hour).
    Example:
        pos = VAL.y.index.get_indexer(VAL.origins[:10])           # 10 origins
        table = matrix_to_table(VAL.y, pos, np.zeros((10, 24)))   # -> 240 rows
    """
    origin_pos = np.asarray(origin_pos); n_o, h = pred.shape
    pos = (origin_pos[:, None] + np.arange(h)[None, :]).ravel()
    return pd.DataFrame({"origin": np.repeat(y.index[origin_pos], h),
                         "step": np.tile(np.arange(1, h + 1), n_o),
                         "timestamp": y.index[pos],
                         "y_true": y.to_numpy(float)[pos],
                         "y_pred": np.asarray(pred, float).ravel()})


def register(setup: Setup, name: str, forecasts: pd.DataFrame | list[TimeSeries], hname: str, stage: str = "before_tuning") -> None:
    """Store the forecasts of one model for one horizon and compute its metrics (MAE, RMSE, sMAPE, nMAE).

    Args:
        setup: The backtest setup (data, first origin, horizons, stores for forecasts and metrics).
        name: Name of the model.
        forecasts: A list of Darts forecasts or a ready table with origin, step, timestamp, y_true, y_pred.
        hname: Name of the horizon ("1 day", "3 days", "7 days").
        stage: Backtest stage the results belong to ("before_tuning", "tuning", "after_tuning", "test").
    Returns:
        None (the forecasts go to setup.pred_store, the metrics to setup.results).
    Example:
        register(VAL, "My model", table, "1 day", "before_tuning")   # table: origin, step, timestamp, y_true, y_pred
    """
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


def results_table(setup: Setup, stage: str = "before_tuning", metric: str = "MAE", order: Sequence[str] | None = None) -> pd.DataFrame:
    """Table of one metric: rows = models, columns = horizons.

    Args:
        setup: The backtest setup (data, first origin, horizons, stores for forecasts and metrics).
        stage: Backtest stage the results belong to ("before_tuning", "tuning", "after_tuning", "test").
        metric: "MAE", "RMSE", "sMAPE" or "nMAE %".
        order: Models to show, in this order; None = all models.
    Returns:
        DataFrame with the metric for every model and horizon.
    Example:
        results_table(VAL, "before_tuning", "MAE", order=["Naive seasonal 24", "Ridge (lag features)"])
    """
    r = pd.DataFrame(setup.results)
    r = r[r["stage"] == stage].drop_duplicates(["model", "horizon"], keep="last")
    t = r.pivot(index="model", columns="horizon", values=metric)[list(setup.horizons)]
    return t if order is None else t.loc[order]


def show_results(setup: Setup, stage: str = "before_tuning",
                 metrics: Sequence[str] = ("MAE", "RMSE", "sMAPE", "nMAE %")) -> pd.DataFrame:
    """Show a table for each metric: the best model first (by its best MAE), the best value of each column in green.

    Args:
        setup: The backtest setup (data, first origin, horizons, stores for forecasts and metrics).
        stage: Backtest stage the results belong to ("before_tuning", "tuning", "after_tuning", "test").
        metrics: The metrics to show, one table each.
    Returns:
        The MAE table in the shown order (used later for charts).
    Example:
        mae = show_results(VAL, "before_tuning", metrics=("MAE", "nMAE %"))
    """
    titles = {"MAE": "MAE", "RMSE": "RMSE", "sMAPE": "sMAPE, %", "nMAE %": "nMAE, % of the mean price"}
    mae = results_table(setup, stage, "MAE"); order = mae.min(axis=1).sort_values().index
    for m in metrics:
        nd = 0 if m in ("MAE", "RMSE") else 1                        # prices without decimals, percentages with one
        print(titles.get(m, m))
        display(results_table(setup, stage, m, order).round(nd).style.highlight_min(color="lightgreen", axis=0).format(f"{{:.{nd}f}}"))
    return mae.loc[order]


def backtest_darts(setup: Setup, model: ForecastingModel, name: str, stage: str = "before_tuning", retrain: bool = True,
                   **kwargs: Any) -> None:
    """Rolling-origin backtest of a Darts model for all horizons of the setup.

    Args:
        setup: The backtest setup (data, first origin, horizons, stores for forecasts and metrics).
        model: A Darts forecasting model (e.g. NaiveSeasonal(K=24)).
        name: Name of the model in the results.
        stage: Backtest stage the results belong to ("before_tuning", "tuning", "after_tuning", "test").
        retrain: Refit the model at every origin (passed to historical_forecasts).
        kwargs: Other arguments of Darts historical_forecasts.
    Returns:
        None (the forecasts are registered in the setup).
    Example:
        backtest_darts(VAL, NaiveSeasonal(K=24), "Naive seasonal 24", "before_tuning")
    """
    for hname, h in setup.horizons.items():
        fc = model.historical_forecasts(setup.series, start=setup.start, forecast_horizon=h, stride=setup.stride,
                                        retrain=retrain, last_points_only=False, verbose=False, **kwargs)
        register(setup, name, fc, hname, stage)
    print(f"done: {name}")


def seasonal_mean_backtest(setup: Setup, name: str, period: int, n: int, stage: str = "before_tuning", stat: str = "mean") -> None:
    """Custom baseline: forecast = mean (or median) of the same hour over the previous `n` seasons
    (period=24 -> previous days, period=168 -> same weekday in previous weeks). Only values known at the
    forecast origin are used. Vectorised: no loop over origins.

    Args:
        setup: The backtest setup (data, first origin, horizons, stores for forecasts and metrics).
        name: Name of the model in the results.
        period: Length of a season in hours (24 or 168).
        n: Number of previous seasons used.
        stage: Backtest stage the results belong to ("before_tuning", "tuning", "after_tuning", "test").
        stat: "mean" or "median".
    Returns:
        None (the forecasts are registered in the setup).
    Example:
        seasonal_mean_backtest(VAL, "Mean of last 7 days (same hour)", period=24, n=7, stage="before_tuning", stat="mean")
    """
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


def plot_lead_time(setup: Setup, names: Sequence[str], hname: str = "7 days", stage: str = "before_tuning", title: str | None = None,
                   bold: Sequence[str] = (), dashed: Sequence[str] = (), smooth: int = 6) -> None:
    """MAE as a function of the lead hour (smoothed over `smooth` hours), one line per model.

    Args:
        setup: The backtest setup (data, first origin, horizons, stores for forecasts and metrics).
        names: Models to draw.
        hname: Horizon whose forecasts are used.
        stage: Backtest stage the results belong to ("before_tuning", "tuning", "after_tuning", "test").
        title: Title of the plot; None = a default title.
        bold: Models drawn with a thick line.
        dashed: Models drawn with a thick dashed line.
        smooth: Width of the rolling mean, in hours.
    Returns:
        None (shows the figure).
    Example:
        plot_lead_time(VAL, ["Naive seasonal 24", BEST], hname="7 days", bold=[BEST],
                       title="MAE vs lead time, 7-day forecasts")
    """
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

def register_matrix(setup: Setup, name: str, origins: Sequence[pd.Timestamp] | pd.DatetimeIndex | np.ndarray,
                    pred: np.ndarray | list[np.ndarray], stage: str) -> None:
    """Forecasts of all origins as a matrix (rows = origins, columns = the longest horizon) -> register every horizon.

    Args:
        setup: The backtest setup (data, first origin, horizons, stores for forecasts and metrics).
        name: Name of the model.
        origins: Forecast origins, one per row of `pred`.
        pred: Forecasts, shape (number of origins, setup.h_max).
        stage: Backtest stage the results belong to ("before_tuning", "tuning", "after_tuning", "test").
    Returns:
        None (every horizon is registered in the setup).
    Example:
        register_matrix(VAL, "My model", VAL.origins, np.zeros((len(VAL.origins), VAL.h_max)), "before_tuning")
    """
    pos0 = setup.y.index.get_indexer(pd.DatetimeIndex(origins)); P = np.asarray(pred, float)
    for hn, h in setup.horizons.items():
        keep = pos0 + h <= len(setup.y)                            # = keep_origin
        register(setup, name, matrix_to_table(setup.y, pos0[keep], P[keep, :h]), hn, stage)


def backtest_local(setup: Setup, make_model: Callable[[], ForecastingModel], name: str, window_days: int = 56,
                   stage: str = "before_tuning") -> None:
    """Refit a local model on the last `window_days` before every origin and forecast the longest horizon;
    shorter horizons are its first hours.

    Args:
        setup: The backtest setup (data, first origin, horizons, stores for forecasts and metrics).
        make_model: Function without arguments that returns a new, unfitted Darts model.
        name: Name of the model in the results.
        window_days: Length of the training window, in days.
        stage: Backtest stage the results belong to ("before_tuning", "tuning", "after_tuning", "test").
    Returns:
        None (the forecasts are registered in the setup).
    Example:
        backtest_local(VAL, lambda: Theta(seasonality_period=24), "Theta (24)", window_days=56)
    """
    preds = []
    for origin in tqdm(setup.origins, desc=name):
        train = setup.series.slice(origin - pd.Timedelta(days=window_days), origin - pd.Timedelta(hours=1))
        model = make_model()
        model.fit(train)
        preds.append(np.clip(model.predict(setup.h_max).values().ravel(), 0, None))      # price can't be negative
    register_matrix(setup, name, setup.origins, preds, stage)
    print(f"done: {name}")


def backtest_sarimax(setup: Setup, name: str, order: tuple[int, int, int], seasonal_order: tuple[int, int, int, int],
                     use_exog: bool = False, window_days: int = 28, refit_every: int = 7, stage: str = "before_tuning") -> None:
    """SARIMA(X) on the log price of the last `window_days`; parameters re-estimated every `refit_every` origins,
    in between only the state is updated with the newest data.

    Args:
        setup: The backtest setup (data, first origin, horizons, stores for forecasts and metrics).
        name: Name of the model in the results.
        order: (p, d, q) of the model.
        seasonal_order: (P, D, Q, s) of the model.
        use_exog: Add a weekend dummy as an exogenous variable (SARIMAX).
        window_days: Length of the training window, in days.
        refit_every: Re-estimate the parameters every this many origins.
        stage: Backtest stage the results belong to ("before_tuning", "tuning", "after_tuning", "test").
    Returns:
        None (the forecasts are registered in the setup).
    Example:
        backtest_sarimax(VAL, "SARIMA (1,1,1)(0,1,1)[24] log", (1, 1, 1), (0, 1, 1, 24), use_exog=False,
                         window_days=28, refit_every=7)
    """
    fitted: Any = None                                              # SARIMAX results, set at the first origin
    preds, h = [], setup.h_max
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

def min_history(n_day_lags: int = 14, n_week_lags: int = 3, level_hours: int = 168) -> int:
    """Hours of history needed before the first origin.

    Args:
        n_day_lags: Number of daily lags (same hour, previous days).
        n_week_lags: Number of weekly lags (same hour and weekday).
        level_hours: Hours used for the price level (the mean of the last week).
    Returns:
        The number of hours.
    Example:
        min_history(n_day_lags=14, n_week_lags=3)     # -> 504 hours (21 days)
    """
    return max(24 * n_day_lags, 168 * n_week_lags, level_hours)


def build_feature_table(y: pd.Series, origins: Sequence[pd.Timestamp] | pd.DatetimeIndex, h: int = 168,
                        n_day_lags: int = 14, n_week_lags: int = 3) -> pd.DataFrame:
    """One row per (origin, lead step) with lag and calendar features. Uses only values strictly before the
    origin (the part of y after the origin may be NaN; it is only used for the target y_true).
    All lags are divided by the price level (mean of the last 168 hours).

    Args:
        y: Regular hourly price series (pandas Series with a DatetimeIndex).
        origins: Forecast origins (00:00).
        h: Hours ahead (at most 168).
        n_day_lags: Number of daily lags.
        n_week_lags: Number of weekly lags.
    Returns:
        Feature table with the features, step, origin, target_ts, level, y_true and y_ratio (= y_true / level).
    Example:
        ft = build_feature_table(y, pd.date_range("2024-01-01", "2024-01-31", freq="D"), h=168, n_day_lags=14, n_week_lags=3)
        # -> 31 origins x 168 steps = 5 208 rows
    """
    assert h <= 168, "week lag 1 would be after the origin for h > 168"
    vals, idx, n = y.to_numpy(float), y.index, len(y)
    p0 = idx.get_indexer(pd.DatetimeIndex(origins))                    # position of each origin in the series
    assert (p0 >= min_history(n_day_lags, n_week_lags)).all(), "not enough history before the first origin"
    k = np.arange(h)
    Pos = p0[:, None] + k[None, :]                                      # position of every target hour
    m: np.ndarray = k // 24 + 1                                         # days back to the nearest *known* same hour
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


def feature_names(ft: pd.DataFrame, non_features: Sequence[str] = NON_FEATURES) -> list[str]:
    """The model inputs: all columns of the feature table except `non_features`.

    Args:
        ft: Feature table from build_feature_table.
        non_features: Columns that are not inputs.
    Returns:
        List of feature column names.
    Example:
        feats = feature_names(ft)      # -> ["d1", ..., "d14", "w1", "w2", "w3", "d_mean7", ..., "hour", "dow", ...]
    """
    return [c for c in ft.columns if c not in non_features]


def add_features(setup: Setup, n_day_lags: int = 14, n_week_lags: int = 3) -> Setup:
    """Build the feature table for every day of setup.y (from the first day with enough history) and store it in the setup.

    Args:
        setup: The backtest setup (data, first origin, horizons, stores for forecasts and metrics).
        n_day_lags: Number of daily lags.
        n_week_lags: Number of weekly lags.
    Returns:
        The same setup with setup.ft and setup.features filled.
    Example:
        add_features(VAL, n_day_lags=14, n_week_lags=3)     # fills VAL.ft and VAL.features
    """
    first = setup.y.index[min_history(n_day_lags, n_week_lags)].ceil("D")
    origins = pd.date_range(first, setup.end.normalize(), freq="D")
    setup.ft = build_feature_table(setup.y, origins, setup.h_max, n_day_lags, n_week_lags)
    setup.features = feature_names(setup.ft)
    return setup


def backtest_ml(setup: Setup, make_model: Callable[[list[str]], Regressor], name: str, stage: str = "before_tuning",
                halflife_days: float | None = None, weight_param: str = "sample_weight") -> None:
    """Walk-forward backtest of an ML model on the feature table of the setup (add_features first).
    The model is refitted on the 1st of every month on all rows whose target is already known.

    Args:
        setup: The backtest setup (data, first origin, horizons, stores for forecasts and metrics).
        make_model: Function make_model(features) that returns a new, unfitted model.
        name: Name of the model in the results.
        stage: Backtest stage the results belong to ("before_tuning", "tuning", "after_tuning", "test").
        halflife_days: Optional recency weights: rows this many days old count half; None = equal weights.
        weight_param: Name of the sample-weight argument of model.fit (e.g. "ridge__sample_weight" for a
            pipeline).
    Returns:
        None (the forecasts are registered in the setup).
    Example:
        backtest_ml(VAL, lambda feats: make_ridge(feats, alpha=1.0), "Ridge (lag features)", "before_tuning",
                    halflife_days=180, weight_param="ridge__sample_weight")
    """
    assert setup.ft is not None and setup.features is not None, "run add_features(setup) first"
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


def make_ridge(features: list[str], alpha: float = 1.0, cat: Sequence[str] = ("hour", "dow")) -> Pipeline:
    """Ridge on the features: one-hot for the categorical ones, scaling for the others.

    Args:
        features: Feature column names.
        alpha: Ridge penalty.
        cat: Categorical features (one-hot encoded).
    Returns:
        Unfitted scikit-learn pipeline.
    Example:
        model = make_ridge(VAL.features, alpha=1.0, cat=("hour", "dow"))
    """
    cat = [c for c in cat if c in features]
    num = [c for c in features if c not in cat]
    pre = ColumnTransformer([("onehot", OneHotEncoder(handle_unknown="ignore"), cat),
                             ("scale",  StandardScaler(), num)])
    return make_pipeline(pre, Ridge(alpha=alpha))


def make_histgb(features: list[str], loss: str = "squared_error",
                cat: Sequence[str] = ("hour", "dow")) -> HistGradientBoostingRegressor:
    """HistGradientBoosting; the columns in `cat` are treated as categories.

    Args:
        features: Feature column names.
        loss: Loss of the model ("squared_error", "absolute_error", ...).
        cat: Categorical features.
    Returns:
        Unfitted HistGradientBoostingRegressor.
    Example:
        model = make_histgb(VAL.features, loss="absolute_error")
    """
    return HistGradientBoostingRegressor(loss=loss, categorical_features=[features.index(c) for c in cat if c in features],
                                         random_state=0)


def make_xgb(objective: str, base: dict[str, Any], **params: Any) -> Callable[..., XGBRegressor]:
    """A model factory for backtest_ml: settings = `base`, changed by `params` (used by the tuning).
    XGBoost does not need the feature names, so the `features` argument of the factory is not used.

    Args:
        objective: XGBoost objective (e.g. "reg:absoluteerror").
        base: Base settings of the model.
        params: Settings that replace the base ones.
    Returns:
        Function features -> unfitted XGBRegressor.
    Example:
        factory = make_xgb("reg:absoluteerror", XGB_BASE, max_depth=4)
        backtest_ml(VAL, factory, "XGBoost absolute error (lag features)")
    """
    settings = {**base, **params}
    return lambda features=None: XGBRegressor(objective=objective, **settings, tree_method="hist", n_jobs=-1, random_state=0)


# ====================================================================================================
# Step 7 — Neural networks
# ====================================================================================================

def lstm_windows(y: pd.Series, origins: np.ndarray, lookback: int = 168, hmax: int = 168,
                 n_mean: int = 7) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Network inputs for forecasts made at the positions `origins` of the hourly series y.
    A forecast made at position p knows only y[:p]; its targets are y[p : p+hmax] (NaN where unknown).
    All prices are divided by `level` (mean of the last `lookback` hours), so the network never sees the
    absolute price level.

    Args:
        y: Regular hourly price series (pandas Series with a DatetimeIndex).
        origins: Positions of the forecast origins in y.
        lookback: Hours of history the network reads.
        hmax: Hours ahead.
        n_mean: Days in the baseline "mean of the last days".
    Returns:
        x (history + hour / weekday signals), ctx (hour and weekday of the origin), base (baseline), tgt (targets) and
        level, all scaled by the level.
    Example:
        pos = np.arange(1000, 1010)                       # positions of 10 origins in y
        x, ctx, base, tgt, level = lstm_windows(y, pos, lookback=168, hmax=168)   # x: (10, 168, 5)
    """
    vals, idx, n = y.to_numpy(float), y.index, len(y)
    origins = np.asarray(origins)                                                        # positions in y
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
    ctx: np.ndarray = np.zeros((len(origins), 31), dtype="float32")                                  # when the forecast is made: hour + weekday
    ctx[rows, hour[origins]] = 1
    ctx[rows, 24 + dow[origins]] = 1
    k = np.arange(hmax); m: np.ndarray = k // 24 + 1                                               # days back to the nearest known same hour
    pos = origins[:, None] + k[None, :]
    base = np.mean([vals[pos - 24 * (m[None, :] + j)] for j in range(n_mean)], axis=0) / level   # "mean of last 7 days"
    tgt = np.where(pos < n, vals[np.minimum(pos, n - 1)], np.nan) / level
    return x, ctx, base.astype("float32"), tgt.astype("float32"), level.astype("float32")


class DirectLSTM(nn.Module):
    def __init__(self, hidden: int = 64, hmax: int = 168, n_inputs: int = 5, n_ctx: int = 31) -> None:
        """LSTM over the history + a dense head that adds a correction to the baseline for every lead hour.

        Args:
            hidden: Size of the LSTM state.
            hmax: Hours ahead (outputs).
            n_inputs: Inputs per history hour.
            n_ctx: Size of the context vector (24 hours + 7 weekdays).
        Returns:
            None.
        Example:
            model = DirectLSTM(hidden=64, hmax=168, n_inputs=5, n_ctx=31)
        """
        super().__init__()
        self.lstm = nn.LSTM(input_size=n_inputs, hidden_size=hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + n_ctx, 128), nn.ReLU(), nn.Linear(128, hmax))
    def forward(self, x: torch.Tensor, ctx: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
        """Forecast for a batch: baseline + learned correction.

        Args:
            x: History, shape (batch, lookback, n_inputs).
            ctx: Context, shape (batch, n_ctx).
            base: Baseline, shape (batch, hmax).
        Returns:
            Forecasts scaled by the level, shape (batch, hmax).
        Example:
            x, ctx, base, tgt, level = (torch.from_numpy(a) for a in lstm_windows(y, pos))
            pred = model(x, ctx, base)        # calls forward; shape (len(pos), 168)
        """
        out, _ = self.lstm(x)                                                    # (batch, lookback, hidden)
        return base + self.head(torch.cat([out[:, -1, :], ctx], dim=1))          # baseline + learned correction


def lstm_train(model: DirectLSTM, y: pd.Series, train_origins: np.ndarray, val_origins: np.ndarray | None = None,
               epochs: int = 40, lr: float = 1e-3, patience: int = 6, batch: int = 128,
               lookback: int = 168, hmax: int = 168, verbose: bool = True) -> None:
    """Train the network with Adam on the MAE (in price units); optional early stopping on validation origins.

    Args:
        model: The DirectLSTM network.
        y: Regular hourly price series (pandas Series with a DatetimeIndex).
        train_origins: Positions of the training origins in y.
        val_origins: Positions of the validation origins; None = no early stopping.
        epochs: Maximum number of epochs.
        lr: Learning rate.
        patience: Epochs without improvement before stopping.
        batch: Batch size.
        lookback: Hours of history.
        hmax: Hours ahead.
        verbose: Print the losses of every epoch.
    Returns:
        None (the model is trained in place; with early stopping the best weights are kept).
    Example:
        lstm_train(model, y, train_origins=np.arange(504, 8000, 24), val_origins=np.arange(8000, 8500, 24),
                   epochs=40, lr=1e-3, patience=6, batch=128)
    """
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


def lstm_predict(model: DirectLSTM, y: pd.Series, origins: np.ndarray, lookback: int = 168,
                 hmax: int = 168) -> tuple[np.ndarray, np.ndarray]:
    """Forecasts of the network for the given origins.

    Args:
        model: The DirectLSTM network.
        y: Regular hourly price series (pandas Series with a DatetimeIndex).
        origins: Positions of the forecast origins in y.
        lookback: Hours of history.
        hmax: Hours ahead.
    Returns:
        Forecasts scaled by the level, shape (origins, hmax), and the level of every origin (multiply to get prices).
    Example:
        pr, level = lstm_predict(model, y, np.arange(8784, 8808, 24))
        prices = pr * level               # back to UAH/MWh
    """
    x, ctx, base, tgt, level = lstm_windows(y, origins, lookback, hmax)
    model.eval()
    with torch.no_grad(): pr = model(torch.from_numpy(x), torch.from_numpy(ctx), torch.from_numpy(base)).numpy()
    return pr, level


def lstm_full_fit(y: pd.Series, end: TimeLike, spec: Spec, verbose: bool = True) -> DirectLSTM:
    """New network trained on the data before `end`; early stopping on the last `stop_months` months before `end`
    (their targets never reach `end`). The seed is fixed here, so the result does not depend on what ran before.

    Args:
        y: Regular hourly price series (pandas Series with a DatetimeIndex).
        end: First hour that must not be used.
        spec: LSTM settings (seed, hidden, lookback, hmax, epochs, lr, batch, patience, stride_train,
            min_origin, stop_months, ft_epochs, ft_lr, refit).
        verbose: Print the losses.
    Returns:
        The trained network.
    Example:
        model = lstm_full_fit(y, "2024-01-01", LSTM_SPEC, verbose=False)
    """
    torch.manual_seed(spec["seed"]); np.random.seed(spec["seed"])
    idx, end = y.index, pd.Timestamp(end)
    p_end, p_stop = idx.searchsorted(end), idx.searchsorted(end - pd.DateOffset(months=spec["stop_months"]))
    model = DirectLSTM(spec["hidden"], spec["hmax"])
    lstm_train(model, y, np.arange(spec["min_origin"], p_stop - spec["hmax"] + 1, spec["stride_train"]),
               val_origins=np.arange(p_stop, p_end - spec["hmax"] + 1, 24), epochs=spec["epochs"], lr=spec["lr"],
               patience=spec["patience"], batch=spec["batch"], lookback=spec["lookback"], hmax=spec["hmax"], verbose=verbose)
    return model


def refit_dates(start: TimeLike, end: TimeLike, every: str = "month") -> pd.DatetimeIndex:
    """Dates of the LSTM refits from the month of `start` to `end`: the 1st of every month;
    every="2 weeks" adds the 15th, every="1 week" adds the 8th, 15th and 22nd.

    Args:
        start: First date (its month is the first one).
        end: Last date.
        every: "month", "2 weeks" or "1 week".
    Returns:
        DatetimeIndex of the refit dates.
    Example:
        refit_dates("2025-01-01", "2025-03-31", every="2 weeks")
        # -> DatetimeIndex(["2025-01-01", "2025-01-15", "2025-02-01", "2025-02-15", "2025-03-01", "2025-03-15"])
    """
    t0, t1 = pd.Timestamp(start), pd.Timestamp(end).normalize()
    ms = pd.date_range(t0.replace(day=1).normalize(), t1, freq="MS")
    days = [0] + {"month": [], "2 weeks": [14], "1 week": [7, 14, 21]}[every]
    dates = pd.DatetimeIndex(sorted(m + pd.Timedelta(days=d) for m in ms for d in days))
    return dates[dates <= t1]


def lstm_finetune(model: DirectLSTM, y: pd.Series, end: TimeLike, spec: Spec) -> DirectLSTM:
    """A few more epochs on everything known before `end` (the refit). Seed fixed per refit date
    (on the 1st of a month the same seed as before, so the monthly refit gives the same result).

    Args:
        model: The DirectLSTM network.
        y: Regular hourly price series (pandas Series with a DatetimeIndex).
        end: Refit date: only targets before it are used.
        spec: LSTM settings (seed, hidden, lookback, hmax, epochs, lr, batch, patience, stride_train,
            min_origin, stop_months, ft_epochs, ft_lr, refit).
    Returns:
        The same network, fine-tuned.
    Example:
        model = lstm_finetune(model, y, "2025-02-01", LSTM_SPEC)
    """
    t = pd.Timestamp(end)
    torch.manual_seed(spec["seed"] + 12 * t.year + t.month + (0 if t.day == 1 else 500 + t.day))
    lstm_train(model, y, np.arange(spec["min_origin"], y.index.searchsorted(t) - spec["hmax"] + 1, spec["stride_train"]),
               epochs=spec["ft_epochs"], lr=spec["ft_lr"], batch=spec["batch"], lookback=spec["lookback"], hmax=spec["hmax"],
               verbose=False)
    return model


def backtest_lstm(setup: Setup, spec: Spec, stage: str = "before_tuning",
                  names: tuple[str | None, str] = ("LSTM direct (no refit)", "LSTM direct (monthly refit)"),
                  verbose: bool = True) -> None:
    """Walk-forward backtest of the LSTM: one fit on the data before setup.start, then (a) the same weights for the
    whole period (skipped when names[0] is None) and (b) fine-tuning on the refit dates.

    Args:
        setup: The backtest setup (data, first origin, horizons, stores for forecasts and metrics).
        spec: LSTM settings (seed, hidden, lookback, hmax, epochs, lr, batch, patience, stride_train,
            min_origin, stop_months, ft_epochs, ft_lr, refit).
        stage: Backtest stage the results belong to ("before_tuning", "tuning", "after_tuning", "test").
        names: Result names of (a) without refit and (b) with refit; names[0] = None skips (a).
        verbose: Print the losses of the first fit.
    Returns:
        None (the forecasts are registered in the setup).
    Example:
        backtest_lstm(VAL, LSTM_SPEC, "before_tuning", names=(None, "LSTM direct (monthly refit)"), verbose=False)
    """
    y, idx = setup.y, setup.y.index
    all_o = np.arange(idx.searchsorted(setup.start), len(y), setup.stride)      # forecast origins (00:00)
    model = lstm_full_fit(y, setup.start, spec, verbose)
    def to_table(o: np.ndarray, pr: np.ndarray, lv: np.ndarray, h: int) -> pd.DataFrame: # back to prices; only origins whose whole horizon is known
        """Back from scaled forecasts to prices, only origins whose whole horizon is known.

        Args:
            o: Positions of the origins.
            pr: Scaled forecasts.
            lv: Levels of the origins.
            h: Hours ahead.
        Returns:
            Long forecasts table (see matrix_to_table).
        Example:
            table = to_table(o_all, pr_all, lv_all, 24)     # inside backtest_lstm, 1-day horizon
        """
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


def mae_by_hour(setup: Setup, name: str, hname: str = "1 day", stage: str = "before_tuning") -> pd.Series:
    """MAE of one model by hour of the day.

    Args:
        setup: The backtest setup (data, first origin, horizons, stores for forecasts and metrics).
        name: Name of the model.
        hname: Horizon.
        stage: Backtest stage the results belong to ("before_tuning", "tuning", "after_tuning", "test").
    Returns:
        Series: hour (0 - 23) -> MAE.
    Example:
        mae_by_hour(VAL, "Naive seasonal 24", "1 day", "before_tuning")     # -> Series of 24 values
    """
    d = setup.pred_store[(stage, name, hname)]
    return (d["y_pred"] - d["y_true"]).abs().groupby(d["timestamp"].dt.hour).mean()


def member_label(m: str) -> str:
    """Short label of a model for the name of an ensemble.

    Args:
        m: Full name of the model.
    Returns:
        The short label.
    Example:
        member_label("Mean of last 7 days (same hour)")     # -> "7-day mean"
    """
    if m.startswith("Naive seasonal"): return "naive " + m.split()[-1]
    r = re.match(r"(Mean|Median) of last (\d+) days", m)
    if r: return f"{r.group(2)}-day {r.group(1).lower()}"
    for key in ("Ridge", "XGBoost", "MLP", "LSTM", "HistGB"):
        if m.startswith(key): return key
    return m


def ens_name(members: Sequence[str], how: str = "mean", tuned: bool = False) -> str:
    """Name of an ensemble that lists all members, e.g. 'Ensemble: mean of 3 (naive 24 + XGBoost + LSTM)'.

    Args:
        members: Names of the member models.
        how: "mean" or "median".
        tuned: Add "(tuned)" to the name.
    Returns:
        The name.
    Example:
        ens_name(["Naive seasonal 24", "XGBoost absolute error (lag features)", "LSTM direct (monthly refit)"], "median")
        # -> "Ensemble: median of 3 (naive 24 + XGBoost + LSTM)"
    """
    return f"Ensemble{' (tuned)' if tuned else ''}: {how} of {len(members)} ({' + '.join(member_label(m) for m in members)})"


def ensemble(setup: Setup, members: Sequence[str], new_name: str, stage: str = "before_tuning", how: str = "mean") -> None:
    """Combine already computed forecasts: plain average (how="mean") or median (how="median").
    The members are remembered in setup.ensembles, so the same ensemble can be rebuilt on the test year.

    Args:
        setup: The backtest setup (data, first origin, horizons, stores for forecasts and metrics).
        members: Names of the member models.
        new_name: Name of the ensemble.
        stage: Backtest stage the results belong to ("before_tuning", "tuning", "after_tuning", "test").
        how: "mean" or "median".
    Returns:
        None (the ensemble is registered in the setup).
    Example:
        ensemble(VAL, ["Naive seasonal 24", "XGBoost absolute error (lag features)", "LSTM direct (monthly refit)"],
                 "Ensemble: median of 3 (naive 24 + XGBoost + LSTM)", "before_tuning", how="median")
    """
    for hn in setup.horizons:
        base = setup.pred_store[(stage, members[0], hn)].copy()
        preds = pd.concat([setup.pred_store[(stage, m, hn)].set_index(["origin", "step"])["y_pred"] for m in members], axis=1)
        assert preds.notna().all().all(), "members have different sets of forecasts"
        base["y_pred"] = getattr(preds, how)(axis=1).reindex(pd.MultiIndex.from_frame(base[["origin", "step"]])).values
        register(setup, new_name, base, hn, stage)              # stores the forecasts and computes the metrics
    setup.ensembles[new_name] = (list(members), how)
    print("done:", new_name)


def member_matrix(setup: Setup, members: Sequence[str], stage: str = "before_tuning") -> MemberData:
    """One table per horizon: rows = (origin, step), columns = models; plus the actual values.

    Args:
        setup: The backtest setup (data, first origin, horizons, stores for forecasts and metrics).
        members: Names of the models.
        stage: Backtest stage the results belong to ("before_tuning", "tuning", "after_tuning", "test").
    Returns:
        {horizon: (forecasts table, actual prices)}.
    Example:
        DATA = member_matrix(VAL, POOL, "before_tuning")
        P, y_true = DATA["1 day"]
    """
    data = {}
    for hn in setup.horizons:
        P = pd.concat([setup.pred_store[(stage, m, hn)].set_index(["origin", "step"])["y_pred"] for m in members], axis=1, keys=members)
        y = setup.pred_store[(stage, members[0], hn)].set_index(["origin", "step"])["y_true"].reindex(P.index)
        data[hn] = (P, y)
    return data


def ens_mae(data: MemberData, members: Sequence[str], how: str = "mean", hname: str = "1 day",
            mask: OriginMask | None = None) -> float:
    """MAE of the ensemble of `members` at one horizon (optionally only for the origins selected by `mask`).

    Args:
        data: Output of member_matrix.
        members: Names of the members.
        how: "mean" or "median".
        hname: Horizon.
        mask: Function origins -> True / False; None = all origins.
    Returns:
        The MAE.
    Example:
        ens_mae(DATA, ["Naive seasonal 24", "LSTM direct (monthly refit)"], "median", "1 day",
                mask=lambda o: o.month <= 6)          # only forecasts made in January - June
    """
    P, y = data[hname]
    e = (getattr(P[list(members)], how)(axis=1) - y).abs()
    if mask is not None: e = e[mask(e.index.get_level_values("origin"))]
    return float(e.mean())


def rank_models(data: MemberData, pool: Iterable[str], hname: str = "1 day", mask: OriginMask | None = None) -> list[str]:
    """The models of the pool, best first (lowest MAE at `hname`).

    Args:
        data: Output of member_matrix.
        pool: Names of the models.
        hname: Horizon.
        mask: Function origins -> True / False; None = all origins.
    Returns:
        Names of the models, best first.
    Example:
        ranked = rank_models(DATA, POOL, "1 day")      # -> best model first
    """
    return sorted(pool, key=lambda m: ens_mae(data, [m], "mean", hname, mask))


def best_model(setup: Setup, names: Sequence[str], stage: str = "before_tuning", hname: str = "1 day") -> str:
    """The model with the lowest MAE at `hname` (day ahead) among `names`.

    Args:
        setup: The backtest setup (data, first origin, horizons, stores for forecasts and metrics).
        names: Candidate models.
        stage: Backtest stage the results belong to ("before_tuning", "tuning", "after_tuning", "test").
        hname: Horizon.
    Returns:
        Name of the best model.
    Example:
        BEST = best_model(VAL, CANDIDATES, "before_tuning", "1 day")
    """
    t = results_table(setup, stage, "MAE")
    return t.loc[[n for n in names if n in t.index], hname].idxmin()


def weekly_plots(d: pd.DataFrame, actual: pd.Series, horizon: str = "1 day", year: int | None = None, title: str = "",
                 label: str = "", pdf_file: str | Path | None = None, weeks_per_figure: int = 6, ncols: int = 2,
                 first_week: int = 1, last_week: int | None = None, show: bool = True) -> None:
    """Actual prices vs forecasts, one panel per calendar week (Monday - Sunday) of `year`.

    Args:
        d: Forecasts table (origin, step, timestamp, y_pred, optional model).
        actual: The hourly price series.
        horizon: "1 day": rolling day-ahead forecasts; otherwise the forecast made on Monday 00:00 for the
            whole week.
        year: Year shown; None = the year of the first forecast.
        title: Start of the figure titles.
        label: Text in brackets in the titles (and the model name if `d` has no model column).
        pdf_file: If given, all weeks are also saved to this PDF.
        weeks_per_figure: Weeks in one figure.
        ncols: Panels per row.
        first_week: First week shown.
        last_week: Last week shown; None = the last week of the year.
        show: Show the figures (False = only the PDF).
    Returns:
        None.
    Example:
        weekly_plots(FINAL_TEST["1 day"], y, "1 day", year=2025, title="2025 test", label="final model",
                     pdf_file="predictions/weekly_plots_2025.pdf", first_week=1, last_week=4)
    """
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

def pick_with_margin(table: pd.DataFrame, current: Hashable, score: str, margin: float) -> tuple[Hashable, pd.DataFrame]:
    """The variant with the lowest score, but only if it beats `current` by more than `margin`;
    otherwise `current` is kept (the 1 % rule).

    Args:
        table: Variants (index) with their scores.
        current: Index of the current variant.
        score: Column with the score (lower = better).
        margin: Required improvement (0.01 = 1 %).
    Returns:
        The chosen variant and the table with the gain of every variant vs `current`, %.
    Example:
        choice, table = pick_with_margin(t_xgb, "XGBoost (current)", "best model MAE", margin=0.01)
    """
    table = table.copy()
    table["gain vs current, %"] = 100 * (1 - table[score] / table.loc[current, score])
    best = table[score].idxmin()
    return (best if table.loc[best, "gain vs current, %"] > 100 * margin else current), table


def xgb_trial(params: dict[str, Any], data: dict[str, Any], max_trees: int = 600, early_stop: int = 30) -> dict[str, Any]:
    """One XGBoost fit with early stopping, scored by the 1-day MAE of the best model with this XGBoost inside.

    Args:
        params: XGBoost settings to try.
        data: fit / stop / score tables, features, the other members' forecasts, member names, the XGBoost
            slot and "how".
        max_trees: Maximum number of trees.
        early_stop: Stop after this many rounds without improvement.
    Returns:
        The settings, the number of trees, the MAE of XGBoost alone and the MAE of the best model.
    Example:
        xgb_trial({"learning_rate": 0.05, "max_depth": 5, "subsample": 0.8}, XGB_DATA, max_trees=600, early_stop=30)
        # -> {"learning_rate": 0.05, ..., "n_estimators": 212, "XGBoost alone MAE": ..., "best model MAE": ...}
    """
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


def clean_params(row: pd.Series | dict[str, Any]) -> dict[str, int | float]:
    """The settings of one trial as plain Python numbers (they are saved to final_config.json in Step 11).

    Args:
        row: One trial (row of the search table).
    Returns:
        {setting: int or float}.
    Example:
        clean_params(rs.iloc[0])     # -> {"learning_rate": 0.05, "max_depth": 5, ..., "n_estimators": 212}
    """
    keys = ["learning_rate", "max_depth", "min_child_weight", "subsample", "colsample_bytree", "gamma", "reg_alpha", "reg_lambda", "n_estimators"]
    return {k: int(row[k]) if k in ("max_depth", "n_estimators") else float(row[k]) for k in keys}


# ====================================================================================================
# Step 9 — Final test on 2025
# ====================================================================================================

def monthly_hourly_quality(forecasts: pd.DataFrame, title: str = "", show: bool = True,
                           metrics: Sequence[str] = ("MAE", "nMAE, %", "RMSE", "mean error", "sMAPE, %")
                           ) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Quality of a forecasts table by month x hour of the day (+ 'All' row / column).

    Args:
        forecasts: Table with timestamp, y_true, y_pred.
        title: Text shown with the tables.
        show: Show a coloured table for every metric.
        metrics: Metrics to compute.
    Returns:
        The long table and one wide table (month x hour) per metric.
    Example:
        long, tables = monthly_hourly_quality(FINAL_TEST["1 day"], "final model, 1 day ahead, 2025", show=True,
                                             metrics=("MAE", "nMAE, %", "mean error"))
        tables["MAE"]               # rows = month, columns = hour of day
    """
    def aggregate(d: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
        """Metrics for every group of `keys`; e = actual - forecast (> 0: the forecast was too low).

        Args:
            d: Forecasts table.
            keys: Columns to group by ([] = one group with all rows).
        Returns:
            One metrics row per group.
        Example:
            aggregate(d, ["Month", "Hour"])     # inside monthly_hourly_quality
        """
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

def mae_of(d: pd.DataFrame, col: str, mask: pd.Series | np.ndarray | None = None) -> float:
    """MAE of one forecast column.

    Args:
        d: Table with y_true and the forecast column.
        col: Forecast column.
        mask: Rows to use; None = all rows.
    Returns:
        The MAE.
    Example:
        mae_of(d, "base", mask=d["flagged"])     # MAE of the base forecast on the flagged hours
    """
    e = (d["y_true"] - d[col]).abs()
    return (e if mask is None else e[mask]).mean()


def swp_mae(d: pd.DataFrame, col: str) -> float:
    """MAE of the daily solar-weighted price (weights = sin of the sun elevation).

    Args:
        d: Table with timestamp, elev (sun elevation, degrees), y_true and the forecast column.
        col: Forecast column.
    Returns:
        The MAE over days.
    Example:
        swp_mae(d, "final")
    """
    w = np.clip(np.sin(np.radians(d["elev"].to_numpy())), 0, None); day = d["timestamp"].dt.normalize().to_numpy()
    def daily(v: np.ndarray) -> np.ndarray:
        """Solar-weighted mean of `v` for every day.

        Args:
            v: Hourly values.
        Returns:
            One value per day.
        Example:
            daily(d["y_true"].to_numpy())     # inside swp_mae
        """
        x = pd.DataFrame({"v": v * w, "w": w, "d": day}).groupby("d").sum(); return (x["v"] / x["w"]).to_numpy()
    a, f = daily(d["y_true"].to_numpy()), daily(d[col].to_numpy()); ok = ~np.isnan(a) & ~np.isnan(f)
    return np.abs(a - f)[ok].mean()


# ====================================================================================================
# The frozen final method: training and forecasts (used by 4_2026_testing.ipynb)
# ====================================================================================================

def to_hourly(path: str | Path, target: str = "DAM price", date_col: str = "Date", hour_col: str = "Start hour",
              verbose: bool = True) -> pd.Series:
    """Prices file (date column, start hour column, ..., target) -> regular hourly Series.
    Duplicated hours: the last row is kept. Missing hours (e.g. the summer-time change) are interpolated.

    Args:
        path: CSV file.
        target: Price column.
        date_col: Date column.
        hour_col: Start-hour column.
        verbose: Print a short report.
    Returns:
        Regular hourly price series.
    Example:
        y = to_hourly("prices.csv", target="DAM price", date_col="Date", hour_col="Start hour")
    """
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


def complete_days(y: pd.Series) -> pd.Series:
    """Cut an incomplete last day (the last hour must be 23:00).

    Args:
        y: Regular hourly price series (pandas Series with a DatetimeIndex).
    Returns:
        The series up to the last complete day.
    Example:
        y = complete_days(y)     # data until 10.12.2026 14:00 -> until 09.12.2026 23:00
    """
    return y if y.index[-1].hour == 23 else y[: y.index[-1].normalize() - pd.Timedelta(hours=1)]


def member_title(col: str, spec: Spec) -> str:
    """Readable name of a member for the tables.

    Args:
        col: Column name of the member.
        spec: Settings of the member (from final_config.json).
    Returns:
        The name.
    Example:
        member_title("lstm", cfg["members"]["lstm"])     # -> "LSTM"
    """
    if spec["kind"] == "naive":  return "Naive 24 (yesterday)"
    if spec["kind"] == "window": return f"{spec['stat'].capitalize()} of last {spec['n']} days"
    if spec["kind"] == "ridge":  return f"Ridge (alpha {spec['alpha']:g})" + (f", half-life {spec['halflife']}d" if spec.get("halflife") else "")
    return {"xgb": "XGBoost", "lstm": "LSTM"}.get(spec["kind"], col)


def train_models(y: pd.Series, cfg: Config, previous: Models | None = None, verbose: bool = False,
                 lstm_only: bool = False) -> Models:
    """Train the learned members on all history in y: Ridge / XGBoost from scratch; the LSTM is fine-tuned from
    `previous` (the models of the month before, as in the backtest) or, without it, trained from scratch and
    then fine-tuned.

    Args:
        y: Hourly price series; all of it is used for training.
        cfg: The frozen final method, as read by load_config (members, combine rule, rule /3 settings, ...).
        previous: Models of the previous refit; None = train the LSTM from scratch.
        verbose: Print the LSTM losses.
        lstm_only: With `previous`: fine-tune only the LSTM and keep the other members (refits between the
            1sts).
    Returns:
        {fitted: members, features, cfg, trained_until, n_rows, all_trained_until}.
    Example:
        models = train_models(y[: "2025-12-31 23:00"], cfg)          # first fit before 2026
        models = train_models(y[: "2026-01-31 23:00"], cfg, previous=models)   # monthly refit
    """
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


def member_forecasts(models: Models, ft: pd.DataFrame, y_ext: pd.Series) -> pd.DataFrame:
    """Forecasts of all members for the rows of a feature table (price units, clipped at 0 as in the backtest).

    Args:
        models: Output of train_models.
        ft: Feature table of the forecast origins.
        y_ext: The price series the table was built from (the LSTM reads its history from it).
    Returns:
        Table: timestamp -> one column per member.
    Example:
        members = member_forecasts(models, ft, ext)     # columns: naive24, xgb, lstm
    """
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


def final_forecast(members: pd.DataFrame, steps: Sequence[int] | pd.Series | np.ndarray, prev_price: np.ndarray,
                   combine: str = "median", low_rule: bool = True, low_price: float = 100.0,
                   divisor: float = 3) -> pd.DataFrame:
    """Combine the members, then apply the previous-day rule (only where the previous day is known: step <= 24).

    Args:
        members: Forecasts of the members (output of member_forecasts).
        steps: Lead hour of every row.
        prev_price: Price of the same hour the day before, for every row.
        combine: "median" or "mean".
        low_rule: Apply the rule /3.
        low_price: Prices below this value (UAH/MWh) count as near-zero.
        divisor: The forecast of a flagged hour is divided by this.
    Returns:
        Table with step, forecast, forecast_base, rule_flag and the members.
    Example:
        fc = final_forecast(members, ft["step"], prev, combine="median", low_rule=True, low_price=100.0, divisor=3)
    """
    out = pd.DataFrame({"step": np.asarray(steps), "forecast_base": getattr(members, combine)(axis=1).to_numpy()},
                       index=members.index)
    out = pd.concat([out, members], axis=1)
    out["rule_flag"] = ((out["step"].to_numpy() <= 24) & (np.asarray(prev_price) < low_price)) if low_rule else False
    out["forecast"] = np.where(out["rule_flag"], out["forecast_base"] / divisor, out["forecast_base"])
    return out[["step", "forecast", "forecast_base", "rule_flag"] + list(members.columns)]


def check_new_data(y: pd.Series, new_from: TimeLike = "2026-01-01", low_price: float = 100.0) -> None:
    """Quick sanity report of the hourly series, with a look at the part after `new_from`.

    Args:
        y: Regular hourly price series (pandas Series with a DatetimeIndex).
        new_from: Start of the new data.
        low_price: Prices below this value (UAH/MWh) count as near-zero.
    Returns:
        None (prints the report).
    Example:
        check_new_data(y, "2026-01-01", low_price=100.0)
    """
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


def load_config(path: str | Path = "final_config.json") -> Config:
    """The frozen settings of the final method saved by Step 11 of 3_tuning_and_test.ipynb.

    Args:
        path: The JSON file.
    Returns:
        The settings as a dict.
    Example:
        cfg = load_config("final_config.json")
    """
    return json.loads(Path(path).read_text())


# ====================================================================================================
# Test of a new year (4_2026_testing.ipynb)
# ====================================================================================================

HORIZON_HOURS: dict[str, int] = {"1 day": 24, "3 days": 72, "7 days": 168}


def year_backtest(y: pd.Series, cfg: Config, year: int, folder: str | Path = "predictions/yearly", rerun: bool = False,
                  verbose: bool = False) -> pd.DataFrame:
    """Walk-forward backtest of the frozen final method on one calendar year, with the protocol of the 2025 test:
    trained on the data before 1 January (the LSTM from scratch), refitted on the 1st of every month, a 168-hour
    forecast every day at 00:00. Saved to folder/final_<year>.csv.gz and loaded from there, unless new days of
    that year were added: then the year is computed again.

    Args:
        y: Hourly price series (only data up to the end of `year` are used).
        cfg: The frozen final method, as read by load_config (members, combine rule, rule /3 settings, ...).
        year: Calendar year.
        folder: Folder of the saved backtests.
        rerun: Compute again even if a saved file exists.
        verbose: Print every refit.
    Returns:
        Backtest table: origin, step, timestamp, y_true, naive24, the members, forecast_base, rule_flag, forecast.
    Example:
        res_2026 = year_backtest(y, cfg, 2026, folder="predictions/yearly", rerun=False, verbose=True)
    """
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


def compare_with_saved(res: pd.DataFrame, path: str | Path) -> dict[str, int | float | bool]:
    """Does the backtest reproduce a saved one (Step 10 files of part 3: columns base, flagged, final)?

    Args:
        res: Backtest table from year_backtest.
        path: Saved file of part 3.
    Returns:
        Compared rows, saved rows, largest differences of the base and final forecasts, and whether the flags agree.
    Example:
        compare_with_saved(res_2025, "predictions/final_model_2025.csv.gz")
        # -> {"compared rows": 60312, ..., "max |final - saved final|": 0.0, "flags equal": True}
    """
    saved = pd.read_csv(path, parse_dates=["origin", "timestamp"])
    m = saved.merge(res, on=["origin", "step"], how="inner")
    return {"compared rows": len(m), "saved rows": len(saved),
            "max |base - saved base|": float((m["forecast_base"] - m["base"]).abs().max()),
            "max |final - saved final|": float((m["forecast"] - m["final"]).abs().max()),
            "flags equal": bool((m["rule_flag"].astype(bool) == m["flagged"].astype(bool)).all())}


def market_stats(y: pd.Series, years: Iterable[int], low_price: float = 100.0,
                 months: Sequence[int] | None = None) -> pd.DataFrame:
    """How the market looks in every year: price level and spread, near-zero hours, the cap, the daily shape,
    and how far "yesterday" is from today (the MAE of naive 24 on all hours).

    Args:
        y: Regular hourly price series (pandas Series with a DatetimeIndex).
        years: Years to describe.
        low_price: Prices below this value (UAH/MWh) count as near-zero.
        months: Use only these calendar months (1 - 12); None = all months.
    Returns:
        Table: statistics (rows) x years (columns).
    Example:
        MARKET = market_stats(y, [2022, 2023, 2024, 2025, 2026], low_price=100.0, months=range(1, 12))
    """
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


def _months_mask(res: pd.DataFrame, months: Sequence[int] | None) -> pd.Series:
    """Rows of the backtest table that lie in `months`.

    Args:
        res: Backtest table.
        months: Use only these calendar months (1 - 12); None = all months.
    Returns:
        Boolean Series, one value per row.
    Example:
        res_2025[_months_mask(res_2025, [1, 2])]     # only January and February
    """
    return pd.Series(True, index=res.index) if months is None else res["timestamp"].dt.month.isin(months)


def skill_table(results: Results, horizons: dict[str, int] | None = None,
                months: Sequence[int] | None = None) -> pd.DataFrame:
    """For every year and horizon: MAE of naive 24 and of the final model without and with the rule, and the gain
    over naive 24 (%).

    Args:
        results: Backtest tables of the final method: {year: table with origin, step, timestamp, y_true,
            naive24, forecast, ...}.
        horizons: {name: hours}; None = 1, 3 and 7 days.
        months: Use only these calendar months (1 - 12); None = all months.
    Returns:
        Table with rows (year, horizon).
    Example:
        SKILL = skill_table({2025: res_2025, 2026: res_2026}, horizons={"1 day": 24}, months=range(1, 12))
    """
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


def member_skill(results: Results, cfg: Config, horizons: dict[str, int] | None = None,
                 months: Sequence[int] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every model of the ensemble separately and the ensemble itself, for every year and horizon.

    Args:
        results: Backtest tables of the final method: {year: table with origin, step, timestamp, y_true,
            naive24, forecast, ...}.
        cfg: The frozen final method, as read by load_config (members, combine rule, rule /3 settings, ...).
        horizons: {name: hours}; None = 1, 3 and 7 days.
        months: Use only these calendar months (1 - 12); None = all months.
    Returns:
        Two tables (rows = year, horizon; columns = models): the MAE and the gain over naive 24 (%).
    Example:
        MEM_MAE, MEM_GAIN = member_skill(RESULTS, cfg, months=range(1, 12))
    """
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

def monthly_skill(results: Results, low_price: float = 100.0, h: int = 24) -> pd.DataFrame:
    """Month by month: mean price, share of near-zero hours, MAE of naive 24 and of the final model, the gain
    over naive 24 (%) and the number of flagged hours.

    Args:
        results: Backtest tables of the final method: {year: table with origin, step, timestamp, y_true,
            naive24, forecast, ...}.
        low_price: Prices below this value (UAH/MWh) count as near-zero.
        h: Use only forecasts up to this many hours ahead (24 = the 1-day forecast).
    Returns:
        Table with one row per month.
    Example:
        MONTHLY = monthly_skill(RESULTS, low_price=100.0, h=24)
    """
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


def hourly_skill(results: Results, h: int = 24, months: Sequence[int] | None = None) -> pd.DataFrame:
    """Gain of the final model over naive 24 (%) by hour of the day, one column per year.

    Args:
        results: Backtest tables of the final method: {year: table with origin, step, timestamp, y_true,
            naive24, forecast, ...}.
        h: Use only forecasts up to this many hours ahead (24 = the 1-day forecast).
        months: Use only these calendar months (1 - 12); None = all months.
    Returns:
        Table: hour (rows) x years (columns).
    Example:
        HOURLY = hourly_skill(RESULTS, h=24, months=range(1, 12))
    """
    out = {}
    for yr, res in results.items():
        d = res[_months_mask(res, months) & (res["step"] <= h)]
        g = d.assign(hour=d["timestamp"].dt.hour, en=(d["naive24"] - d["y_true"]).abs(),
                     ef=(d["forecast"] - d["y_true"]).abs()).groupby("hour")[["en", "ef"]].mean()
        out[yr] = 100 * (1 - g["ef"] / g["en"])
    return pd.DataFrame(out)


def to_forecast_table(res: pd.DataFrame, model_name: str, h: int = 24, col: str = "forecast") -> pd.DataFrame:
    """The forecasts in column `col` up to `h` hours ahead in the layout of weekly_plots / monthly_hourly_quality.

    Args:
        res: Backtest table.
        model_name: Name written to the model column.
        h: Hours ahead.
        col: Forecast column to use.
    Returns:
        Table with origin, step, timestamp, y_true, y_pred, model.
    Example:
        final_new = to_forecast_table(RES_SW[2026], "final model + corrections", h=24, col="forecast_switch")
    """
    d = res[res["step"] <= h][["origin", "step", "timestamp", "y_true", col]].rename(columns={col: "y_pred"})
    return d.assign(model=model_name)


def next_day_forecast(y: pd.Series, cfg: Config, horizon: int = 24, folder: str | Path = "forecasts") -> pd.DataFrame:
    """Forecast after the last day in the data: the models are trained on ALL complete days and forecast
    `horizon` hours from 00:00 of the next day. The table is also saved as a csv.

    Args:
        y: Regular hourly price series (pandas Series with a DatetimeIndex).
        cfg: The frozen final method, as read by load_config (members, combine rule, rule /3 settings, ...).
        horizon: Hours ahead (at most cfg["h_max"]).
        folder: Folder of the csv file.
    Returns:
        Forecast table (step, final forecast, ensemble, rule flag, members).
    Example:
        NEXT = next_day_forecast(y, cfg, horizon=24, folder="forecasts")     # -> forecasts/forecast_20261201.csv
    """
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

def daily_errors(results: Results, h: int = 24) -> pd.DataFrame:
    """1-day MAE of the final forecast (ef) and of naive 24 (en) for every forecast day of all years, in time order.

    Args:
        results: Backtest tables of the final method: {year: table with origin, step, timestamp, y_true,
            naive24, forecast, ...}.
        h: Use only forecasts up to this many hours ahead (24 = the 1-day forecast).
    Returns:
        Table: origin -> ef, en.
    Example:
        daily_errors(RESULTS, h=24).tail(28)     # the last 4 weeks: daily MAE of the final model and naive 24
    """
    d = pd.concat(results.values())
    d = d[d["step"] <= h]
    return d.assign(ef=(d["forecast"] - d["y_true"]).abs(), en=(d["naive24"] - d["y_true"]).abs()) \
            .groupby("origin")[["ef", "en"]].mean().sort_index()


def apply_switch(results: Results, n_days: int = 28, margin: float = 0.0, h: int = 24) -> Results:
    """The backtests with the switch: on switched days the first `h` hours are forecast with naive 24.
    Rule: over the previous `n_days` forecast days (all known at 00:00; the years are joined so January sees
    December) the MAE of the final forecast was higher than that of naive 24 by more than `margin`.

    Args:
        results: Backtest tables of the final method: {year: table with origin, step, timestamp, y_true,
            naive24, forecast, ...}.
        n_days: Length of the window, in forecast days.
        margin: Required excess (0.05 = 5 %).
        h: Use only forecasts up to this many hours ahead (24 = the 1-day forecast).
    Returns:
        New tables with the columns naive_switch and forecast_switch.
    Example:
        RES_SW = apply_switch(RES_EV, n_days=28, margin=0.05, h=24)
    """
    roll = daily_errors(results, h).rolling(n_days, min_periods=n_days).mean().shift(1)   # only days before the origin
    sw = roll["ef"] > roll["en"] * (1 + margin)
    out = {}
    for yr, res in results.items():
        r = res.copy()
        r["naive_switch"] = r["origin"].map(sw).fillna(False).astype(bool) & (r["step"] <= h)
        r["forecast_switch"] = np.where(r["naive_switch"], r["naive24"], r["forecast"])
        out[yr] = r
    return out


def switch_grid(results: Results, n_list: Sequence[int] = (7, 14, 28), margins: Sequence[float] = (0.0, 0.05),
                h: int = 24, months: Sequence[int] | None = None) -> pd.DataFrame:
    """1-day gain over naive 24 (%) with the switch, for every window and margin, per year, and the share of
    switched days. The first row is the final model without the switch.

    Args:
        results: Backtest tables of the final method: {year: table with origin, step, timestamp, y_true,
            naive24, forecast, ...}.
        n_list: Windows to try, in days.
        margins: Margins to try.
        h: Use only forecasts up to this many hours ahead (24 = the 1-day forecast).
        months: Use only these calendar months (1 - 12); None = all months.
    Returns:
        Table with rows (window, margin).
    Example:
        GRID = switch_grid(RES_EV, n_list=(7, 14, 28), margins=(0.0, 0.05), h=24)
    """
    rows = []
    variants: list[tuple[int | None, float]] = [(None, 0.0)] + [(n, m) for n in n_list for m in margins]   # None = no switch
    for n, m in variants:
        res = results if n is None else apply_switch(results, n, m, h)
        col = "forecast" if n is None else "forecast_switch"
        row: dict[str, Any] = {"window, days": "no switch" if n is None else n, "margin, %": "" if n is None else round(100 * m)}
        for yr, r in res.items():
            d = r[_months_mask(r, months) & (r["step"] <= h)]
            row[f"{yr} gain, %"] = 100 * (1 - (d[col] - d["y_true"]).abs().mean() / (d["naive24"] - d["y_true"]).abs().mean())
            row[f"{yr} naive days, %"] = 0.0 if n is None else 100 * d.groupby("origin")["naive_switch"].any().mean()
        rows.append(row)
    return pd.DataFrame(rows).set_index(["window, days", "margin, %"])


def switch_now(results: Results, n_days: int = 28, margin: float = 0.0, h: int = 24) -> bool:
    """Is the switch on for the day after the last backtest day?

    Args:
        results: Backtest tables of the final method: {year: table with origin, step, timestamp, y_true,
            naive24, forecast, ...}.
        n_days: Length of the window, in forecast days.
        margin: Required excess (0.05 = 5 %).
        h: Use only forecasts up to this many hours ahead (24 = the 1-day forecast).
    Returns:
        True = forecast the next day with naive 24.
    Example:
        switch_now(RES_EV, n_days=28, margin=0.05)     # -> True / False for the next day
    """
    e = daily_errors(results, h).tail(n_days)
    return bool(len(e) == n_days and e["ef"].mean() > e["en"].mean() * (1 + margin))


def apply_hours_naive(results: Results, hours: Sequence[int] = (19, 20, 21, 22, 23), h: int = 24) -> Results:
    """Naive 24 instead of the final forecast at the given hours of the day, in the first `h` hours of every forecast.
    The forecast before this change is kept in column forecast_model; hours_naive marks the changed rows.

    Args:
        results: Backtest tables of the final method: {year: table with origin, step, timestamp, y_true,
            naive24, forecast, ...}.
        hours: Hours of the day (0 - 23) forecast with naive 24.
        h: Use only forecasts up to this many hours ahead (24 = the 1-day forecast).
    Returns:
        New tables with the changed `forecast`, so every other function (skill tables, switch) works on them.
    Example:
        RES_EV = apply_hours_naive(RESULTS, hours=(19, 20, 21, 22, 23), h=24)
    """
    out = {}
    for yr, res in results.items():
        r = res.copy()
        r["forecast_model"] = r["forecast"]
        r["hours_naive"] = (r["step"] <= h) & r["timestamp"].dt.hour.isin(list(hours))
        r["forecast"] = np.where(r["hours_naive"], r["naive24"], r["forecast"])
        out[yr] = r
    return out

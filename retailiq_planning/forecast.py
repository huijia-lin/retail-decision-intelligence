"""Forecast cumulative sales using information available before each review."""

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


REVIEW_DAYS = 7
METHODS = ("fixed_mean", "weekday_naive", "weekday_average", "ridge")
BUFFER_QUANTILE = .80
LOOKBACK = 28


def weekday_estimate(history, horizon, weeks):
    weekdays = history[-weeks * REVIEW_DAYS:].reshape(weeks, REVIEW_DAYS).mean(axis=0)
    return float(np.resize(weekdays, horizon).sum())


def features(history, horizon):
    recent = history[-LOOKBACK:]
    return [
        recent[-7:].mean(), recent[-14:].mean(), recent.mean(), recent.std(),
        weekday_estimate(recent, horizon, 4),
    ]


def predict(series, origin, horizon, fixed_mean):
    # Restrict the model and target window to the part of the series already observed.
    past = np.asarray(series[:origin], dtype=float)
    if len(past) < LOOKBACK + horizon:
        raise ValueError("Insufficient observed history for this protection window.")
    training_days = range(LOOKBACK, origin - horizon + 1)
    x = [features(past[:day], horizon) for day in training_days]
    y = [past[day:day + horizon].sum() for day in training_days]
    model = make_pipeline(StandardScaler(), Ridge(alpha=10)).fit(x, y)
    return {
        "fixed_mean": fixed_mean * horizon,
        "weekday_naive": weekday_estimate(past, horizon, 1),
        "weekday_average": weekday_estimate(past, horizon, 4),
        "ridge": max(0.0, float(model.predict([features(past, horizon)])[0])),
    }


def calibrate_buffers(series, split, horizon, first_origin):
    residuals = {method: [] for method in METHODS}
    for origin in range(first_origin, split - horizon + 1, REVIEW_DAYS):
        forecast = predict(series, origin, horizon, float(series[:origin].mean()))
        actual = float(series[origin:origin + horizon].sum())
        for method, value in forecast.items():
            residuals[method].append(actual - value)
    if not residuals["fixed_mean"]:
        raise ValueError("No fully observed calibration windows before holdout.")
    buffers = {
        method: max(0.0, float(np.quantile(errors, BUFFER_QUANTILE, method="higher")))
        for method, errors in residuals.items()
    }
    return buffers, len(residuals["fixed_mean"])

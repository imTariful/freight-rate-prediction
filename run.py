"""Backtest the estimator, refit, and populate both challenge files."""
from pathlib import Path

import numpy as np
import pandas as pd

from model import FreightModel

DATA = Path("data")


def read_loads(name):
    df = pd.read_csv(DATA / name, parse_dates=["date"])
    if df.load_id.isna().any() or not df.load_id.is_unique:
        raise ValueError(f"{name} must have unique nonmissing IDs")
    required = ["date", "pickup", "delivery", "distance", "equipment",
                "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
    if df[required].isna().any().any() or not df.distance.gt(0).all():
        raise ValueError(f"Check required load inputs in {name}")
    if "posted_rate" in df and not df.posted_rate.gt(0).all():
        raise ValueError("All training rates must be positive")
    return df


def metrics(truth, prediction):
    err = np.abs(truth.to_numpy() - prediction)
    return dict(mae=err.mean(), median_ae=np.median(err), rmse=np.sqrt(np.mean(err**2)),
                mape_pct=100*np.mean(err / truth), within_5_pct=100*np.mean(err / truth <= .05),
                p90_ae=np.quantile(err, .90))


def evaluate(train, test, period):
    # Baseline learns a separate median price per mile per equipment type.
    medians = (train.posted_rate / train.distance).groupby(train.equipment).median()
    baseline = test.distance * test.equipment.map(medians)
    forecast = FreightModel().fit(train).predict(test.drop(columns="posted_rate"))
    result = []
    for name, values in [("baseline", baseline.to_numpy()), ("model", forecast)]:
        result.append(dict(period=period, method=name, train=len(train), test=len(test),
                           **metrics(test.posted_rate, values)))
    return result


def backtest(history):
    rows = []
    for start in pd.to_datetime(["2025-05-01", "2025-07-01", "2025-09-01"]):
        train = history[history.date < start]
        test = history[(history.date >= start) &
                       (history.date < start + pd.DateOffset(months=2))]
        rows.extend(evaluate(train, test, start.strftime("%b") + "-" +
                             (start + pd.DateOffset(months=1)).strftime("%b")))

    # Stress test the last time window with roughly 1/16 of cities held out.
    held = sorted(set(train.pickup) | set(train.delivery))[::16]
    def touches_held(df):
        return df.pickup.isin(held) | df.delivery.isin(held)

    print("Withheld cities:", ", ".join(held))
    rows.extend(evaluate(train[~touches_held(train)], test[touches_held(test)], "New cities"))
    return pd.DataFrame(rows)


def audit(history, future):
    known = set(history.pickup) | set(history.delivery)
    novel = (set(future.pickup) | set(future.delivery)) - known
    print("New cities:", sorted(novel))
    print("Loads touching new cities:", (future.pickup.isin(novel) |
                                         future.delivery.isin(novel)).sum())
    for df in (history, future):
        print(df.date.min().date(), "through", df.date.max().date(), "rows", len(df),
              "negative weights", df.weight.lt(0).sum(), "missing weights",
              df.weight.isna().sum(), "missing indices", df.market_index.isna().sum())
        print("Monthly quote vs distance correlation:")
        print(df.quote_signal.groupby(df.date.dt.month).corr(df.distance).round(3))
    rpm = history.posted_rate / history.distance
    print("Rates outside $1.25 to $4 per mile:", (~rpm.between(1.25, 4)).sum())


def write_predictions(model, future):
    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    if (list(template) != ["load_id", "predicted_rate"] or
            not template.load_id.is_unique or set(template.load_id) != set(future.load_id)):
        raise ValueError("Prediction template does not match the validation IDs")
    predictions = pd.Series(model.predict(future), index=future.load_id)
    template["predicted_rate"] = template.load_id.map(predictions).round(2)
    path = DATA / "december_chart_inputs.csv"
    chart = pd.read_csv(path, parse_dates=["date"])
    chart["predicted_rate"] = model.predict(chart).round(2)
    for df in (template, chart):
        if not (np.isfinite(df.predicted_rate) & df.predicted_rate.gt(0)).all():
            raise ValueError("Invalid prediction")
    template.to_csv("validation_predictions.csv", index=False, float_format="%.2f")
    chart.to_csv(path, index=False, date_format="%Y-%m-%d", float_format="%.2f")


def main():
    history = read_loads("train_test.csv")
    future = read_loads("validation.csv")
    if history.date.max() >= future.date.min() or history.load_id.isin(future.load_id).any():
        raise ValueError("Expected disjoint IDs and a strictly later prediction window")
    audit(history, future)
    results = backtest(history)
    print(results.round(2).to_string(index=False))
    results.to_csv("backtest.csv", index=False, float_format="%.4f")
    model = FreightModel().fit(history)
    print("Market fallback:", model.market)
    write_predictions(model, future)


if __name__ == "__main__":
    main()

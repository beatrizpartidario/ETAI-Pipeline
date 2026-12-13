"""Week 12: Demonstrate future-safe validation using Beijing PM2.5 hourly data.
The COMPAS pipeline is not changed: its rows do not provide a suitable prediction-time sequence.
"""
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit, KFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

HORIZON = 7
THRESHOLD = 150
NUMERIC = ["pm25", "dewp", "temp", "pres", "wind", "rain"]
CATEGORICAL = ["wind_dir"]


def date_splits(dates, n_splits=5, gap_days=7):
    """Time-ordered folds with a calendar-day embargo, including irregular date sequences."""
    dates = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
    edges = np.array_split(np.sort(dates.unique()), n_splits + 1)
    for block in edges[1:]:
        if not len(block):
            continue
        start, end = block[0], block[-1]
        train = np.where(dates < start - pd.Timedelta(days=gap_days))[0]
        val = np.where((dates >= start) & (dates <= end))[0]
        if len(train) and len(val):
            yield train, val


def load_daily(path="data/beijing_pm25_hourly.csv"):
    hourly = pd.read_csv(path)
    hourly["date"] = pd.to_datetime(hourly[["year", "month", "day"]])
    by_day = hourly.groupby("date")
    df = by_day.agg(pm25=("pm2.5", "mean"), dewp=("DEWP", "mean"), temp=("TEMP", "mean"),
                    pres=("PRES", "mean"), wind=("Iws", "mean"), rain=("Ir", "sum"),
                    wind_dir=("cbwd", lambda s: s.mode().iat[0]))
    df.loc[by_day["pm2.5"].count() < 18, "pm25"] = np.nan
    future = pd.concat([df["pm25"].shift(-k) for k in range(1, HORIZON + 1)], axis=1)
    df["y"] = (future.max(axis=1) > THRESHOLD).astype(int)
    return df.iloc[:-HORIZON].copy()


def build_pipeline():
    prep = ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")),
                              ("scale", StandardScaler())]), NUMERIC),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)])
    return Pipeline([("prep", prep), ("model", LogisticRegression(max_iter=1000))])


def main():
    df = load_daily()
    X, y = df[NUMERIC + CATEGORICAL], df["y"]
    cv_modes = {
        "shuffled_kfold_leaky": KFold(n_splits=5, shuffle=True, random_state=0),
        "time_split_without_label_gap": TimeSeriesSplit(n_splits=5),
        "time_split_with_7_day_gap": TimeSeriesSplit(n_splits=5, gap=HORIZON),
        "calendar_date_split_with_gap": list(date_splits(df.index, gap_days=HORIZON)),
    }
    results = []
    for name, cv in cv_modes.items():
        scores = cross_val_score(build_pipeline(), X, y, scoring="roc_auc", cv=cv)
        results.append({"method": name, "mean_roc_auc": scores.mean(), "std_roc_auc": scores.std(ddof=1)})
    output = Path("results/week12_temporal_cv.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(output, index=False)
    print(pd.DataFrame(results).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"Saved {output}. Use time-ordered CV with a 7-day horizon gap for evaluation.")


if __name__ == "__main__":
    main()
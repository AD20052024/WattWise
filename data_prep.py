"""
Data loading, cleaning, feature engineering and scaling for the
UCI Appliances Energy Prediction dataset.

Target variable : `Appliances` (energy use in Wh per 10-minute interval)
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

TARGET = "Appliances"
# rv1 / rv2 are random noise columns deliberately added by the dataset authors
# (Candanedo et al., 2017) to test feature selection -> they carry no signal.
DROP_COLS = ["date", "rv1", "rv2"]


def load_data(path):
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    return df


def clean_data(df):
    """Handle data-quality issues: types, missing values, duplicates."""
    df = df.copy()
    num_cols = [c for c in df.columns if c != "date"]
    df[num_cols] = df[num_cols].apply(pd.to_numeric, errors="coerce")
    df = df.drop_duplicates()
    # numeric NaNs (none in the raw file, but kept for robustness) -> median
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())
    return df


def add_time_features(df):
    """Energy use is driven by occupant routine -> encode time of day cyclically.
    hour 23 and hour 0 are neighbours, so we map hour h -> (sin, cos) of 2*pi*h/24."""
    df = df.copy()
    hour = df["date"].dt.hour + df["date"].dt.minute / 60.0
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    dow = df["date"].dt.dayofweek
    df["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    df["is_weekend"] = (dow >= 5).astype(float)
    return df


def transform_target(y):
    """Target is heavily right-skewed (median 60 Wh, max 1080 Wh) -> log1p."""
    return np.log1p(y)


def inverse_target(y_log):
    return np.expm1(y_log)


def split_and_scale(df, test_size=0.15, val_size=0.15, seed=42):
    """70/15/15 split. Scaler is fit on TRAIN ONLY to avoid data leakage."""
    df = df.copy()
    y = transform_target(df[TARGET].values.astype("float32"))
    X = df.drop(columns=[TARGET] + [c for c in DROP_COLS if c in df.columns])
    feature_names = list(X.columns)
    X = X.values.astype("float32")

    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=val_size / (1 - test_size), random_state=seed)

    scaler = StandardScaler().fit(X_train)          # z = (x - mu_train) / sigma_train
    X_train, X_val, X_test = (scaler.transform(a).astype("float32")
                              for a in (X_train, X_val, X_test))
    return dict(X_train=X_train, X_val=X_val, X_test=X_test,
                y_train=y_train.reshape(-1, 1), y_val=y_val.reshape(-1, 1),
                y_test=y_test.reshape(-1, 1), scaler=scaler,
                feature_names=feature_names)


def prepare(path, seed=42):
    df = add_time_features(clean_data(load_data(path)))
    return split_and_scale(df, seed=seed)

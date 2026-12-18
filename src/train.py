"""Train congestion models (regression for the index, classification for the level)."""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                             mean_absolute_error, r2_score)

from .config import (CLF_MODEL_FILE, DATA_FILE, LEVELS, METRICS_FILE, MODEL_DIR,
                     RANDOM_SEED, REG_MODEL_FILE)
from .features import CATEGORICAL, build_features


def main():
    if not DATA_FILE.exists():
        raise SystemExit("Dataset missing. Run: python -m src.generate_data")
    df = pd.read_csv(DATA_FILE, parse_dates=["timestamp"])
    X = build_features(df)
    y_reg, y_clf = df["congestion_index"], df["congestion_level"]

    # Time-based split: train on the past, test on the final 60 days (no leakage)
    cutoff = df["timestamp"].max() - pd.Timedelta(days=60)
    train, test = (df["timestamp"] <= cutoff), (df["timestamp"] > cutoff)

    reg = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, random_state=RANDOM_SEED,
                                        categorical_features=CATEGORICAL)
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=RANDOM_SEED,
                                         categorical_features=CATEGORICAL)
    reg.fit(X[train], y_reg[train])
    clf.fit(X[train], y_clf[train])

    pred_r, pred_c = reg.predict(X[test]), clf.predict(X[test])
    metrics = {
        "train_rows": int(train.sum()), "test_rows": int(test.sum()),
        "test_period_start": str(df.loc[test, "timestamp"].min()),
        "regression_MAE": round(float(mean_absolute_error(y_reg[test], pred_r)), 4),
        "regression_R2": round(float(r2_score(y_reg[test], pred_r)), 4),
        "classification_accuracy": round(float(accuracy_score(y_clf[test], pred_c)), 4),
        "classification_macro_F1": round(float(f1_score(y_clf[test], pred_c, average="macro")), 4),
    }
    # Baseline: average congestion for each (junction, dow, hour) from the training period
    base = df[train].groupby(["junction", df["timestamp"].dt.dayofweek, df["timestamp"].dt.hour])[
        "congestion_index"].mean()
    keys = list(zip(df.loc[test, "junction"], df.loc[test, "timestamp"].dt.dayofweek,
                    df.loc[test, "timestamp"].dt.hour))
    base_pred = np.array([base.get(k, y_reg[train].mean()) for k in keys])
    metrics["baseline_MAE_historical_average"] = round(float(mean_absolute_error(y_reg[test], base_pred)), 4)

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(reg, REG_MODEL_FILE)
    joblib.dump(clf, CLF_MODEL_FILE)
    METRICS_FILE.write_text(json.dumps(metrics, indent=2))

    print(json.dumps(metrics, indent=2))
    print(classification_report(y_clf[test], pred_c, target_names=list(LEVELS.values()), zero_division=0))


if __name__ == "__main__":
    main()

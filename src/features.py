"""Feature engineering shared by training and prediction."""
import numpy as np
import pandas as pd

from .config import FESTIVALS, JUNCTIONS, NEPAL_WEEKEND_DAY

JUNCTION_NAMES = list(JUNCTIONS.keys())
FEATURES = ["junction", "hour", "hour_sin", "hour_cos", "dow", "month", "is_weekend",
            "is_festival", "is_morning_peak", "is_evening_peak", "rain_mm", "lanes",
            "free_flow_speed", "peak_weight", "is_monsoon"]
CATEGORICAL = ["junction"]


def is_festival_date(ts) -> int:
    d = pd.Timestamp(ts).normalize()
    return int(any(pd.Timestamp(a) <= d <= pd.Timestamp(b) for a, b in FESTIVALS))


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """df needs: timestamp, junction, rain_mm, is_festival. Static junction info is added here."""
    x = pd.DataFrame(index=df.index)
    ts = pd.to_datetime(df["timestamp"])
    x["junction"] = pd.Categorical(df["junction"], categories=JUNCTION_NAMES)
    x["hour"] = ts.dt.hour
    x["hour_sin"] = np.sin(2 * np.pi * x["hour"] / 24)
    x["hour_cos"] = np.cos(2 * np.pi * x["hour"] / 24)
    x["dow"] = ts.dt.dayofweek
    x["month"] = ts.dt.month
    x["is_weekend"] = (x["dow"] == NEPAL_WEEKEND_DAY).astype(int)
    x["is_festival"] = df["is_festival"].astype(int)
    x["is_morning_peak"] = x["hour"].between(8, 10).astype(int)
    x["is_evening_peak"] = x["hour"].between(16, 19).astype(int)
    x["rain_mm"] = df["rain_mm"].astype(float)
    x["lanes"] = df["junction"].map(lambda j: JUNCTIONS[j][2])
    x["free_flow_speed"] = df["junction"].map(lambda j: JUNCTIONS[j][3])
    x["peak_weight"] = df["junction"].map(lambda j: JUNCTIONS[j][5])
    x["is_monsoon"] = x["month"].isin([6, 7, 8, 9]).astype(int)
    return x[FEATURES]

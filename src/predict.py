"""Predict congestion for any date/time.

CLI examples:
  python -m src.predict --datetime "2026-01-05 09:00"
  python -m src.predict --datetime "2026-01-05 17:30" --junction Koteshwor --rain 8
  python -m src.predict --datetime "2026-01-05 00:00" --junction Baneshwor --day-plan
"""
import argparse
from functools import lru_cache

import joblib
import pandas as pd

from .config import CLF_MODEL_FILE, JUNCTIONS, LEVELS, REG_MODEL_FILE
from .features import build_features, is_festival_date


@lru_cache(maxsize=1)
def load_models():
    if not REG_MODEL_FILE.exists():
        raise FileNotFoundError("Models not found. Run: python -m src.train")
    return joblib.load(REG_MODEL_FILE), joblib.load(CLF_MODEL_FILE)


def predict(timestamps, junctions=None, rain_mm=0.0, festival=None) -> pd.DataFrame:
    """Predict for every (timestamp x junction) combination."""
    reg, clf = load_models()
    junctions = junctions or list(JUNCTIONS)
    rows = []
    for ts in pd.to_datetime(list(timestamps)):
        fest = is_festival_date(ts) if festival is None else int(festival)
        for j in junctions:
            rows.append({"timestamp": ts, "junction": j, "rain_mm": rain_mm, "is_festival": fest})
    df = pd.DataFrame(rows)
    X = build_features(df)
    df["congestion_index"] = reg.predict(X).clip(0, 1).round(3)
    df["level"] = clf.predict(X)
    df["level_name"] = df["level"].map(LEVELS)
    df["est_speed_kmh"] = (df["junction"].map(lambda j: JUNCTIONS[j][3]) * (1 - df["congestion_index"])).round(1)
    df["lat"] = df["junction"].map(lambda j: JUNCTIONS[j][0])
    df["lon"] = df["junction"].map(lambda j: JUNCTIONS[j][1])
    df["area"] = df["junction"].map(lambda j: JUNCTIONS[j][4])
    return df


def best_time_to_travel(junction, date, rain_mm=0.0, from_hour=6, to_hour=21):
    day = pd.Timestamp(date).normalize()
    hours = [day + pd.Timedelta(hours=h) for h in range(from_hour, to_hour + 1)]
    return predict(hours, [junction], rain_mm).sort_values("congestion_index")


def main():
    p = argparse.ArgumentParser(description="Kathmandu Valley congestion prediction")
    p.add_argument("--datetime", required=True, help='e.g. "2026-01-05 09:00"')
    p.add_argument("--junction", help="Junction name (default: all)")
    p.add_argument("--rain", type=float, default=0.0, help="Rain in mm/hour")
    p.add_argument("--day-plan", action="store_true", help="Show hourly forecast for the whole day")
    a = p.parse_args()

    if a.junction and a.junction not in JUNCTIONS:
        raise SystemExit(f"Unknown junction. Choose from: {', '.join(JUNCTIONS)}")
    cols = ["timestamp", "junction", "level_name", "congestion_index", "est_speed_kmh"]
    if a.day_plan:
        j = a.junction or "Koteshwor"
        out = best_time_to_travel(j, a.datetime, a.rain).sort_values("timestamp")
        print(out[cols].to_string(index=False))
        print(f"\nBest time to pass {j}: {out.sort_values('congestion_index').iloc[0].timestamp:%H:%M}")
    else:
        out = predict([a.datetime], [a.junction] if a.junction else None, a.rain)
        print(out.sort_values("congestion_index", ascending=False)[cols].to_string(index=False))


if __name__ == "__main__":
    main()

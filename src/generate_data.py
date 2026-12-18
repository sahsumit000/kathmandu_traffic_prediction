"""Generate a realistic SYNTHETIC hourly traffic dataset for Kathmandu Valley.

No open hourly junction-level dataset exists for the Valley, so this simulates one
using local patterns: Sun-Fri working week, Saturday holiday, morning (9-10:30) and
evening (16:30-18:30) peaks, monsoon rain, and festival slowdowns.

Replace data/traffic_data.csv with real sensor / GPS data that has the same columns
and the rest of the pipeline works unchanged.
"""
import numpy as np
import pandas as pd

from .config import (DATA_FILE, FESTIVALS, JUNCTIONS, LEVEL_BINS, NEPAL_WEEKEND_DAY,
                     RANDOM_SEED)


def _gauss(x, mu, sigma):
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def hourly_profile(hour_float, weekend):
    if weekend:  # Saturday: late, flatter, shopping/leisure midday
        return 0.15 + 0.45 * _gauss(hour_float, 12, 3.5) + 0.35 * _gauss(hour_float, 17, 2.0)
    morning = _gauss(hour_float, 9.75, 1.1)
    evening = _gauss(hour_float, 17.5, 1.3)
    midday = 0.35 * _gauss(hour_float, 13, 2.5)
    return 0.10 + 0.85 * morning + 1.0 * evening + midday


def generate(start="2024-01-01", end="2025-12-31", seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)
    times = pd.date_range(start, end + " 23:00" if len(end) == 10 else end, freq="h")
    fest_days = set()
    for a, b in FESTIVALS:
        fest_days.update(pd.date_range(a, b).date)

    rows = []
    for jid, (name, (lat, lon, lanes, ff, area, weight)) in enumerate(JUNCTIONS.items()):
        capacity = lanes * 1800 * 0.6  # veh/hour, reduced for mixed traffic / signals
        df = pd.DataFrame({"timestamp": times})
        df["junction"] = name
        df["area"] = area
        df["lat"], df["lon"] = lat, lon
        df["lanes"] = lanes
        df["free_flow_speed"] = ff
        hours = df.timestamp.dt.hour.to_numpy()
        dow = df.timestamp.dt.dayofweek.to_numpy()
        month = df.timestamp.dt.month.to_numpy()
        dates = df.timestamp.dt.date.to_numpy()
        is_weekend = (dow == NEPAL_WEEKEND_DAY)
        is_fest = np.array([d in fest_days for d in dates])

        # Rain: much likelier Jun-Sep (monsoon), mostly afternoon/evening
        rain_p = np.where(np.isin(month, [6, 7, 8, 9]), 0.22, 0.03)
        rain_p = rain_p * np.where((hours >= 13) & (hours <= 20), 1.6, 0.8)
        rain = rng.random(len(df)) < rain_p
        rain_mm = np.where(rain, rng.gamma(2.0, 2.5, len(df)), 0.0)

        demand = np.array([hourly_profile(h, w) for h, w in zip(hours, is_weekend)])
        demand = demand * weight * capacity * 1.05
        demand *= np.where(is_fest, 0.45, 1.0)
        demand *= 1 + 0.15 * (dow == 0)            # Monday rush after Saturday off
        demand *= 1 + 0.08 * (dow == 4)            # Friday evening
        demand *= rng.normal(1, 0.07, len(df))     # random daily noise
        # Rain reduces speed *and* adds incidents -> effective capacity drop
        eff_cap = capacity * (1 - np.clip(rain_mm / 40, 0, 0.35))
        # Occasional incidents (breakdowns, accidents, VIP movement)
        incident = rng.random(len(df)) < 0.006
        eff_cap = np.where(incident, eff_cap * 0.55, eff_cap)

        vc = np.clip(demand / eff_cap, 0, 2.5)
        speed = ff / (1 + 0.9 * vc ** 4)           # BPR-style volume-delay function
        speed *= rng.normal(1, 0.03, len(df))
        speed = np.clip(speed, 3, ff)
        df["vehicle_count"] = np.round(demand).astype(int)
        df["avg_speed"] = np.round(speed, 1)
        df["rain_mm"] = np.round(rain_mm, 1)
        df["is_festival"] = is_fest.astype(int)
        df["incident"] = incident.astype(int)
        df["congestion_index"] = np.round(1 - speed / ff, 3)
        rows.append(df)

    data = pd.concat(rows, ignore_index=True)
    data["congestion_level"] = pd.cut(data.congestion_index, LEVEL_BINS, labels=False).astype(int)
    return data


if __name__ == "__main__":
    DATA_FILE.parent.mkdir(exist_ok=True)
    d = generate()
    d.to_csv(DATA_FILE, index=False)
    print(f"Saved {len(d):,} rows -> {DATA_FILE}")
    print(d.congestion_level.value_counts(normalize=True).sort_index().round(3))

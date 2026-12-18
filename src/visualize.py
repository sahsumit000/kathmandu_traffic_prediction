"""Create report charts in outputs/: hourly profile, heatmap, and a valley map."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .config import DATA_FILE, LEVEL_COLORS, ROOT
from .predict import predict

OUT = ROOT / "outputs"


def main():
    OUT.mkdir(exist_ok=True)
    df = pd.read_csv(DATA_FILE, parse_dates=["timestamp"])
    df["hour"], df["dow"] = df.timestamp.dt.hour, df.timestamp.dt.dayofweek
    names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

    # 1. Average congestion by hour (working day vs Saturday)
    fig, ax = plt.subplots(figsize=(9, 4))
    for label, mask in [("Working days (Sun-Fri)", df.dow != 5), ("Saturday (holiday)", df.dow == 5)]:
        df[mask].groupby("hour").congestion_index.mean().plot(ax=ax, label=label, lw=2)
    ax.set(title="Average congestion by hour - Kathmandu Valley", xlabel="Hour of day", ylabel="Congestion index")
    ax.legend(); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(OUT / "hourly_profile.png", dpi=140); plt.close(fig)

    # 2. Junction x hour heatmap
    pv = df[df.dow != 5].pivot_table(index="junction", columns="hour", values="congestion_index")
    pv = pv.loc[pv.mean(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(11, 7))
    im = ax.imshow(pv.values, aspect="auto", cmap="RdYlGn_r")
    ax.set_yticks(range(len(pv))); ax.set_yticklabels(pv.index); ax.set_xticks(range(24)); ax.set_xticklabels(range(24))
    ax.set_title("Congestion heatmap (working days)"); ax.set_xlabel("Hour")
    fig.colorbar(im, label="Congestion index"); fig.tight_layout(); fig.savefig(OUT / "junction_heatmap.png", dpi=140); plt.close(fig)

    # 3. Predicted valley map for a Monday 5:30 pm
    p = predict(["2026-01-05 17:30"])
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.scatter(p.lon, p.lat, c=[[v / 255 for v in LEVEL_COLORS[l]] for l in p.level], s=180, edgecolor="k")
    for _, r in p.iterrows():
        ax.annotate(r.junction, (r.lon, r.lat), fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.set(title="Predicted congestion - Monday 17:30", xlabel="Longitude", ylabel="Latitude"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(OUT / "valley_map_prediction.png", dpi=140); plt.close(fig)
    print("Charts saved in", OUT)


if __name__ == "__main__":
    main()

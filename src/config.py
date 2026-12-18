"""Central configuration for the Kathmandu Valley traffic congestion project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
DATA_FILE = DATA_DIR / "traffic_data.csv"
REG_MODEL_FILE = MODEL_DIR / "congestion_regressor.joblib"
CLF_MODEL_FILE = MODEL_DIR / "congestion_classifier.joblib"
METRICS_FILE = MODEL_DIR / "metrics.json"

# Nepal works Sunday-Friday; Saturday is the weekly holiday.
# Python weekday(): Monday=0 ... Saturday=5, Sunday=6
NEPAL_WEEKEND_DAY = 5

# name: (latitude, longitude, lanes, free_flow_speed_kmh, area, peak_weight)
# Coordinates are approximate. peak_weight = how heavily loaded the junction is.
JUNCTIONS = {
    "Kalanki":        (27.6933, 85.2812, 6, 40, "Kathmandu", 1.25),
    "Balkhu":         (27.6860, 85.2995, 4, 35, "Kathmandu", 1.10),
    "Teku":           (27.6955, 85.3052, 4, 30, "Kathmandu", 1.00),
    "Kalimati":       (27.6985, 85.3000, 4, 30, "Kathmandu", 1.05),
    "Thapathali":     (27.6935, 85.3190, 6, 35, "Kathmandu", 1.10),
    "Maitighar":      (27.6948, 85.3222, 6, 35, "Kathmandu", 1.20),
    "Putalisadak":    (27.7045, 85.3225, 4, 30, "Kathmandu", 1.15),
    "Ratnapark":      (27.7060, 85.3150, 4, 25, "Kathmandu", 1.15),
    "Tripureshwor":   (27.6942, 85.3135, 4, 30, "Kathmandu", 1.10),
    "Baneshwor":      (27.6915, 85.3420, 6, 35, "Kathmandu", 1.30),
    "Tinkune":        (27.6860, 85.3485, 6, 40, "Kathmandu", 1.20),
    "Koteshwor":      (27.6785, 85.3490, 6, 40, "Kathmandu", 1.35),
    "Chabahil":       (27.7180, 85.3460, 4, 35, "Kathmandu", 1.20),
    "Gaushala":       (27.7090, 85.3470, 4, 35, "Kathmandu", 1.05),
    "Maharajgunj":    (27.7370, 85.3300, 4, 40, "Kathmandu", 1.00),
    "Lazimpat":       (27.7225, 85.3225, 4, 30, "Kathmandu", 0.95),
    "Balaju":         (27.7350, 85.3040, 4, 40, "Kathmandu", 1.05),
    "Gongabu":        (27.7345, 85.3135, 4, 35, "Kathmandu", 1.10),
    "Jawalakhel":     (27.6730, 85.3135, 4, 35, "Lalitpur", 1.05),
    "Pulchowk":       (27.6785, 85.3170, 4, 30, "Lalitpur", 1.00),
    "Satdobato":      (27.6575, 85.3250, 4, 40, "Lalitpur", 1.05),
    "Lagankhel":      (27.6665, 85.3225, 4, 25, "Lalitpur", 1.10),
    "Suryabinayak":   (27.6700, 85.4150, 2, 40, "Bhaktapur", 0.90),
    "Bhaktapur Bus Park": (27.6710, 85.4260, 2, 35, "Bhaktapur", 0.85),
    "Thimi":          (27.6770, 85.3880, 4, 40, "Bhaktapur", 0.95),
}

# Approximate public-holiday / festival periods (traffic drops in the Valley).
# Update these with official dates when you use new years.
FESTIVALS = [
    ("2024-04-13", "2024-04-14"),  # Nepali New Year / Bisket
    ("2024-10-11", "2024-10-15"),  # Dashain peak
    ("2024-10-31", "2024-11-03"),  # Tihar
    ("2025-04-13", "2025-04-14"),
    ("2025-10-01", "2025-10-05"),  # Dashain peak
    ("2025-10-20", "2025-10-23"),  # Tihar
    ("2026-04-13", "2026-04-14"),
]

# Congestion level thresholds on the congestion index (1 - speed/free_flow)
LEVELS = {0: "Free flow", 1: "Moderate", 2: "Heavy", 3: "Severe"}
LEVEL_BINS = [-0.01, 0.25, 0.45, 0.65, 1.01]
LEVEL_COLORS = {0: [46, 204, 113], 1: [241, 196, 15], 2: [230, 126, 34], 3: [231, 76, 60]}

RANDOM_SEED = 42

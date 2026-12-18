# Smart Traffic Congestion Prediction - Kathmandu Valley

Predicts congestion (Free flow / Moderate / Heavy / Severe) and estimated speed at 25 major
junctions across Kathmandu, Lalitpur and Bhaktapur for any date and hour.

## Quick start
```bash
pip install -r requirements.txt
./run_all.sh                 # generates data, trains models, makes charts
streamlit run app.py         # interactive dashboard
```
Windows: run the four commands inside `run_all.sh` one by one (`python -m src.generate_data`, `python -m src.train`, `python -m src.visualize`).

## Command-line prediction
```bash
python -m src.predict --datetime "2026-01-05 09:00"                       # all junctions
python -m src.predict --datetime "2026-07-10 17:30" --junction Koteshwor --rain 8
python -m src.predict --datetime "2026-01-05 00:00" --junction Baneshwor --day-plan
```

## Folder layout
```
app.py              Streamlit dashboard (map, ranking, best-time-to-travel)
run_all.sh          Full pipeline
requirements.txt
src/config.py       Junctions, coordinates, festivals, thresholds
src/generate_data.py  Synthetic hourly dataset (2024-2025)
src/features.py     Feature engineering
src/train.py        Trains regressor + classifier, time-based evaluation
src/predict.py      Prediction API + CLI
src/visualize.py    Report charts
data/               traffic_data.csv
models/             trained models + metrics.json
outputs/            charts (PNG)
```

## Kathmandu-specific design
- Working week is **Sunday-Friday**; **Saturday** is the weekly holiday.
- Morning peak ~9-10:30, evening peak ~16:30-18:30.
- Monsoon (Jun-Sep) rain reduces capacity; festivals (Dashain, Tihar, Nepali New Year) lower demand.
- Per-junction lanes, free-flow speed and load (Koteshwor, Baneshwor, Kalanki, Maitighar etc. are heaviest).

## Model
HistGradientBoosting regressor (congestion index = 1 - speed/free-flow speed) and classifier
(4 levels). Evaluated on the last 60 days (time-based split, no leakage).
Results on the synthetic data: R2 0.97, MAE 0.028, level accuracy 93%.

## IMPORTANT: data
No public hourly junction-level traffic dataset exists for the Valley, so the default data is
**synthetic** (BPR volume-delay simulation with local patterns). Results show the pipeline works,
not real-world accuracy. To use real data, replace `data/traffic_data.csv` with the same columns:

`timestamp, junction, avg_speed, free_flow_speed, rain_mm, is_festival, congestion_index, congestion_level`

(congestion_index = 1 - avg_speed/free_flow_speed). Sources: Kathmandu Metropolitan Traffic
Police counts, Google/HERE/TomTom speed data, Department of Hydrology and Meteorology rainfall,
or GPS from taxis/Pathao/Tootle. Then run `python -m src.train`.

## Ideas to extend
Live weather API, lag features from real-time speeds, LSTM/graph neural networks over the road
network, route suggestion, Nepali-language UI, Nepali (Bikram Sambat) calendar holidays.

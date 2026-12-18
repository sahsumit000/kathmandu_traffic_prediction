#!/usr/bin/env bash
# One-shot pipeline: data -> train -> charts -> sample prediction
set -e
cd "$(dirname "$0")"
python -m src.generate_data
python -m src.train
python -m src.visualize
python -m src.predict --datetime "2026-01-05 17:30" --junction Koteshwor
echo "Done. Launch the dashboard with: streamlit run app.py"

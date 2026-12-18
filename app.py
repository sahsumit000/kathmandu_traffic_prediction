"""Streamlit dashboard: streamlit run app.py"""
import json
import datetime as dt

import pandas as pd
import pydeck as pdk
import streamlit as st

from src.config import JUNCTIONS, LEVEL_COLORS, LEVELS, METRICS_FILE
from src.predict import best_time_to_travel, predict

st.set_page_config(page_title="Kathmandu Traffic Predictor", page_icon="🚦", layout="wide")
st.title("🚦 Smart Traffic Congestion Prediction - Kathmandu Valley")
st.caption("Forecast congestion at major junctions of Kathmandu, Lalitpur and Bhaktapur.")

with st.sidebar:
    st.header("Trip settings")
    date = st.date_input("Date", dt.date.today())
    hour = st.slider("Hour of day", 0, 23, 9)
    rain = st.slider("Rain (mm/hour)", 0.0, 30.0, 0.0, 0.5)
    area = st.multiselect("Areas", ["Kathmandu", "Lalitpur", "Bhaktapur"], default=["Kathmandu", "Lalitpur", "Bhaktapur"])
    junction = st.selectbox("Junction for day plan", list(JUNCTIONS), index=list(JUNCTIONS).index("Koteshwor"))

ts = pd.Timestamp(date) + pd.Timedelta(hours=hour)
try:
    res = predict([ts], rain_mm=rain)
except FileNotFoundError as e:
    st.error(str(e)); st.stop()
res = res[res.area.isin(area)].copy()
res["color"] = res["level"].map(LEVEL_COLORS)
res["radius"] = 250 + res["congestion_index"] * 500

c1, c2, c3, c4 = st.columns(4)
c1.metric("Selected time", f"{ts:%a %d %b, %H:%M}")
c2.metric("Avg congestion index", f"{res.congestion_index.mean():.2f}")
c3.metric("Severe junctions", int((res.level == 3).sum()))
c4.metric("Worst junction", res.sort_values("congestion_index").iloc[-1].junction if len(res) else "-")

left, right = st.columns([3, 2])
with left:
    st.subheader("Valley map")
    layer = pdk.Layer("ScatterplotLayer", res, get_position="[lon, lat]", get_fill_color="color",
                      get_radius="radius", pickable=True, opacity=0.8)
    view = pdk.ViewState(latitude=27.70, longitude=85.34, zoom=11.2)
    st.pydeck_chart(pdk.Deck(layers=[layer], initial_view_state=view, map_style=None,
                             tooltip={"text": "{junction}\n{level_name}\nSpeed ~{est_speed_kmh} km/h"}))
    st.markdown(" ".join(f"<span style='color:rgb{tuple(LEVEL_COLORS[k])}'>●</span> {v}" for k, v in LEVELS.items()),
                unsafe_allow_html=True)
with right:
    st.subheader("Junction ranking")
    st.dataframe(res.sort_values("congestion_index", ascending=False)[
        ["junction", "level_name", "congestion_index", "est_speed_kmh"]].reset_index(drop=True), height=420)

st.subheader(f"Day plan - {junction}")
plan = best_time_to_travel(junction, date, rain, 5, 22).sort_values("timestamp")
st.line_chart(plan.set_index(plan.timestamp.dt.strftime("%H:%M"))["congestion_index"])
best = plan.sort_values("congestion_index").iloc[0]
st.success(f"Best time to pass {junction}: **{best.timestamp:%H:%M}** (about {best.est_speed_kmh} km/h)")

if METRICS_FILE.exists():
    with st.expander("Model performance"):
        st.json(json.loads(METRICS_FILE.read_text()))
st.caption("Note: default data is synthetic. Replace data/traffic_data.csv with real data and retrain.")

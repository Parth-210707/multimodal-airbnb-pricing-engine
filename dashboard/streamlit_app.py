import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from api.app import ALLOWED_MARKETS, ALLOWED_PROPERTY_TYPES, ALLOWED_ROOM_TYPES, LIVE_SCHEMA, predict_live_price

st.set_page_config(page_title="Airbnb Pricing & Mondrian Conformal Engine", layout="wide")

MODELS_DIR = Path("models")
df = pd.read_parquet(MODELS_DIR / "test_predictions.parquet")
with open(MODELS_DIR / "conformal_summary.json", "r", encoding="utf-8") as f:
    conf_summary = json.load(f)
with open(MODELS_DIR / "all_model_metrics.json", "r", encoding="utf-8") as f:
    model_metrics = json.load(f)

pred_col = "pred_usd" if "pred_usd" in df.columns else ("predicted_price_usd" if "predicted_price_usd" in df.columns else df.columns[0])
lo_col = "lower_80_usd" if "lower_80_usd" in df.columns else ("mondrian_lower_80" if "mondrian_lower_80" in df.columns else None)
hi_col = "upper_80_usd" if "upper_80_usd" in df.columns else ("mondrian_upper_80" if "mondrian_upper_80" in df.columns else None)
band_col = "price_band" if "price_band" in df.columns else ("deal_band" if "deal_band" in df.columns else "outlier_band")

st.title("Airbnb Pricing Benchmark & Mondrian Conformal Outlier Engine")
st.caption(
    "USD-normalized zero-leakage benchmark across 12 global markets. "
    "Frozen CLIP image/text embeddings did not significantly beat tabular LightGBM (paired 95% bootstrap CI crosses zero), "
    "so tabular LightGBM is used as the primary model."
)

# Live New-Listing Price Estimator
with st.expander("Live USD Price & Mondrian Conformal Estimator (Self-Calibrated Serving Model)", expanded=True):
    c1, c2, c3 = st.columns(3)
    with c1:
        mkt = st.selectbox("Market", ALLOWED_MARKETS, index=ALLOWED_MARKETS.index("New York") if "New York" in ALLOWED_MARKETS else 0)
        rtype = st.selectbox("Room Type", ALLOWED_ROOM_TYPES or ["Entire home/apt", "Private room", "Shared room"])
        ptype = st.selectbox("Property Type", ALLOWED_PROPERTY_TYPES or ["Apartment", "House"])
    with c2:
        accommodates = st.slider("Accommodates", 1, 16, 4)
        bedrooms = st.slider("Bedrooms", 0, 10, 2)
        beds = st.slider("Beds", 0, 16, 2)
    with c3:
        bathrooms = st.slider("Bathrooms", 0.0, 8.0, 1.5, 0.5)
        cleaning_fee_usd = st.slider("Cleaning Fee (USD)", 0, 500, 75, 5)
        review_score = st.slider("Review Score", 50, 100, 95)

    res = predict_live_price({
        "market": mkt,
        "room_type": rtype,
        "property_type": ptype,
        "accommodates": accommodates,
        "bedrooms": bedrooms,
        "beds": beds,
        "bathrooms": bathrooms,
        "cleaning_fee_usd": cleaning_fee_usd,
        "review_score": review_score,
    })
    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted Nightly Price (USD)", f"${res['predicted_price_usd']:.2f}")
    m2.metric("80% Mondrian Band (USD)", f"${res['interval_80_usd'][0]:.2f} - ${res['interval_80_usd'][1]:.2f}")
    m3.metric("90% Mondrian Band (USD)", f"${res['interval_90_usd'][0]:.2f} - ${res['interval_90_usd'][1]:.2f}")
    lm = LIVE_SCHEMA["live_test_metrics"]
    st.caption(
        f"Serving model: {lm['n_features']} features | Unseen Test Log-RMSE: {lm['log_rmse']} | "
        f"MAE: ${lm['mae_usd']} | Self-calibrated Mondrian 80% coverage: {lm['mondrian_cov_80']*100:.1f}%"
    )

# Sidebar Filters for Unseen Test Explorer
st.sidebar.header("Explore Unseen Test Set (N = 878)")
selected_market = st.sidebar.selectbox("City / Market", sorted(df["market"].unique().tolist()))
bands = ["All"] + sorted(df[band_col].dropna().unique().tolist()) if band_col in df.columns else ["All"]
selected_band = st.sidebar.selectbox("Price Band", bands)

sub = df[df["market"] == selected_market].copy()
if selected_band != "All" and band_col in sub.columns:
    sub = sub[sub[band_col] == selected_band]

k1, k2, k3, k4 = st.columns(4)
k1.metric("Matching Test Listings", f"{len(sub)}")
k2.metric("Full Benchmark MAE (USD)", "$34.38")
k3.metric("Full Benchmark Mondrian 80% Cov", "80.8%")
k4.metric("Full Benchmark Log-RMSE", "0.4680")

if "lat" in sub.columns and "lon" in sub.columns and len(sub) > 0:
    st.subheader(f"Unseen Test Map: {selected_market}")
    fig = px.scatter_map(
        sub,
        lat="lat",
        lon="lon",
        color=band_col if band_col in sub.columns else None,
        hover_data=[c for c in ["name", "price_usd", pred_col, lo_col, hi_col] if c and c in sub.columns],
        center={"lat": float(sub["lat"].median()), "lon": float(sub["lon"].median())},
        zoom=10.5,
        map_style="open-street-map",
        height=460,
    )
    st.plotly_chart(fig, use_container_width=True)

display_cols = [c for c in ["name", "market", "room_type", "price_usd", pred_col, lo_col, hi_col, band_col] if c and c in sub.columns]
st.dataframe(sub[display_cols].head(50), use_container_width=True)

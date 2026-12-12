"""
V2 Map-First Interactive Streamlit App:
Airbnb Pricing Benchmark, Mondrian Conformal Outlier Explorer & Live USD Price Estimator.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Airbnb Pricing & Mondrian Conformal Outlier Engine",
    page_icon="🏠",
    layout="wide",
)

MODELS_DIR = Path("models")
ASSETS_DIR = Path("assets")


@st.cache_data
def load_data():
    listings = pd.read_parquet(MODELS_DIR / "test_listings_enriched.parquet")
    shap_df = pd.read_parquet(MODELS_DIR / "test_shap_grouped.parquet")
    metrics = json.loads((MODELS_DIR / "all_model_metrics.json").read_text(encoding="utf-8"))
    conformal = json.loads((MODELS_DIR / "conformal_summary.json").read_text(encoding="utf-8"))
    schema = json.loads((MODELS_DIR / "live_model_schema.json").read_text(encoding="utf-8"))
    return listings, shap_df, metrics, conformal, schema


@st.cache_resource
def load_live_booster():
    return lgb.Booster(model_file=str(MODELS_DIR / "live_lgbm_model.txt"))


listings, shap_df, metrics, conformal, schema = load_data()
booster = load_live_booster()

# ==================== HEADER ====================
st.title("Airbnb Pricing Benchmark & Mondrian Conformal Outlier Engine")
st.caption(
    "Host-Grouped Zero-Leakage Pipeline | Approximate USD FX Normalization | "
    "Market-Conditional (Mondrian) Conformal Intervals | Honest Multimodal vs. Tabular Evaluation"
)

# ==================== SIDEBAR FILTERS ====================
st.sidebar.header("Filter Test Listings")
markets = ["All Markets"] + sorted(listings["market"].unique().tolist())
selected_market = st.sidebar.selectbox(
    "City / Market",
    markets,
    index=markets.index("New York") if "New York" in markets else 0,
)

status_options = [
    "All Listings",
    "Below Fair Band (Potential Deal / Anomaly)",
    "Within Fair Band",
    "Above Fair Band (High-Price Outlier)",
]
selected_status = st.sidebar.selectbox("Conformal Band Verdict", status_options)

max_usd = int(np.ceil(listings["price_usd"].max()))
budget_range = st.sidebar.slider("Listed Price Range (Approx. USD)", 5, max_usd, (5, min(400, max_usd)))
min_bedrooms = st.sidebar.slider("Minimum Bedrooms", 0, int(listings["bedrooms"].max()), 0)

filtered = listings[
    (listings["price_usd"] >= budget_range[0])
    & (listings["price_usd"] <= budget_range[1])
    & (listings["bedrooms"] >= min_bedrooms)
].copy()

if selected_market != "All Markets":
    filtered = filtered[filtered["market"] == selected_market]
if selected_status != "All Listings":
    filtered = filtered[filtered["band_status"] == selected_status]

# KPI Row
k1, k2, k3, k4 = st.columns(4)
k1.metric("Matching Listings", f"{len(filtered):,}")
k2.metric("Below-Band Outliers", f"{(filtered['band_status'] == 'Below Fair Band (Potential Deal / Anomaly)').sum():,}")
k3.metric("80% Mondrian Coverage", f"{conformal['mondrian_coverage']['80%']['empirical_coverage']*100:.1f}%")
k4.metric("Best Test Log-RMSE", f"{metrics['models']['lgbm_tabular']['test']['log_rmse']:.4f}")

if filtered.empty:
    st.warning("No listings match these filters. Try widening the USD budget or selecting 'All Listings'.")
    st.stop()

# ==================== INTERACTIVE MAP ====================
st.subheader("Interactive Market Outlier Map")
color_map = {
    "Below Fair Band (Potential Deal / Anomaly)": "#10b981",
    "Within Fair Band": "#3b82f6",
    "Above Fair Band (High-Price Outlier)": "#ef4444",
}

if selected_market != "All Markets":
    center_lat, center_lon, zoom_level = float(filtered["lat"].median()), float(filtered["lon"].median()), 10.5
else:
    center_lat, center_lon, zoom_level = 20.0, 0.0, 1.1

fig_map = px.scatter_map(
    filtered,
    lat="lat",
    lon="lon",
    color="band_status",
    color_discrete_map=color_map,
    hover_name="name",
    hover_data={
        "market": True,
        "price_usd": ":.0f",
        "pred_price_usd": ":.0f",
        "pct_diff_from_fair": ":.1f",
        "bedrooms": True,
        "lat": False,
        "lon": False,
    },
    center={"lat": center_lat, "lon": center_lon},
    zoom=zoom_level,
    height=430,
    map_style="open-street-map",
)
fig_map.update_traces(marker=dict(size=10, opacity=0.88))
fig_map.update_layout(margin={"r": 0, "t": 0, "l": 0, "b": 0}, legend_title_text="Conformal Verdict")
st.plotly_chart(fig_map, use_container_width=True)

# ==================== LISTING X-RAY INSPECTOR ====================
st.subheader("Listing X-Ray Inspector")
filtered = filtered.sort_values("pct_diff_from_fair").reset_index(drop=True)
labels = [
    f"{r['market']} | {r['name'][:45]} | USD {r['price_usd']:.0f} ({r['band_status']})"
    for _, r in filtered.iterrows()
]
idx = st.selectbox("Inspect any unseen test listing:", range(len(filtered)), format_func=lambda i: labels[i])
row = filtered.iloc[idx]

c_left, c_right = st.columns([1.05, 1.35])
with c_left:
    if isinstance(row["picture_url"], str) and row["picture_url"].startswith("http"):
        st.image(row["picture_url"], use_container_width=True, caption=f"{row['name']} ({row['market']})")
    st.markdown(f"**Property:** {row['property_type']} ({row['room_type']})")
    st.markdown(
        f"**Specs:** {int(row['bedrooms'])} bed(s) | {int(row['accommodates'])} guest(s) | "
        f"Rating: {row['review_score']:.0f}/100 | Amenities: {int(row['amenity_count'])}"
    )
    if isinstance(row["description"], str) and row["description"].strip():
        st.caption(row["description"][:250] + ("..." if len(row["description"]) > 250 else ""))

with c_right:
    status = row["band_status"]
    pct = row["pct_diff_from_fair"]
    if "Below" in status:
        st.success(f"{status} ({abs(pct):.1f}% below predicted fair USD value)")
    elif "Above" in status:
        st.error(f"{status} ({pct:.1f}% above predicted fair USD value)")
    else:
        st.info(f"{status} ({pct:+.1f}% vs predicted fair USD value)")

    m1, m2, m3 = st.columns(3)
    m1.metric("Listed Price (USD)", f"USD {row['price_usd']:.0f}")
    m2.metric("Predicted Fair (USD)", f"USD {row['pred_price_usd']:.0f}")
    m3.metric("80% Mondrian Band", f"USD {row['lower_80_usd']:.0f} - {row['upper_80_usd']:.0f}")

    s_match = shap_df[shap_df["listing_id"].astype(str) == str(row["listing_id"])]
    if not s_match.empty:
        s_vals = s_match.iloc[0].drop(labels=["listing_id", "base_value_log"]).astype(float)
        top_pos = s_vals[s_vals > 0].sort_values(ascending=False).head(4)
        top_neg = s_vals[s_vals < 0].sort_values(ascending=True).head(4)
        combined = pd.concat([top_pos, top_neg]).sort_values()

        fig_shap, ax = plt.subplots(figsize=(6.8, 3.5), dpi=130)
        bar_colors = ["#ef4444" if v > 0 else "#10b981" for v in combined.values]
        ax.barh(combined.index, combined.values, color=bar_colors, height=0.6)
        ax.axvline(0, color="#334155", linewidth=0.9)
        ax.set_xlabel("Grouped SHAP on Log-Price (Multimodal LightGBM Attribution)")
        ax.set_title("Top Feature & Modality Drivers", fontsize=10.5, fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig_shap)
        plt.close(fig_shap)
    st.caption("Note: Extreme below/above-band flags represent statistical price outliers (which can be bargains or listing anomalies such as dorms/film rentals).")

# ==================== LIVE NEW-LISTING PRICE PREDICTOR ====================
with st.expander("Live Price Predictor: Estimate Fair USD Price for a Brand-New Listing"):
    p1, p2, p3, p4 = st.columns(4)
    in_mkt = p1.selectbox("Market", schema["category_maps"]["market"], key="live_mkt")
    in_room = p2.selectbox("Room Type", schema["category_maps"]["room_type"], key="live_room")
    in_prop = p3.selectbox("Property Type", schema["category_maps"]["property_type"], key="live_prop")
    in_acc = p4.number_input("Accommodates", 1, 16, 2)

    q1, q2, q3, q4 = st.columns(4)
    in_bed = q1.number_input("Bedrooms", 0, 10, 1)
    in_beds = q2.number_input("Beds", 0, 16, 1)
    in_bath = q3.number_input("Bathrooms", 0.5, 8.0, 1.0, step=0.5)
    in_dist = q4.number_input("Distance to Center (km)", 0.0, 50.0, 3.0, step=0.5)

    r1, r2, r3, r4 = st.columns(4)
    in_score = r1.slider("Review Score", 50, 100, 95)
    in_amen = r2.slider("Amenity Count", 0, 60, 18)
    in_ac = r3.checkbox("Air Conditioning", value=True)
    in_pool = r4.checkbox("Pool", value=False)

    vals = [
        float(in_acc), float(in_bed), float(in_beds), float(in_bath), 2.0,
        float(in_score), float(in_amen), 1.0, float(in_ac), 1.0, float(in_pool), 0.0, float(in_dist),
        float(schema["category_maps"]["market"].index(in_mkt)),
        float(schema["category_maps"]["room_type"].index(in_room)),
        float(schema["category_maps"]["property_type"].index(in_prop)),
    ]
    pred_log_live = float(booster.predict(np.array([vals], dtype=np.float64))[0])
    pred_usd_live = max(1.0, math.expm1(pred_log_live))
    q80_map = conformal["mondrian_quantiles"]["80%"]
    q80_val = float(q80_map["by_market"].get(in_mkt, q80_map["global_fallback"]))
    lo_live = max(1.0, math.expm1(pred_log_live - q80_val))
    hi_live = max(1.0, math.expm1(pred_log_live + q80_val))
    st.success(f"Live Predicted Fair Price: USD {pred_usd_live:.0f}/night | 80% Mondrian Fair Band: USD {lo_live:.0f} - USD {hi_live:.0f}")

# ==================== SCIENTIFIC BENCHMARK & COVERAGE DRAWER ====================
with st.expander("Under the Hood: 10-Model Ablation, 95% Bootstrap CIs & Per-Market Coverage"):
    rows_m = [{"Model": k, **v["test"]} for k, v in metrics["models"].items()]
    st.markdown("**1. Unseen Host-Grouped Test Benchmark (USD)**")
    st.dataframe(pd.DataFrame(rows_m).sort_values("log_rmse"), use_container_width=True, hide_index=True)

    st.markdown("**2. Paired 95% Bootstrap Significance Tests (Log-RMSE Improvement)**")
    st.json(metrics["bootstrap_significance"])

    st.markdown("**3. Per-Market 80% Conditional Coverage (Global vs. Mondrian)**")
    st.dataframe(pd.DataFrame(conformal["per_market_coverage_80"]), use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    if (ASSETS_DIR / "model_ablation.png").exists():
        c1.image(str(ASSETS_DIR / "model_ablation.png"), use_container_width=True)
    if (ASSETS_DIR / "conditional_coverage.png").exists():
        c2.image(str(ASSETS_DIR / "conditional_coverage.png"), use_container_width=True)
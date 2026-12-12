"""
Map-First Interactive Streamlit App:
Multimodal Airbnb Dynamic Pricing & Hidden-Deal Detector.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Multimodal Airbnb Pricing & Deal Detector",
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
    return listings, shap_df, metrics, conformal


listings, shap_df, metrics, conformal = load_data()

# ==================== HEADER ====================
st.title("Multimodal Airbnb Dynamic Pricing & Hidden-Deal Detector")
st.caption(
    "3-Modality Fusion (CLIP Photo + Text Description + Property Specs) | "
    "PyTorch Gated Attention + LightGBM Hybrid Ensemble | Split Conformal Prediction | "
    "Note: Prices are in each market's local listed currency."
)

# ==================== SIDEBAR FILTERS ====================
st.sidebar.header("Filter Listings")
markets = ["All Markets"] + sorted(listings["market"].unique().tolist())
selected_market = st.sidebar.selectbox(
    "City / Market",
    markets,
    index=markets.index("New York") if "New York" in markets else 0,
)

deal_options = ["All Deals", "Underpriced Hidden Gem", "Fairly Priced", "Overpriced Listing"]
selected_deal = st.sidebar.selectbox("AI Deal Verdict", deal_options)

max_price_val = int(np.ceil(listings["price"].max()))
budget_range = st.sidebar.slider(
    "Listed Price Range (Local Currency)",
    15,
    max_price_val,
    (15, min(500, max_price_val)),
)

min_bedrooms = st.sidebar.slider("Minimum Bedrooms", 0, int(listings["bedrooms"].max()), 0)

filtered = listings[
    (listings["price"] >= budget_range[0])
    & (listings["price"] <= budget_range[1])
    & (listings["bedrooms"] >= min_bedrooms)
].copy()

if selected_market != "All Markets":
    filtered = filtered[filtered["market"] == selected_market]
if selected_deal != "All Deals":
    filtered = filtered[filtered["deal_label"] == selected_deal]

# Top KPI Row
k1, k2, k3, k4 = st.columns(4)
k1.metric("Matching Listings", f"{len(filtered):,}")
k2.metric("Hidden Gems Found", f"{(filtered['deal_label'] == 'Underpriced Hidden Gem').sum():,}")
k3.metric("80% Conformal Coverage", f"{conformal['coverage']['80%']['empirical_coverage']*100:.1f}%")
k4.metric("Hybrid Test R2 (Log)", f"{metrics['hybrid_ensemble']['test']['r2_log']:.4f}")

if filtered.empty:
    st.warning("No listings match these filters. Try widening the budget or selecting 'All Deals'.")
    st.stop()

# ==================== INTERACTIVE DEAL MAP ====================
st.subheader("Interactive Deal Map")
color_map = {
    "Underpriced Hidden Gem": "#10b981",
    "Fairly Priced": "#3b82f6",
    "Overpriced Listing": "#ef4444",
}

if selected_market != "All Markets":
    center_lat = float(filtered["lat"].median())
    center_lon = float(filtered["lon"].median())
    zoom_level = 10.5
else:
    center_lat = 20.0
    center_lon = 0.0
    zoom_level = 1.1

fig_map = px.scatter_map(
    filtered,
    lat="lat",
    lon="lon",
    color="deal_label",
    color_discrete_map=color_map,
    hover_name="name",
    hover_data={
        "market": True,
        "price": ":.0f",
        "pred_price": ":.0f",
        "pct_diff_from_fair": ":.1f",
        "bedrooms": True,
        "lat": False,
        "lon": False,
    },
    center={"lat": center_lat, "lon": center_lon},
    zoom=zoom_level,
    height=440,
    map_style="open-street-map",
)
fig_map.update_traces(marker=dict(size=10, opacity=0.88))
fig_map.update_layout(
    margin={"r": 0, "t": 0, "l": 0, "b": 0},
    legend_title_text="AI Deal Verdict",
)
st.plotly_chart(fig_map, use_container_width=True)

# ==================== LISTING AI X-RAY INSPECTOR ====================
st.subheader("Listing AI X-Ray Inspector")

filtered = filtered.sort_values("pct_diff_from_fair").reset_index(drop=True)
listing_labels = [
    f"{row['market']} | {row['name'][:45]} | Listed: {row['price']:.0f} ({row['deal_label']})"
    for _, row in filtered.iterrows()
]
chosen_idx = st.selectbox(
    "Select a listing to inspect its Photo, Fair-Price Range & SHAP Breakdown:",
    range(len(filtered)),
    format_func=lambda i: listing_labels[i],
)
row = filtered.iloc[chosen_idx]

col_left, col_right = st.columns([1.05, 1.35])

with col_left:
    if isinstance(row["picture_url"], str) and row["picture_url"].startswith("http"):
        st.image(row["picture_url"], use_container_width=True, caption=f"{row['name']} ({row['market']})")
    else:
        st.info("No preview image available for this listing.")

    st.markdown(f"**Property:** {row['property_type']} ({row['room_type']})")
    st.markdown(
        f"**Specs:** {int(row['bedrooms'])} bed(s) | {int(row['accommodates'])} guest(s) | "
        f"Rating: {row['review_score']:.0f}/100 | Amenities: {int(row['amenity_count'])}"
    )
    if isinstance(row["description"], str) and row["description"].strip():
        st.caption(row["description"][:260] + ("..." if len(row["description"]) > 260 else ""))

with col_right:
    verdict = row["deal_label"]
    pct = row["pct_diff_from_fair"]
    if verdict == "Underpriced Hidden Gem":
        st.success(f"AI Verdict: {verdict} ({abs(pct):.1f}% below predicted fair value)")
    elif verdict == "Overpriced Listing":
        st.error(f"AI Verdict: {verdict} ({pct:.1f}% above predicted fair value)")
    else:
        st.info(f"AI Verdict: {verdict} ({pct:+.1f}% vs predicted fair value)")

    m1, m2, m3 = st.columns(3)
    m1.metric("Listed Price", f"{row['price']:.0f}")
    m2.metric("AI Fair Estimate", f"{row['pred_price']:.0f}")
    m3.metric("80% Conformal Band", f"{row['lower_80']:.0f} - {row['upper_80']:.0f}")

    # Grouped SHAP chart for selected listing
    s_match = shap_df[shap_df["listing_id"].astype(str) == str(row["listing_id"])]
    if not s_match.empty:
        s_vals = s_match.iloc[0].drop(labels=["listing_id", "base_value_log"]).astype(float)
        top_pos = s_vals[s_vals > 0].sort_values(ascending=False).head(4)
        top_neg = s_vals[s_vals < 0].sort_values(ascending=True).head(4)
        combined = pd.concat([top_pos, top_neg]).sort_values()

        fig_shap, ax = plt.subplots(figsize=(6.8, 3.6), dpi=130)
        bar_colors = ["#ef4444" if v > 0 else "#10b981" for v in combined.values]
        ax.barh(combined.index, combined.values, color=bar_colors, height=0.6)
        ax.axvline(0, color="#334155", linewidth=0.9)
        ax.set_xlabel("Grouped SHAP Impact on Log-Price (+ raises fair price, - lowers)")
        ax.set_title("Top Feature & Modality Drivers for This Listing", fontsize=10.5, fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig_shap)
        plt.close(fig_shap)

    st.caption(
        f"PyTorch Cross-Modal Attention Gate — "
        f"Text Description: {row['attn_text']*100:.1f}% | "
        f"CLIP Photo: {row['attn_image']*100:.1f}% | "
        f"Tabular Specs: {row['attn_tabular']*100:.1f}%"
    )

# ==================== MODEL PROOF & ABLATION DRAWER ====================
with st.expander("Under the Hood: Multimodal Ablation Proof & Split Conformal Coverage"):
    rows_m = []
    for m_name, m_val in metrics.items():
        rows_m.append({"Model": m_name, **m_val["test"]})
    st.dataframe(pd.DataFrame(rows_m).sort_values("log_rmse"), use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    if (ASSETS_DIR / "model_ablation.png").exists():
        c1.image(str(ASSETS_DIR / "model_ablation.png"), use_container_width=True)
    if (ASSETS_DIR / "conformal_coverage.png").exists():
        c2.image(str(ASSETS_DIR / "conformal_coverage.png"), use_container_width=True)
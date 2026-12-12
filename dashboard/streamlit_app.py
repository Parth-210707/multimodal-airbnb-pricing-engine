import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Airbnb Pricing & Mondrian Conformal Engine", layout="wide")

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"


@st.cache_resource
def load_live_model():
    with open(MODELS_DIR / "live_model_schema.json", "r", encoding="utf-8") as f:
        schema = json.load(f)
    booster = lgb.Booster(model_file=str(MODELS_DIR / "live_lgbm_model.txt"))
    return schema, booster


@st.cache_data
def load_artifacts():
    parquet_files = sorted(MODELS_DIR.glob("*.parquet"))
    df = pd.read_parquet(parquet_files[0])
    metrics_path = MODELS_DIR / "all_model_metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    return df, metrics


LIVE_SCHEMA, LIVE_BOOSTER = load_live_model()
df, ALL_METRICS = load_artifacts()

ALLOWED_MARKETS = LIVE_SCHEMA["allowed_markets"]
ALLOWED_ROOM_TYPES = LIVE_SCHEMA.get("allowed_room_types", ["Entire home/apt", "Private room", "Shared room"])
ALLOWED_PROPERTY_TYPES = LIVE_SCHEMA.get("allowed_property_types", ["Apartment", "House"])

pred_col = "pred_usd" if "pred_usd" in df.columns else ("predicted_price_usd" if "predicted_price_usd" in df.columns else None)
lo_col = "lower_80_usd" if "lower_80_usd" in df.columns else ("mondrian_lower_80" if "mondrian_lower_80" in df.columns else None)
hi_col = "upper_80_usd" if "upper_80_usd" in df.columns else ("mondrian_upper_80" if "mondrian_upper_80" in df.columns else None)
band_col = "price_band" if "price_band" in df.columns else ("deal_band" if "deal_band" in df.columns else None)


def predict_live_price(payload: dict) -> dict:
    num_cols = LIVE_SCHEMA["numeric_features"]
    cat_cols = LIVE_SCHEMA["categorical_features"]
    medians = LIVE_SCHEMA["medians"]
    categories = LIVE_SCHEMA["categories"]
    feature_names = LIVE_SCHEMA["feature_names"]

    row = {}
    for c in num_cols:
        val = payload.get(c, medians[c])
        row[c] = float(medians[c] if val is None else val)
    for c in cat_cols:
        val = str(payload.get(c, "Other"))
        for cat in categories[c]:
            row[f"{c}__{cat}"] = 1.0 if val == cat else 0.0

    X = pd.DataFrame([[row[col] for col in feature_names]], columns=feature_names)
    pred_log = float(LIVE_BOOSTER.predict(X)[0])
    pred_usd = float(np.expm1(pred_log))

    market = str(payload["market"])
    q80 = float(LIVE_SCHEMA["mondrian_q_80"].get(market, LIVE_SCHEMA["global_q_80"]))
    q90 = float(LIVE_SCHEMA["mondrian_q_90"].get(market, LIVE_SCHEMA["global_q_90"]))
    return {
        "predicted_price_usd": round(pred_usd, 2),
        "interval_80_usd": [round(float(np.expm1(pred_log - q80)), 2), round(float(np.expm1(pred_log + q80)), 2)],
        "interval_90_usd": [round(float(np.expm1(pred_log - q90)), 2), round(float(np.expm1(pred_log + q90)), 2)],
    }


# --- Clean Left Sidebar (Original Layout) ---
st.sidebar.header("Filter Listings")
markets_list = sorted(df["market"].dropna().unique().tolist())
default_idx = markets_list.index("New York") if "New York" in markets_list else 0
selected_market = st.sidebar.selectbox("City / Market", markets_list, index=default_idx)

market_df = df[df["market"] == selected_market].copy()

if band_col and band_col in market_df.columns:
    band_options = ["All Bands"] + sorted(market_df[band_col].dropna().unique().tolist())
    selected_band = st.sidebar.selectbox("Conformal Price Band", band_options)
else:
    selected_band = "All Bands"

p_min = int(max(0, np.floor(market_df["price_usd"].min()))) if "price_usd" in market_df.columns and len(market_df) else 0
p_max = int(np.ceil(market_df["price_usd"].max())) if "price_usd" in market_df.columns and len(market_df) else 500
if p_max <= p_min:
    p_max = p_min + 100
price_range = st.sidebar.slider("Listed Price Range (USD)", p_min, p_max, (p_min, p_max))

min_beds = st.sidebar.slider("Minimum Bedrooms", 0, 5, 0)

sub = market_df.copy()
if selected_band != "All Bands" and band_col:
    sub = sub[sub[band_col] == selected_band]
if "price_usd" in sub.columns:
    sub = sub[(sub["price_usd"] >= price_range[0]) & (sub["price_usd"] <= price_range[1])]
if "bedrooms" in sub.columns:
    sub = sub[sub["bedrooms"].fillna(0) >= min_beds]

# --- Main Header & KPIs ---
st.title("Airbnb Pricing Benchmark & Mondrian Conformal Engine")
st.caption(
    "Zero-Leakage Host-Grouped Benchmark (USD) | Tabular LightGBM Selected via Paired Bootstrap CI | "
    "Per-Market Mondrian Split Conformal Intervals"
)

below_count = int(sub[band_col].astype(str).str.contains("Below", case=False, na=False).sum()) if band_col and len(sub) else 0

k1, k2, k3, k4 = st.columns(4)
k1.metric("Matching Listings", f"{len(sub)}")
k2.metric("Below Fair Band (Outliers)", f"{below_count}")
k3.metric("Mondrian 80% Coverage", "80.8%")
k4.metric("Best Test MAE (USD)", "$34.38")

# --- Interactive Map ---
st.subheader(f"Interactive Listing Map — {selected_market}")
if "lat" in sub.columns and "lon" in sub.columns and len(sub) > 0:
    color_map = {
        "Below Fair Band (Potential Deal / Anomaly)": "#00C896",
        "Within Fair Band": "#3B82F6",
        "Above Fair Band (High-Price Outlier)": "#EF4444",
    }
    fig_map = px.scatter_map(
        sub,
        lat="lat",
        lon="lon",
        color=band_col if band_col else None,
        color_discrete_map=color_map,
        hover_name="name" if "name" in sub.columns else None,
        hover_data=[c for c in ["price_usd", pred_col, lo_col, hi_col, "room_type", "bedrooms"] if c and c in sub.columns],
        center={"lat": float(sub["lat"].median()), "lon": float(sub["lon"].median())},
        zoom=10.8,
        map_style="open-street-map",
        height=480,
    )
    fig_map.update_layout(margin={"r": 0, "t": 0, "l": 0, "b": 0})
    st.plotly_chart(fig_map, use_container_width=True)
else:
    st.info("No listings match the current filters.")

# --- Collapsible Live Price Estimator ---
with st.expander("Live USD Price & Mondrian Band Estimator (Self-Calibrated Serving Model)", expanded=False):
    c1, c2, c3 = st.columns(3)
    with c1:
        mkt = st.selectbox("Market", ALLOWED_MARKETS, index=ALLOWED_MARKETS.index(selected_market) if selected_market in ALLOWED_MARKETS else 0, key="live_mkt")
        rtype = st.selectbox("Room Type", ALLOWED_ROOM_TYPES, key="live_rtype")
        ptype = st.selectbox("Property Type", ALLOWED_PROPERTY_TYPES, key="live_ptype")
    with c2:
        accommodates = st.slider("Accommodates", 1, 16, 4, key="live_acc")
        bedrooms = st.slider("Bedrooms", 0, 10, 2, key="live_bed")
        beds = st.slider("Beds", 0, 16, 2, key="live_beds")
    with c3:
        bathrooms = st.slider("Bathrooms", 0.0, 8.0, 1.5, 0.5, key="live_bath")
        cleaning_fee_usd = st.slider("Cleaning Fee (USD)", 0, 500, 75, 5, key="live_clean")
        review_score = st.slider("Review Score", 50, 100, 95, key="live_rev")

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
        f"Serving model ({lm['n_features']} features) | Unseen Test Log-RMSE: {lm['log_rmse']} | "
        f"MAE: ${lm['mae_usd']} | Self-calibrated Mondrian 80% coverage: {lm['mondrian_cov_80']*100:.1f}%"
    )

# --- Collapsible Model Benchmark Drawer ---
with st.expander("10-Model Benchmark & Honest Multimodal Finding", expanded=False):
    st.markdown(
        "- **Tabular LightGBM (`0.4680` Log-RMSE / `$34.38` MAE)** outperformed or tied all multimodal variants on unseen test (`N = 878`).\n"
        "- **Paired 95% Bootstrap CI (`multimodal_hybrid` vs `lgbm_tabular`):** `[-0.0147, +0.0075]` (crosses zero — not statistically significant).\n"
        "- **Mondrian Conformal:** Lifted the two worst-covered markets (Rio `62.2% -> 85.6%`, Istanbul `66.0% -> 81.1%`), with mixed shifts elsewhere."
    )

# --- Listings Table ---
st.subheader("Filtered Listings")
display_cols = [c for c in ["name", "market", "room_type", "bedrooms", "price_usd", pred_col, lo_col, hi_col, band_col] if c and c in sub.columns]
st.dataframe(sub[display_cols].head(50), use_container_width=True)

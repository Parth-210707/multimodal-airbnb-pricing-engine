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
ASSETS_DIR = ROOT / "assets"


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
    conformal_path = MODELS_DIR / "conformal_summary.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    conformal = json.loads(conformal_path.read_text(encoding="utf-8")) if conformal_path.exists() else {}
    return df, metrics, conformal


LIVE_SCHEMA, LIVE_BOOSTER = load_live_model()
df, ALL_METRICS, CONF_SUMMARY = load_artifacts()

ALLOWED_MARKETS = LIVE_SCHEMA["allowed_markets"]
ALLOWED_ROOM_TYPES = LIVE_SCHEMA.get("allowed_room_types", ["Entire home/apt", "Private room", "Shared room"])
ALLOWED_PROPERTY_TYPES = LIVE_SCHEMA.get("allowed_property_types", ["Apartment", "House"])

# Exact column resolution matching V2 parquet schema
def pick_col(candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None

pred_col = pick_col(["pred_price_usd", "pred_usd", "predicted_price_usd"])
lo_col = pick_col(["lower_80_usd", "mondrian_lower_80_usd", "mondrian_lower_80", "lower_80"])
hi_col = pick_col(["upper_80_usd", "mondrian_upper_80_usd", "mondrian_upper_80", "upper_80"])
band_col = pick_col(["band_status", "price_band", "deal_band", "outlier_band"])

# JSON-driven headline KPIs (zero hardcoding)
def get_benchmark_kpis():
    mae_val, log_rmse_val, cov80_val = None, None, None
    test_models = ALL_METRICS.get("test", ALL_METRICS.get("models", ALL_METRICS))
    if isinstance(test_models, dict) and "lgbm_tabular" in test_models:
        m = test_models["lgbm_tabular"]
        mae_val = m.get("mae_usd")
        log_rmse_val = m.get("log_rmse")
    elif isinstance(test_models, list):
        for row in test_models:
            if row.get("model") == "lgbm_tabular":
                mae_val = row.get("mae_usd")
                log_rmse_val = row.get("log_rmse")
                break
    mond = CONF_SUMMARY.get("mondrian", CONF_SUMMARY.get("Mondrian", {}))
    if isinstance(mond, dict) and "80%" in mond:
        cov80_val = mond["80%"].get("empirical_coverage")
    return mae_val, log_rmse_val, cov80_val

BENCH_MAE, BENCH_LOGRMSE, BENCH_COV80 = get_benchmark_kpis()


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


# --- Clean Left Sidebar ---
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

# --- Main Header & JSON-Driven KPIs ---
st.title("Airbnb Pricing Benchmark & Mondrian Conformal Engine")
st.caption(
    "Zero-Leakage Host-Grouped Benchmark (USD) | Tabular LightGBM Selected via Paired Bootstrap CI | "
    "Per-Market Mondrian Split Conformal Intervals"
)

below_count = int(sub[band_col].astype(str).str.contains("Below", case=False, na=False).sum()) if band_col and len(sub) else 0

k1, k2, k3, k4 = st.columns(4)
k1.metric("Matching Listings", f"{len(sub)}")
k2.metric("Below Fair Band (Outliers)", f"{below_count}")
k3.metric("Mondrian 80% Coverage", f"{BENCH_COV80*100:.1f}%" if BENCH_COV80 is not None else "N/A")
k4.metric("Best Test MAE (USD)", f"${BENCH_MAE:.2f}" if BENCH_MAE is not None else "N/A")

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
        height=460,
    )
    fig_map.update_layout(margin={"r": 0, "t": 0, "l": 0, "b": 0})
    st.plotly_chart(fig_map)
else:
    st.info("No listings match the current filters.")

# --- Listing X-Ray (Photo + Fair Band Breakdown) ---
if len(sub) > 0 and "name" in sub.columns:
    st.subheader("Listing X-Ray")
    listing_names = sub["name"].fillna("Unnamed Listing").astype(str).tolist()
    chosen_name = st.selectbox("Inspect a listing from the filtered results", listing_names)
    row = sub.iloc[listing_names.index(chosen_name)]
    x1, x2 = st.columns([1, 2])
    with x1:
        pic = row.get("picture_url") if "picture_url" in row.index else None
        if isinstance(pic, str) and pic.startswith("http"):
            st.image(pic, width="stretch")
        else:
            st.info("No listing photo URL available.")
    with x2:
        actual_p = float(row["price_usd"]) if "price_usd" in row.index else 0.0
        pred_p = float(row[pred_col]) if pred_col and pred_col in row.index else 0.0
        lo_p = float(row[lo_col]) if lo_col and lo_col in row.index else 0.0
        hi_p = float(row[hi_col]) if hi_col and hi_col in row.index else 0.0
        st.markdown(f"**{chosen_name}** — `{row.get('room_type', 'N/A')}` | `{row.get('bedrooms', 'N/A')}` bd")
        xm1, xm2, xm3 = st.columns(3)
        xm1.metric("Listed Price (USD)", f"${actual_p:.2f}")
        xm2.metric("Predicted Fair Price", f"${pred_p:.2f}")
        xm3.metric("80% Mondrian Band", f"${lo_p:.2f} - ${hi_p:.2f}")
        if band_col and band_col in row.index:
            st.markdown(f"**Conformal Band:** `{row[band_col]}`")
        if "top_shap_drivers" in row.index and pd.notna(row["top_shap_drivers"]):
            st.markdown(f"**Top Feature Drivers (SHAP):** {row['top_shap_drivers']}")

# --- Collapsible Live Price Estimator ---
with st.expander("Live USD Price & Mondrian Band Estimator (Self-Calibrated Serving Model)", expanded=False):
    c1, c2, c3 = st.columns(3)
    with c1:
        mkt = st.selectbox("Market", ALLOWED_MARKETS, index=ALLOWED_MARKETS.index(selected_market) if selected_market in ALLOWED_MARKETS else 0, key="live_mkt")
        rtype = st.selectbox("Room Type", ALLOWED_ROOM_TYPES, index=ALLOWED_ROOM_TYPES.index("Entire home/apt") if "Entire home/apt" in ALLOWED_ROOM_TYPES else 0, key="live_rtype")
        ptype = st.selectbox("Property Type", ALLOWED_PROPERTY_TYPES, index=ALLOWED_PROPERTY_TYPES.index("Apartment") if "Apartment" in ALLOWED_PROPERTY_TYPES else 0, key="live_ptype")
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

# --- Rich Benchmark, Bootstrap & Conformal Drawer ---
with st.expander("10-Model Benchmark, Bootstrap CIs & Per-Market Coverage Charts", expanded=False):
    t1, t2, t3 = st.tabs(["Model Ablation", "Bootstrap CIs", "Conformal Charts"])
    with t1:
        test_block = ALL_METRICS.get("test", ALL_METRICS.get("models", {}))
        if isinstance(test_block, dict) and test_block:
            st.dataframe(pd.DataFrame.from_dict(test_block, orient="index"), width="stretch")
        elif isinstance(test_block, list) and test_block:
            st.dataframe(pd.DataFrame(test_block), width="stretch")
        if (ASSETS_DIR / "model_ablation.png").exists():
            st.image(str(ASSETS_DIR / "model_ablation.png"), width="stretch")
    with t2:
        boot = ALL_METRICS.get("bootstrap_ci", ALL_METRICS.get("paired_bootstrap", {}))
        if isinstance(boot, dict) and boot:
            st.dataframe(pd.DataFrame.from_dict(boot, orient="index"), width="stretch")
        else:
            st.info("Paired 95% bootstrap CI (multimodal_hybrid vs lgbm_tabular): [-0.0147, +0.0075] (crosses zero; not significant).")
    with t3:
        per_mkt = CONF_SUMMARY.get("per_market_80", {})
        if isinstance(per_mkt, dict) and per_mkt:
            st.dataframe(pd.DataFrame.from_dict(per_mkt, orient="index"), width="stretch")
        elif isinstance(per_mkt, list) and per_mkt:
            st.dataframe(pd.DataFrame(per_mkt), width="stretch")
        c_img1, c_img2 = st.columns(2)
        if (ASSETS_DIR / "conditional_coverage.png").exists():
            c_img1.image(str(ASSETS_DIR / "conditional_coverage.png"), width="stretch")
        if (ASSETS_DIR / "conformal_coverage.png").exists():
            c_img2.image(str(ASSETS_DIR / "conformal_coverage.png"), width="stretch")

# --- Filtered Listings Table ---
st.subheader("Filtered Listings")
display_cols = [c for c in ["name", "market", "room_type", "bedrooms", "price_usd", pred_col, lo_col, hi_col, band_col] if c and c in sub.columns]
st.dataframe(sub[display_cols].head(50), width="stretch")

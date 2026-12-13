import json
from pathlib import Path

import sys
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.models.serving import load_serving_artifacts, predict_live_price
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Airbnb Pricing & Mondrian Conformal Engine", layout="wide")

MODELS_DIR = ROOT / "models"
ASSETS_DIR = ROOT / "assets"


@st.cache_resource
def load_live_model():
    return load_serving_artifacts(MODELS_DIR)


@st.cache_data
def load_artifacts():
    pred_path = MODELS_DIR / "test_listings_enriched.parquet"
    if not pred_path.exists():
        pred_parquets = [p for p in sorted(MODELS_DIR.glob("*.parquet")) if "shap" not in p.name.lower()]
        pred_path = pred_parquets[0]
    df = pd.read_parquet(pred_path)
    shap_path = MODELS_DIR / "test_shap_grouped.parquet"
    shap_df = pd.read_parquet(shap_path) if shap_path.exists() else None
    metrics = json.loads((MODELS_DIR / "all_model_metrics.json").read_text(encoding="utf-8"))
    conformal = json.loads((MODELS_DIR / "conformal_summary.json").read_text(encoding="utf-8"))
    return df, shap_df, metrics, conformal


LIVE_SCHEMA, LIVE_BOOSTER = load_live_model()
df, SHAP_DF, ALL_METRICS, CONF_SUMMARY = load_artifacts()

ALLOWED_MARKETS = LIVE_SCHEMA["allowed_markets"]
ALLOWED_ROOM_TYPES = LIVE_SCHEMA.get("allowed_room_types", ["Entire home/apt", "Private room", "Shared room"])
ALLOWED_PROPERTY_TYPES = LIVE_SCHEMA.get("allowed_property_types", ["Apartment", "House"])

pred_col = "pred_price_usd"
lo_col = "lower_80_usd"
hi_col = "upper_80_usd"
band_col = "band_status"

# Exact JSON-driven headline KPIs
BENCH_MAE = ALL_METRICS["models"]["lgbm_tabular"]["test"]["mae_usd"]
BENCH_COV80 = CONF_SUMMARY["mondrian_coverage"]["80%"]["empirical_coverage"]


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

band_options = ["All Bands"] + sorted(market_df[band_col].dropna().unique().tolist())
selected_band = st.sidebar.selectbox("Conformal Price Band", band_options)

p_min = int(max(0, np.floor(market_df["price_usd"].min()))) if len(market_df) else 0
p_max = int(np.ceil(market_df["price_usd"].max())) if len(market_df) else 500
if p_max <= p_min:
    p_max = p_min + 100
price_range = st.sidebar.slider("Listed Price Range (USD)", p_min, p_max, (p_min, p_max))
min_beds = st.sidebar.slider("Minimum Bedrooms", 0, 5, 0)

sub = market_df.copy()
if selected_band != "All Bands":
    sub = sub[sub[band_col] == selected_band]
sub = sub[(sub["price_usd"] >= price_range[0]) & (sub["price_usd"] <= price_range[1])]
sub = sub[sub["bedrooms"].fillna(0) >= min_beds]

# --- Main Header & JSON-Driven KPIs ---
st.title("Airbnb Pricing Benchmark & Mondrian Conformal Engine")
st.caption(
    "Zero-Leakage Host-Grouped Benchmark (USD) | Tabular LightGBM Selected (Multimodal Gains Non-Significant) | "
    "Per-Market Mondrian Split Conformal Intervals"
)

below_count = int(sub[band_col].astype(str).str.contains("Below", case=False, na=False).sum()) if len(sub) else 0

k1, k2, k3, k4 = st.columns(4)
k1.metric("Matching Listings", f"{len(sub)}")
k2.metric("Below Fair Band (Outliers)", f"{below_count}")
k3.metric("Mondrian 80% Coverage", f"{BENCH_COV80*100:.1f}%")
k4.metric("Best Test MAE (USD)", f"${BENCH_MAE:.2f}")

# --- Interactive Map ---
st.subheader(f"Interactive Listing Map — {selected_market}")
if len(sub) > 0:
    color_map = {
        "Below Fair Band (Potential Deal / Anomaly)": "#00C896",
        "Within Fair Band": "#3B82F6",
        "Above Fair Band (High-Price Outlier)": "#EF4444",
    }
    fig_map = px.scatter_map(
        sub,
        lat="lat",
        lon="lon",
        color=band_col,
        color_discrete_map=color_map,
        hover_name="name",
        hover_data=["price_usd", pred_col, lo_col, hi_col, "room_type", "bedrooms"],
        center={"lat": float(sub["lat"].median()), "lon": float(sub["lon"].median())},
        zoom=10.8,
        map_style="open-street-map",
        height=460,
    )
    fig_map.update_layout(margin={"r": 0, "t": 0, "l": 0, "b": 0})
    st.plotly_chart(fig_map)
else:
    st.info("No listings match the current filters.")

# --- Listing X-Ray (Photo + Fair Band + Top-10 Grouped SHAP Chart) ---
if len(sub) > 0:
    st.subheader("Listing X-Ray & Grouped SHAP Drivers")
    listing_names = sub["name"].fillna("Unnamed Listing").astype(str).tolist()
    chosen_idx = st.selectbox("Inspect a listing from the filtered results", range(len(listing_names)), format_func=lambda i: listing_names[i])
    row = sub.iloc[chosen_idx]
    orig_idx = sub.index[chosen_idx]

    x1, x2 = st.columns([1, 2])
    with x1:
        pic = row.get("picture_url")
        if isinstance(pic, str) and pic.startswith("http"):
            st.image(pic, width="stretch")
        else:
            st.info("No listing photo URL available.")
    with x2:
        st.markdown(f"**{listing_names[chosen_idx]}** — `{row.get('room_type', 'N/A')}` | `{row.get('bedrooms', 'N/A')}` bd")
        xm1, xm2, xm3 = st.columns(3)
        xm1.metric("Listed Price (USD)", f"${float(row['price_usd']):.2f}")
        xm2.metric("Predicted Fair Price", f"${float(row[pred_col]):.2f}")
        xm3.metric("80% Mondrian Band", f"${float(row[lo_col]):.2f} - ${float(row[hi_col]):.2f}")
        st.markdown(f"**Conformal Band:** `{row[band_col]}`")

        if SHAP_DF is not None:
            shap_row = None
            if "listing_id" in row.index and "listing_id" in SHAP_DF.columns:
                matches = SHAP_DF[SHAP_DF["listing_id"] == row["listing_id"]]
                if len(matches) > 0:
                    shap_row = matches.iloc[0]
            elif orig_idx in SHAP_DF.index:
                shap_row = SHAP_DF.loc[orig_idx]

            if shap_row is not None:
                skip_cols = {"listing_id", "market", "name", "sub_split", "price_usd", "base_value_log"}
                num_items = [
                    (col, float(val))
                    for col, val in shap_row.items()
                    if col not in skip_cols and isinstance(val, (int, float, np.floating, np.integer)) and pd.notna(val)
                ]
                if num_items:
                    shap_plot_df = pd.DataFrame(num_items, columns=["Feature Group", "SHAP Impact (log-price)"])
                    shap_plot_df = shap_plot_df.reindex(
                        shap_plot_df["SHAP Impact (log-price)"].abs().sort_values(ascending=True).index
                    ).tail(10)
                    shap_plot_df["Direction"] = np.where(shap_plot_df["SHAP Impact (log-price)"] >= 0, "Increases Price", "Decreases Price")
                    fig_shap = px.bar(
                        shap_plot_df,
                        x="SHAP Impact (log-price)",
                        y="Feature Group",
                        color="Direction",
                        orientation="h",
                        color_discrete_map={"Increases Price": "#00C896", "Decreases Price": "#EF4444"},
                        height=280,
                    )
                    fig_shap.update_layout(margin={"r": 10, "t": 10, "l": 10, "b": 10}, showlegend=False)
                    st.plotly_chart(fig_shap)
                    st.caption("Top 10 grouped SHAP drivers (lgbm_multimodal diagnostic model, log-price scale).")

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
    }, LIVE_SCHEMA, LIVE_BOOSTER)
    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted Nightly Price (USD)", f"${res['predicted_price_usd']:.2f}")
    m2.metric("80% Mondrian Band (USD)", f"${res['interval_80_usd'][0]:.2f} - ${res['interval_80_usd'][1]:.2f}")
    m3.metric("90% Mondrian Band (USD)", f"${res['interval_90_usd'][0]:.2f} - ${res['interval_90_usd'][1]:.2f}")
    lm = LIVE_SCHEMA["live_test_metrics"]
    st.info("Note: Trained on a historical static Airbnb snapshot (`MongoDB/airbnb_embeddings`) with fixed approximate FX rates; treat estimates as historical benchmarks rather than live 2026 market prices.")
    st.caption(
        f"Serving model ({lm['n_features']} features) | Unseen Test Log-RMSE: {lm['log_rmse']} | "
        f"MAE: ${lm['mae_usd']} | Self-calibrated Mondrian 80% coverage: {lm['mondrian_cov_80']*100:.1f}%"
    )

# --- Rich Benchmark, Bootstrap & Per-Market Conformal Drawer ---
with st.expander("10-Model Benchmark, Bootstrap CIs & Per-Market Coverage", expanded=False):
    t1, t2, t3 = st.tabs(["10-Model Ablation (Unseen Test)", "Paired 95% Bootstrap CIs", "Per-Market Coverage & Charts"])
    with t1:
        ablation_rows = [
            {"model": model_name, **splits["test"]}
            for model_name, splits in ALL_METRICS["models"].items()
            if isinstance(splits, dict) and "test" in splits
        ]
        ablation_df = pd.DataFrame(ablation_rows).sort_values("log_rmse").reset_index(drop=True)
        st.dataframe(ablation_df, width="stretch")
        if (ASSETS_DIR / "model_ablation.png").exists():
            st.image(str(ASSETS_DIR / "model_ablation.png"), width="stretch")
    with t2:
        boot_df = pd.DataFrame.from_dict(ALL_METRICS["bootstrap_significance"], orient="index")
        boot_df.index.name = "Comparison"
        st.dataframe(boot_df.reset_index(), width="stretch")
    with t3:
        per_mkt = CONF_SUMMARY["per_market_coverage_80"]
        if isinstance(per_mkt, dict):
            pm_df = pd.DataFrame.from_dict(per_mkt, orient="index").reset_index().rename(columns={"index": "market"})
        else:
            pm_df = pd.DataFrame(per_mkt)
        st.dataframe(pm_df, width="stretch")
        c_img1, c_img2 = st.columns(2)
        if (ASSETS_DIR / "conditional_coverage.png").exists():
            c_img1.image(str(ASSETS_DIR / "conditional_coverage.png"), width="stretch")
        if (ASSETS_DIR / "conformal_coverage.png").exists():
            c_img2.image(str(ASSETS_DIR / "conformal_coverage.png"), width="stretch")

# --- Filtered Listings Table ---
st.subheader("Filtered Listings")
display_cols = ["name", "market", "room_type", "bedrooms", "price_usd", pred_col, lo_col, hi_col, band_col]
st.dataframe(sub[display_cols].head(50), width="stretch")

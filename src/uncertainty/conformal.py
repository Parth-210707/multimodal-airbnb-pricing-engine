"""
Step 5: Split Conformal Prediction (80% & 90% Fair-Price Intervals),
Hidden-Deal / Overpriced Tagging, Error Analysis, and Clean Visualization Charts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.models.baselines import load_config


def compute_conformal_quantile(residuals: np.ndarray, alpha: float) -> float:
    """Finite-sample Split Conformal quantile: ceil((n + 1) * (1 - alpha)) / n."""
    n = len(residuals)
    if n == 0:
        raise ValueError("Calibration residuals cannot be empty.")
    level = min(np.ceil((n + 1) * (1.0 - alpha)) / n, 1.0)
    return float(np.quantile(residuals, level, method="higher"))


def tag_deal(price: float, lower: float, upper: float) -> str:
    if price < lower:
        return "Underpriced Hidden Gem"
    if price > upper:
        return "Overpriced Listing"
    return "Fairly Priced"


def make_charts(
    all_metrics: dict[str, Any],
    test_df: pd.DataFrame,
    conformal_summary: dict[str, Any],
    assets_dir: Path,
) -> None:
    assets_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    # 1. Model Ablation Comparison Chart (Test Log-RMSE)
    label_map = {
        "ridge_tabular": "Ridge (Tabular Only)",
        "pytorch_multimodal_attn": "PyTorch 3-Branch Attention",
        "lgbm_tab_text": "LightGBM (Tabular + Text)",
        "lgbm_tab_image": "LightGBM (Tabular + Image)",
        "lgbm_tabular": "LightGBM (Tabular Only)",
        "lgbm_multimodal": "LightGBM (Full Multimodal)",
        "hybrid_ensemble": "Hybrid Ensemble (PyTorch + LGBM)",
    }
    rows = []
    for key, val in all_metrics.items():
        rows.append(
            {
                "label": label_map.get(key, key),
                "log_rmse": val["test"]["log_rmse"],
                "r2_log": val["test"]["r2_log"],
                "is_best": key == "hybrid_ensemble",
            }
        )
    mdf = pd.DataFrame(rows).sort_values("log_rmse", ascending=False)

    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=160)
    colors = ["#0f766e" if b else "#64748b" for b in mdf["is_best"]]
    bars = ax.barh(mdf["label"], mdf["log_rmse"], color=colors, height=0.62)
    ax.set_xlabel("Test Log-RMSE (Lower is Better)", fontsize=10, fontweight="bold")
    ax.set_title("Multimodal Ablation Study on Unseen Host-Grouped Test Split (N = 891)", fontsize=11.5, fontweight="bold", pad=12)
    ax.set_xlim(0.42, max(mdf["log_rmse"]) + 0.032)

    for bar, r2 in zip(bars, mdf["r2_log"]):
        w = bar.get_width()
        ax.text(w + 0.002, bar.get_y() + bar.get_height() / 2, f"{w:.4f} (R2={r2:.3f})", va="center", fontsize=8.8)

    plt.tight_layout()
    plt.savefig(assets_dir / "model_ablation.png", dpi=160)
    plt.close()

    # 2. Conformal Fair-Price Intervals vs Actual Listed Price (Sorted Sample)
    sample = test_df.sort_values("pred_price").iloc[::10].reset_index(drop=True)
    x = np.arange(len(sample))

    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=160)
    ax.fill_between(
        x,
        sample["lower_90"],
        sample["upper_90"],
        color="#bfdbfe",
        alpha=0.45,
        label=f"90% Conformal Band (Actual Coverage: {conformal_summary['coverage']['90%']['empirical_coverage']*100:.1f}%)",
    )
    ax.fill_between(
        x,
        sample["lower_80"],
        sample["upper_80"],
        color="#60a5fa",
        alpha=0.45,
        label=f"80% Conformal Band (Actual Coverage: {conformal_summary['coverage']['80%']['empirical_coverage']*100:.1f}%)",
    )
    ax.plot(x, sample["pred_price"], color="#1d4ed8", linewidth=1.8, label="Hybrid Multimodal Prediction")
    ax.scatter(x, sample["price"], color="#111827", s=16, zorder=4, alpha=0.8, label="Actual Listed Price")

    ax.set_xlabel("Test Listings (Sorted by Predicted Fair Price)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Nightly Price (Local Listed Currency)", fontsize=10, fontweight="bold")
    ax.set_title("Split Conformal Prediction Intervals vs Actual Listed Prices", fontsize=11.5, fontweight="bold", pad=12)
    ax.set_ylim(0, min(1100, float(sample["upper_90"].quantile(0.96)) * 1.15))
    ax.legend(loc="upper left", frameon=True, fontsize=8.5)

    plt.tight_layout()
    plt.savefig(assets_dir / "conformal_coverage.png", dpi=160)
    plt.close()

    # 3. Deal Distribution Across Top 8 Markets
    top_markets = test_df["market"].value_counts().head(8).index.tolist()
    sub = test_df[test_df["market"].isin(top_markets)]
    ct = pd.crosstab(sub["market"], sub["deal_label"])
    for col in ["Underpriced Hidden Gem", "Fairly Priced", "Overpriced Listing"]:
        if col not in ct.columns:
            ct[col] = 0
    ct = ct[["Underpriced Hidden Gem", "Fairly Priced", "Overpriced Listing"]].loc[top_markets]

    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=160)
    ct.plot(
        kind="bar",
        stacked=True,
        ax=ax,
        color=["#10b981", "#3b82f6", "#ef4444"],
        width=0.68,
    )
    ax.set_xlabel("Market", fontsize=10, fontweight="bold")
    ax.set_ylabel("Number of Test Listings", fontsize=10, fontweight="bold")
    ax.set_title("Deal Classification Across Top Markets (80% Conformal Fair-Price Band)", fontsize=11.5, fontweight="bold", pad=12)
    ax.tick_params(axis="x", rotation=25)
    ax.legend(title="AI Deal Verdict", frameon=True, fontsize=8.5)

    plt.tight_layout()
    plt.savefig(assets_dir / "deal_distribution.png", dpi=160)
    plt.close()


def run_conformal_and_deals(config_path: str = "configs/config.yaml") -> dict[str, Any]:
    cfg = load_config(config_path)
    alphas = [float(a) for a in cfg["conformal"]["alphas"]]

    data_dir = Path("data")
    models_dir = Path("models")
    assets_dir = Path("assets")

    df = pd.read_parquet(data_dir / "listings_processed.parquet")
    cal_preds = pd.read_parquet(models_dir / "multimodal_preds_cal.parquet")
    test_preds = pd.read_parquet(models_dir / "multimodal_preds_test.parquet")
    with open(models_dir / "all_model_metrics.json", "r", encoding="utf-8") as f:
        all_metrics = json.load(f)

    # Compute non-conformity scores strictly on untouched calibration split
    cal_residuals = np.abs(
        cal_preds["y_true_log"].to_numpy() - cal_preds["pred_hybrid_ensemble"].to_numpy()
    )

    test_meta = df.loc[df["split"] == "test"].reset_index(drop=True)
    # Align strictly on listing_id
    enriched = test_meta.merge(test_preds, on="listing_id", how="inner")
    assert len(enriched) == len(test_meta), "Row alignment mismatch on test split!"

    pred_log = enriched["pred_hybrid_ensemble"].to_numpy()
    y_true = enriched["price"].to_numpy()
    enriched["pred_price"] = np.clip(np.expm1(pred_log), 1.0, None)
    enriched["pred_tabular_price"] = np.clip(np.expm1(enriched["pred_lgbm_tabular"].to_numpy()), 1.0, None)
    enriched["pct_diff_from_fair"] = (
        (enriched["price"] - enriched["pred_price"]) / np.maximum(enriched["pred_price"], 1.0) * 100.0
    )

    coverage_report: dict[str, Any] = {}
    for alpha in alphas:
        target_cov = int(round((1.0 - alpha) * 100))
        q = compute_conformal_quantile(cal_residuals, alpha=alpha)
        lower = np.clip(np.expm1(pred_log - q), 1.0, None)
        upper = np.clip(np.expm1(pred_log + q), 1.0, None)

        enriched[f"lower_{target_cov}"] = np.round(lower, 2)
        enriched[f"upper_{target_cov}"] = np.round(upper, 2)

        covered = (y_true >= lower) & (y_true <= upper)
        emp_cov = float(np.mean(covered))
        median_width = float(np.median(upper - lower))

        coverage_report[f"{target_cov}%"] = {
            "target_coverage": round(1.0 - alpha, 2),
            "empirical_coverage": round(emp_cov, 4),
            "conformal_q_log": round(q, 4),
            "median_interval_width_local": round(median_width, 2),
        }

    # Tag every test listing using 80% Conformal Fair-Price Band
    enriched["deal_label"] = [
        tag_deal(p, lo, hi)
        for p, lo, hi in zip(enriched["price"], enriched["lower_80"], enriched["upper_80"])
    ]

    # Save enriched test table for Streamlit & FastAPI
    keep_cols = [
        "listing_id",
        "name",
        "description",
        "picture_url",
        "market",
        "country",
        "lat",
        "lon",
        "property_type",
        "room_type",
        "accommodates",
        "bedrooms",
        "beds",
        "bathrooms",
        "minimum_nights",
        "number_of_reviews",
        "review_score",
        "cleaning_fee",
        "amenity_count",
        "has_wifi",
        "has_ac",
        "has_kitchen",
        "has_pool",
        "has_parking",
        "dist_to_center_km",
        "price",
        "pred_price",
        "pred_tabular_price",
        "lower_80",
        "upper_80",
        "lower_90",
        "upper_90",
        "pct_diff_from_fair",
        "deal_label",
        "attn_tabular",
        "attn_text",
        "attn_image",
    ]
    enriched = enriched[keep_cols].copy()
    enriched.to_parquet(models_dir / "test_listings_enriched.parquet", index=False)

    deal_counts = {k: int(v) for k, v in enriched["deal_label"].value_counts().items()}
    top_gems = (
        enriched[enriched["deal_label"] == "Underpriced Hidden Gem"]
        .sort_values("pct_diff_from_fair")
        .head(3)[["listing_id", "market", "name", "price", "pred_price", "lower_80", "pct_diff_from_fair"]]
        .to_dict(orient="records")
    )
    top_overpriced = (
        enriched[enriched["deal_label"] == "Overpriced Listing"]
        .sort_values("pct_diff_from_fair", ascending=False)
        .head(3)[["listing_id", "market", "name", "price", "pred_price", "upper_80", "pct_diff_from_fair"]]
        .to_dict(orient="records")
    )

    summary = {
        "n_calibration": int(len(cal_residuals)),
        "n_test": int(len(enriched)),
        "coverage": coverage_report,
        "deal_counts": deal_counts,
        "sample_hidden_gems": top_gems,
        "sample_overpriced": top_overpriced,
    }
    with open(models_dir / "conformal_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    make_charts(all_metrics, enriched, summary, assets_dir)

    print("\n=== SPLIT CONFORMAL COVERAGE REPORT (UNSEEN TEST SPLIT) ===")
    print(json.dumps(coverage_report, indent=2))
    print("\n=== DEAL DISTRIBUTION (80% BAND) ===")
    print(json.dumps(deal_counts, indent=2))
    print("\nCharts saved to assets/: model_ablation.png, conformal_coverage.png, deal_distribution.png")
    return summary


if __name__ == "__main__":
    run_conformal_and_deals()
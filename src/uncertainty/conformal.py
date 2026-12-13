"""
V2 Uncertainty & Outlier Engine:
- Uses winning model (lgbm_tabular) on untouched 894-row calibration split
- Computes BOTH Global Conformal AND Market-Conditional (Mondrian) Conformal intervals
- Reports empirical overall & per-market conditional coverage on unseen test split
- Saves enriched USD test table + 3 clean charts (ablation, conformal, conditional coverage)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml


def load_config(config_path: str = "configs/config.yaml") -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_conformal_quantile(residuals: np.ndarray, alpha: float) -> float:
    """Finite-sample Split Conformal quantile: ceil((n + 1) * (1 - alpha)) / n."""
    n = len(residuals)
    if n == 0:
        raise ValueError("Calibration residuals cannot be empty.")
    r = np.sort(np.asarray(residuals, dtype=float))
    k = min(n, int(np.ceil((n + 1) * (1.0 - alpha))))
    return float(r[k - 1])


def compute_mondrian_quantiles(
    cal_residuals: np.ndarray,
    cal_markets: np.ndarray,
    alpha: float,
    min_market_size: int = 25,
) -> tuple[float, dict[str, float]]:
    """Per-market Split Conformal quantiles with global fallback for small markets."""
    global_q = compute_conformal_quantile(cal_residuals, alpha=alpha)
    market_q: dict[str, float] = {}
    for mkt in sorted(set(cal_markets)):
        mask = cal_markets == mkt
        if int(mask.sum()) >= min_market_size:
            market_q[str(mkt)] = round(compute_conformal_quantile(cal_residuals[mask], alpha=alpha), 4)
        else:
            market_q[str(mkt)] = round(global_q, 4)
    return round(global_q, 4), market_q


def tag_price_band(price_usd: float, lower_usd: float, upper_usd: float) -> str:
    if price_usd < lower_usd:
        return "Below Fair Band (Potential Deal / Anomaly)"
    if price_usd > upper_usd:
        return "Above Fair Band (High-Price Outlier)"
    return "Within Fair Band"


def make_charts(
    all_metrics: dict[str, Any],
    test_df: pd.DataFrame,
    conformal_summary: dict[str, Any],
    assets_dir: Path,
) -> None:
    assets_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    # 1. Full Model Ablation Chart
    label_map = {
        "ridge_tabular": "Ridge (Tabular Only)",
        "pytorch_multimodal_net": "PyTorch 3-Branch Multimodal",
        "pytorch_tabular_mlp": "PyTorch Tabular MLP (Control)",
        "lgbm_tabular_no_cleaning_fee": "LightGBM Tabular (No Cleaning Fee)",
        "lgbm_tab_text": "LightGBM (Tabular + Text SVD)",
        "lgbm_tab_image": "LightGBM (Tabular + Image SVD)",
        "multimodal_hybrid_ensemble": "Multimodal Hybrid Ensemble",
        "lgbm_multimodal": "LightGBM (Full Multimodal SVD)",
        "tabular_control_ensemble": "Tabular Control Ensemble",
        "lgbm_tabular": "LightGBM (Tabular Only - Best)",
    }
    models_dict = all_metrics["models"]
    rows = [
        {
            "label": label_map.get(k, k),
            "log_rmse": v["test"]["log_rmse"],
            "r2_log": v["test"]["r2_log"],
            "is_best": k == "lgbm_tabular",
        }
        for k, v in models_dict.items()
    ]
    mdf = pd.DataFrame(rows).sort_values("log_rmse", ascending=False)

    fig, ax = plt.subplots(figsize=(9.8, 5.2), dpi=160)
    colors = ["#0f766e" if b else "#64748b" for b in mdf["is_best"]]
    bars = ax.barh(mdf["label"], mdf["log_rmse"], color=colors, height=0.62)
    ax.set_xlabel("Test Log-RMSE in USD (Lower is Better)", fontsize=10, fontweight="bold")
    ax.set_title("Multimodal vs. Tabular Ablation on Host-Grouped Test Split (N = 878, USD)", fontsize=11.2, fontweight="bold", pad=12)
    ax.set_xlim(0.42, max(mdf["log_rmse"]) + 0.045)
    for bar, r2 in zip(bars, mdf["r2_log"]):
        w = bar.get_width()
        ax.text(w + 0.002, bar.get_y() + bar.get_height() / 2, f"{w:.4f} (R2={r2:.3f})", va="center", fontsize=8.4)
    plt.tight_layout()
    plt.savefig(assets_dir / "model_ablation.png", dpi=160)
    plt.close()

    # 2. Mondrian Conformal Prediction Intervals vs Actual USD Price
    sample = test_df.sort_values("pred_price_usd").iloc[::10].reset_index(drop=True)
    x = np.arange(len(sample))
    cov80 = conformal_summary["mondrian_coverage"]["80%"]["empirical_coverage"] * 100
    cov90 = conformal_summary["mondrian_coverage"]["90%"]["empirical_coverage"] * 100

    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=160)
    ax.fill_between(x, sample["lower_90_usd"], sample["upper_90_usd"], color="#bfdbfe", alpha=0.45, label=f"90% Mondrian Band (Test Coverage: {cov90:.1f}%)")
    ax.fill_between(x, sample["lower_80_usd"], sample["upper_80_usd"], color="#60a5fa", alpha=0.45, label=f"80% Mondrian Band (Test Coverage: {cov80:.1f}%)")
    ax.plot(x, sample["pred_price_usd"], color="#1d4ed8", linewidth=1.8, label="Predicted Fair Price (USD)")
    ax.scatter(x, sample["price_usd"], color="#111827", s=16, zorder=4, alpha=0.8, label="Actual Listed Price (USD)")
    ax.set_xlabel("Test Listings (Sorted by Predicted Fair Price)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Nightly Price (Approximate USD)", fontsize=10, fontweight="bold")
    ax.set_title("Market-Conditional (Mondrian) Conformal Bands vs Actual Prices (USD)", fontsize=11.2, fontweight="bold", pad=12)
    ax.set_ylim(0, min(700, float(sample["upper_90_usd"].quantile(0.95)) * 1.15))
    ax.legend(loc="upper left", frameon=True, fontsize=8.5)
    plt.tight_layout()
    plt.savefig(assets_dir / "conformal_coverage.png", dpi=160)
    plt.close()

    # 3. Global vs. Mondrian Per-Market Conditional Coverage (80% Target)
    pm = pd.DataFrame(conformal_summary["per_market_coverage_80"])
    pm = pm[pm["n_test"] >= 20].sort_values("n_test", ascending=False)
    x_pos = np.arange(len(pm))
    width = 0.36

    fig, ax = plt.subplots(figsize=(9.8, 4.8), dpi=160)
    ax.bar(x_pos - width / 2, pm["global_cov_80"] * 100, width=width, label="Global Conformal", color="#94a3b8")
    ax.bar(x_pos + width / 2, pm["mondrian_cov_80"] * 100, width=width, label="Mondrian (Market-Wise) Conformal", color="#0f766e")
    ax.axhline(80.0, color="#dc2626", linestyle="--", linewidth=1.4, label="Target 80% Coverage")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(pm["market"], rotation=25, ha="right")
    ax.set_ylabel("Empirical Test Coverage (%)", fontsize=10, fontweight="bold")
    ax.set_title("Conditional 80% Coverage by Market: Global vs. Mondrian Conformal", fontsize=11.2, fontweight="bold", pad=12)
    ax.set_ylim(40, 105)
    ax.legend(frameon=True, fontsize=8.5)
    plt.tight_layout()
    plt.savefig(assets_dir / "conditional_coverage.png", dpi=160)
    plt.close()


def run_conformal_and_deals(config_path: str = "configs/config.yaml") -> dict[str, Any]:
    cfg = load_config(config_path)
    alphas = [float(a) for a in cfg["conformal"]["alphas"]]
    min_mkt_cal = int(cfg["conformal"]["min_market_cal_size"])

    data_dir = Path(cfg["project"]["data_dir"])
    models_dir = Path(cfg["project"]["models_dir"])
    assets_dir = Path(cfg["project"]["assets_dir"])

    df = pd.read_parquet(data_dir / "listings_processed.parquet")
    cal_preds = pd.read_parquet(models_dir / "multimodal_preds_cal.parquet")
    test_preds = pd.read_parquet(models_dir / "multimodal_preds_test.parquet")
    with open(models_dir / "all_model_metrics.json", "r", encoding="utf-8") as f:
        all_metrics = json.load(f)

    # Align cal & test metadata cleanly on listing_id
    cal_meta = df.loc[df["sub_split"] == "cal", ["listing_id", "market"]].merge(cal_preds, on="listing_id", how="inner")
    test_meta = df.loc[df["sub_split"] == "test"].reset_index(drop=True)
    enriched = test_meta.merge(test_preds, on="listing_id", how="inner")
    assert len(enriched) == len(test_meta), "Row alignment mismatch on test split!"

    # Primary model = winning model (lgbm_tabular)
    cal_residuals = np.abs(cal_meta["y_true_log"].to_numpy() - cal_meta["pred_lgbm_tabular"].to_numpy())
    cal_markets = cal_meta["market"].to_numpy()

    pred_log = enriched["pred_lgbm_tabular"].to_numpy()
    y_true_usd = enriched["price_usd"].to_numpy()
    test_markets = enriched["market"].to_numpy()

    enriched["pred_price_usd"] = np.clip(np.expm1(pred_log), 1.0, None)
    enriched["pred_multimodal_usd"] = np.clip(np.expm1(enriched["pred_multimodal_hybrid_ensemble"].to_numpy()), 1.0, None)
    enriched["pct_diff_from_fair"] = (
        (enriched["price_usd"] - enriched["pred_price_usd"]) / np.maximum(enriched["pred_price_usd"], 1.0) * 100.0
    )

    global_report: dict[str, Any] = {}
    mondrian_report: dict[str, Any] = {}
    mondrian_q_tables: dict[str, dict[str, float]] = {}

    for alpha in alphas:
        cov_pct = int(round((1.0 - alpha) * 100))
        global_q, mkt_q_map = compute_mondrian_quantiles(cal_residuals, cal_markets, alpha=alpha, min_market_size=min_mkt_cal)
        mondrian_q_tables[f"{cov_pct}%"] = {"global_fallback": global_q, "by_market": mkt_q_map}

        # Global intervals
        g_lo = np.clip(np.expm1(pred_log - global_q), 1.0, None)
        g_hi = np.clip(np.expm1(pred_log + global_q), 1.0, None)
        g_cov = float(np.mean((y_true_usd >= g_lo) & (y_true_usd <= g_hi)))
        global_report[f"{cov_pct}%"] = {
            "target_coverage": round(1.0 - alpha, 2),
            "empirical_coverage": round(g_cov, 4),
            "conformal_q_log": global_q,
            "median_width_usd": round(float(np.median(g_hi - g_lo)), 2),
            "median_upper_lower_ratio": round(float(np.median(g_hi / np.maximum(g_lo, 1.0))), 2),
        }

        # Mondrian (Market-Conditional) intervals
        q_vec = np.array([mkt_q_map.get(str(m), global_q) for m in test_markets], dtype=float)
        m_lo = np.clip(np.expm1(pred_log - q_vec), 1.0, None)
        m_hi = np.clip(np.expm1(pred_log + q_vec), 1.0, None)
        m_cov = float(np.mean((y_true_usd >= m_lo) & (y_true_usd <= m_hi)))
        mondrian_report[f"{cov_pct}%"] = {
            "target_coverage": round(1.0 - alpha, 2),
            "empirical_coverage": round(m_cov, 4),
            "median_width_usd": round(float(np.median(m_hi - m_lo)), 2),
            "median_upper_lower_ratio": round(float(np.median(m_hi / np.maximum(m_lo, 1.0))), 2),
        }

        enriched[f"global_lower_{cov_pct}_usd"] = np.round(g_lo, 2)
        enriched[f"global_upper_{cov_pct}_usd"] = np.round(g_hi, 2)
        enriched[f"lower_{cov_pct}_usd"] = np.round(m_lo, 2)
        enriched[f"upper_{cov_pct}_usd"] = np.round(m_hi, 2)

    # Per-market conditional coverage comparison at 80%
    per_market_rows = []
    for mkt, grp in enriched.groupby("market"):
        g_ok = ((grp["price_usd"] >= grp["global_lower_80_usd"]) & (grp["price_usd"] <= grp["global_upper_80_usd"])).mean()
        m_ok = ((grp["price_usd"] >= grp["lower_80_usd"]) & (grp["price_usd"] <= grp["upper_80_usd"])).mean()
        per_market_rows.append(
            {
                "market": str(mkt),
                "n_test": int(len(grp)),
                "global_cov_80": round(float(g_ok), 4),
                "mondrian_cov_80": round(float(m_ok), 4),
            }
        )
    per_market_rows.sort(key=lambda r: r["n_test"], reverse=True)

    enriched["band_status"] = [
        tag_price_band(p, lo, hi)
        for p, lo, hi in zip(enriched["price_usd"], enriched["lower_80_usd"], enriched["upper_80_usd"])
    ]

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
        "cleaning_fee_usd",
        "amenity_count",
        "has_wifi",
        "has_ac",
        "has_kitchen",
        "has_pool",
        "has_parking",
        "dist_to_center_km",
        "price_local",
        "price_usd",
        "pred_price_usd",
        "pred_multimodal_usd",
        "lower_80_usd",
        "upper_80_usd",
        "lower_90_usd",
        "upper_90_usd",
        "pct_diff_from_fair",
        "band_status",
    ]
    enriched = enriched[keep_cols].copy()
    enriched.to_parquet(models_dir / "test_listings_enriched.parquet", index=False)

    status_counts = {k: int(v) for k, v in enriched["band_status"].value_counts().items()}
    summary = {
        "primary_model": "lgbm_tabular",
        "n_calibration_untouched": int(len(cal_residuals)),
        "n_test": int(len(enriched)),
        "global_coverage": global_report,
        "mondrian_coverage": mondrian_report,
        "mondrian_quantiles": mondrian_q_tables,
        "per_market_coverage_80": per_market_rows,
        "band_status_counts": status_counts,
    }
    with open(models_dir / "conformal_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    make_charts(all_metrics, enriched, summary, assets_dir)

    print("\n=== MONDRIAN vs GLOBAL CONFORMAL COVERAGE (UNSEEN TEST) ===")
    print("Global:", json.dumps(global_report, indent=2))
    print("Mondrian:", json.dumps(mondrian_report, indent=2))
    print("\n=== PER-MARKET 80% COVERAGE ===")
    print(pd.DataFrame(per_market_rows).to_string(index=False))
    print("\n=== PRICE-BAND OUTLIER COUNTS ===")
    print(json.dumps(status_counts, indent=2))
    return summary


if __name__ == "__main__":
    run_conformal_and_deals()
import json
from pathlib import Path
import yaml
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score


def finite_sample_quantile(residuals: np.ndarray, alpha: float) -> float:
    n = len(residuals)
    if n == 0:
        raise ValueError("Calibration residuals cannot be empty.")
    level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(residuals, level, method="higher"))


def main() -> None:
    with open("configs/config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    parquet_candidates = sorted(Path("data").rglob("*.parquet"))
    if not parquet_candidates:
        raise FileNotFoundError("No parquet file found under data/. Run `python -m src.data.prepare_data` first.")
    data_path = parquet_candidates[0]

    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    df = pd.read_parquet(data_path)

    candidate_num = [
        "accommodates", "bedrooms", "beds", "bathrooms", "review_score",
        "cleaning_fee_usd", "num_amenities", "amenities_count",
    ]
    num_cols = []
    for c in candidate_num:
        if c in df.columns and c not in num_cols:
            if c == "amenities_count" and "num_amenities" in num_cols:
                continue
            num_cols.append(c)

    cat_cols = [c for c in ["market", "room_type", "property_type"] if c in df.columns]

    train_fit = df[df["sub_split"] == "train_fit"].copy()
    train_val = df[df["sub_split"] == "train_val"].copy()
    cal_df = df[df["sub_split"] == "cal"].copy()
    test_df = df[df["sub_split"] == "test"].copy()

    medians = {c: float(train_fit[c].median()) for c in num_cols}
    categories = {c: sorted(train_fit[c].dropna().astype(str).unique().tolist()) for c in cat_cols}

    def encode_frame(frame: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=frame.index)
        for c in num_cols:
            out[c] = pd.to_numeric(frame[c], errors="coerce").fillna(medians[c]).astype(float)
        for c in cat_cols:
            vals = frame[c].fillna("Other").astype(str)
            for cat in categories[c]:
                out[f"{c}__{cat}"] = (vals == cat).astype(float)
        return out

    X_tr, y_tr = encode_frame(train_fit), np.log1p(train_fit["price_usd"].values)
    X_va, y_va = encode_frame(train_val), np.log1p(train_val["price_usd"].values)
    X_cal, y_cal = encode_frame(cal_df), np.log1p(cal_df["price_usd"].values)
    X_te, y_te = encode_frame(test_df), np.log1p(test_df["price_usd"].values)

    lgb_cfg = cfg.get("baselines", {}).get("lgbm", {})
    model = lgb.LGBMRegressor(
        n_estimators=lgb_cfg.get("n_estimators", 600),
        learning_rate=lgb_cfg.get("learning_rate", 0.03),
        num_leaves=lgb_cfg.get("num_leaves", 31),
        subsample=lgb_cfg.get("subsample", 0.8),
        colsample_bytree=lgb_cfg.get("colsample_bytree", 0.8),
        min_child_samples=lgb_cfg.get("min_child_samples", 20),
        random_state=42,
        verbosity=-1,
    )
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_va, y_va)],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    model.booster_.save_model(str(models_dir / "live_lgbm_model.txt"))

    cal_res = np.abs(y_cal - model.predict(X_cal))
    global_q_80 = finite_sample_quantile(cal_res, 0.20)
    global_q_90 = finite_sample_quantile(cal_res, 0.10)

    min_cal_n = int(cfg.get("conformal", {}).get("min_market_cal_size", 25))
    mondrian_q_80, mondrian_q_90 = {}, {}
    for mkt, grp in cal_df.groupby("market"):
        pos = cal_df.index.get_indexer(grp.index)
        if len(pos) >= min_cal_n:
            mondrian_q_80[str(mkt)] = round(finite_sample_quantile(cal_res[pos], 0.20), 6)
            mondrian_q_90[str(mkt)] = round(finite_sample_quantile(cal_res[pos], 0.10), 6)
        else:
            mondrian_q_80[str(mkt)] = round(global_q_80, 6)
            mondrian_q_90[str(mkt)] = round(global_q_90, 6)

    te_pred_log = model.predict(X_te)
    te_pred_usd = np.expm1(te_pred_log)
    te_true_usd = test_df["price_usd"].values
    te_res = np.abs(y_te - te_pred_log)

    te_q80_mond = np.array([mondrian_q_80.get(str(m), global_q_80) for m in test_df["market"]])
    te_q90_mond = np.array([mondrian_q_90.get(str(m), global_q_90) for m in test_df["market"]])

    per_market = {}
    for mkt, grp in test_df.groupby("market"):
        pos = test_df.index.get_indexer(grp.index)
        per_market[str(mkt)] = {
            "n_test": int(len(pos)),
            "mondrian_cov_80": round(float(np.mean(te_res[pos] <= te_q80_mond[pos])), 4),
        }

    lo_80 = np.expm1(te_pred_log - te_q80_mond)
    hi_80 = np.expm1(te_pred_log + te_q80_mond)
    live_metrics = {
        "n_features": int(X_tr.shape[1]),
        "log_rmse": round(float(root_mean_squared_error(y_te, te_pred_log)), 4),
        "rmse_usd": round(float(root_mean_squared_error(te_true_usd, te_pred_usd)), 2),
        "mae_usd": round(float(mean_absolute_error(te_true_usd, te_pred_usd)), 2),
        "r2_log": round(float(r2_score(y_te, te_pred_log)), 4),
        "global_cov_80": round(float(np.mean(te_res <= global_q_80)), 4),
        "mondrian_cov_80": round(float(np.mean(te_res <= te_q80_mond)), 4),
        "mondrian_cov_90": round(float(np.mean(te_res <= te_q90_mond)), 4),
        "median_upper_lower_ratio_80": round(float(np.median(hi_80 / np.maximum(lo_80, 1e-6))), 2),
        "per_market_80": per_market,
    }

    schema = {
        "model_type": "live_lgbm_serving",
        "numeric_features": num_cols,
        "categorical_features": cat_cols,
        "feature_names": list(X_tr.columns),
        "medians": medians,
        "categories": categories,
        "allowed_markets": categories.get("market", []),
        "allowed_room_types": categories.get("room_type", []),
        "allowed_property_types": categories.get("property_type", []),
        "conformal_calibration_source": "live_lgbm_serving_cal_residuals",
        "min_cal_n_for_mondrian": min_cal_n,
        "global_q_80": round(global_q_80, 6),
        "global_q_90": round(global_q_90, 6),
        "mondrian_q_80": mondrian_q_80,
        "mondrian_q_90": mondrian_q_90,
        "live_test_metrics": live_metrics,
    }
    with open(models_dir / "live_model_schema.json", "w", encoding="utf-8") as f:
        json.dump(schema, f, indent=2)


if __name__ == "__main__":
    main()

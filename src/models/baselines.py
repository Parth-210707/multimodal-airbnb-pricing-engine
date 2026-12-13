"""
V2 Baselines & Modality Ablation:
- ALL preprocessing, SVD, and LightGBM early stopping run strictly on train_fit / train_val
- Calibration split (`cal`) is 100% UNTOUCHED
- Includes cleaning_fee ablation and saves cross-version LightGBM text booster + metadata for live /predict
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", message="X does not have valid feature names")

NUMERIC_COLS_BASE = [
    "accommodates",
    "bedrooms",
    "beds",
    "bathrooms",
    "minimum_nights",
    "number_of_reviews",
    "review_score",
    "guests_included",
    "host_is_superhost",
    "host_listings_count",
    "amenity_count",
    "has_wifi",
    "has_ac",
    "has_kitchen",
    "has_pool",
    "has_parking",
    "desc_word_count",
    "beds_per_bedroom",
    "accommodates_per_bedroom",
    "dist_to_center_km",
    "lat",
    "lon",
]

NUMERIC_COLS = NUMERIC_COLS_BASE + ["cleaning_fee_usd"]

CATEGORICAL_COLS = [
    "market",
    "property_type",
    "room_type",
    "bed_type",
    "cancellation_policy",
]


def load_config(config_path: str = "configs/config.yaml") -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_metrics(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> dict[str, float]:
    y_true = np.expm1(y_true_log)
    y_pred = np.clip(np.expm1(y_pred_log), 1.0, None)
    return {
        "log_rmse": round(float(np.sqrt(mean_squared_error(y_true_log, y_pred_log))), 4),
        "rmse_usd": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 2),
        "mae_usd": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "r2_log": round(float(r2_score(y_true_log, y_pred_log)), 4),
        "r2_price": round(float(r2_score(y_true, y_pred)), 4),
        "mape_pct": round(float(np.mean(np.abs((y_true - y_pred) / np.maximum(y_true, 1.0))) * 100.0), 2),
    }


def build_tabular_preprocessor(num_cols: list[str] | None = None) -> ColumnTransformer:
    cols = num_cols if num_cols is not None else NUMERIC_COLS
    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, cols),
            ("cat", cat_pipe, CATEGORICAL_COLS),
        ],
        remainder="drop",
    )


def get_grouped_feature_map(preprocessor: ColumnTransformer, num_cols: list[str], n_txt: int, n_img: int) -> list[str]:
    groups: list[str] = list(num_cols)
    ohe = preprocessor.named_transformers_["cat"].named_steps["ohe"]
    for col, cats in zip(CATEGORICAL_COLS, ohe.categories_):
        groups.extend([col] * len(cats))
    groups.extend(["Text_Embeddings (Description)"] * n_txt)
    groups.extend(["Image_Embeddings (CLIP Photo)"] * n_img)
    return groups


def export_live_tabular_model(
    df_fit: pd.DataFrame,
    df_val: pd.DataFrame,
    y_fit: np.ndarray,
    y_val: np.ndarray,
    lgb_cfg: dict[str, Any],
    seed: int,
    out_dir: Path,
) -> None:
    """
    Train & export a clean, pickle-free LightGBM text booster + JSON schema
    for live raw-listing /predict inference in FastAPI.
    """
    live_num_cols = [
        "accommodates",
        "bedrooms",
        "beds",
        "bathrooms",
        "minimum_nights",
        "review_score",
        "amenity_count",
        "has_wifi",
        "has_ac",
        "has_kitchen",
        "has_pool",
        "has_parking",
        "dist_to_center_km",
    ]
    live_cat_cols = ["market", "room_type", "property_type"]

    cat_maps: dict[str, list[str]] = {}
    X_tr = df_fit[live_num_cols].copy()
    X_va = df_val[live_num_cols].copy()
    for col in live_cat_cols:
        cats = sorted(df_fit[col].astype(str).unique().tolist())
        cat_maps[col] = cats
        X_tr[col] = pd.Categorical(df_fit[col].astype(str), categories=cats).codes
        X_va[col] = pd.Categorical(df_val[col].astype(str), categories=cats).codes

    live_model = lgb.LGBMRegressor(
        n_estimators=int(lgb_cfg["n_estimators"]),
        learning_rate=float(lgb_cfg["learning_rate"]),
        num_leaves=int(lgb_cfg["num_leaves"]),
        subsample=float(lgb_cfg["subsample"]),
            subsample_freq=int(lgb_cfg.get("subsample_freq", 1)),
        colsample_bytree=float(lgb_cfg["colsample_bytree"]),
        min_child_samples=int(lgb_cfg["min_child_samples"]),
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    live_model.fit(
        X_tr,
        y_fit,
        eval_set=[(X_va, y_val)],
        callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
    )
    live_model.booster_.save_model(str(out_dir / "live_lgbm_model.txt"))
    schema = {
        "numeric_cols": live_num_cols,
        "categorical_cols": live_cat_cols,
        "category_maps": cat_maps,
        "feature_order": live_num_cols + live_cat_cols,
    }
    with open(out_dir / "live_model_schema.json", "w", encoding="utf-8") as f:
        json.dump(schema, f, indent=2)


def train_baselines(config_path: str = "configs/config.yaml") -> dict[str, Any]:
    cfg = load_config(config_path)
    seed = int(cfg["project"]["seed"])
    n_img = int(cfg["data"]["svd_image_dim"])
    n_txt = int(cfg["data"]["svd_text_dim"])
    lgb_cfg = cfg["baselines"]["lgbm"]

    data_dir = Path(cfg["project"]["data_dir"])
    out_dir = Path(cfg["project"]["models_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(data_dir / "listings_processed.parquet")
    img_emb = np.load(data_dir / "image_embeddings.npy").astype(np.float32)
    txt_emb = np.load(data_dir / "text_embeddings.npy").astype(np.float32)

    print("=== MEDIAN USD PRICE BY MARKET (AFTER FX CONVERSION) ===")
    print(df.groupby("market")["price_usd"].agg(["count", "median", "mean"]).sort_values("count", ascending=False))

    fit_mask = (df["sub_split"] == "train_fit").to_numpy()
    val_mask = (df["sub_split"] == "train_val").to_numpy()
    cal_mask = (df["sub_split"] == "cal").to_numpy()
    test_mask = (df["sub_split"] == "test").to_numpy()

    y_fit = df.loc[fit_mask, "log_price_usd"].to_numpy()
    y_val = df.loc[val_mask, "log_price_usd"].to_numpy()
    y_cal = df.loc[cal_mask, "log_price_usd"].to_numpy()
    y_test = df.loc[test_mask, "log_price_usd"].to_numpy()

    # Export pickle-free live /predict model (fit strictly on train_fit / train_val)
    # Live serving booster & self-calibrated conformal quantiles are exported by src.models.train_live_serving

    # Fit preprocessor & SVD strictly on train_fit
    pre = build_tabular_preprocessor(NUMERIC_COLS)
    X_tab_fit = pre.fit_transform(df.loc[fit_mask])
    X_tab_val = pre.transform(df.loc[val_mask])
    X_tab_cal = pre.transform(df.loc[cal_mask])
    X_tab_test = pre.transform(df.loc[test_mask])

    svd_txt = TruncatedSVD(n_components=n_txt, random_state=seed)
    X_txt_fit = svd_txt.fit_transform(txt_emb[fit_mask])
    X_txt_val = svd_txt.transform(txt_emb[val_mask])
    X_txt_cal = svd_txt.transform(txt_emb[cal_mask])
    X_txt_test = svd_txt.transform(txt_emb[test_mask])

    svd_img = TruncatedSVD(n_components=n_img, random_state=seed)
    X_img_fit = svd_img.fit_transform(img_emb[fit_mask])
    X_img_val = svd_img.transform(img_emb[val_mask])
    X_img_cal = svd_img.transform(img_emb[cal_mask])
    X_img_test = svd_img.transform(img_emb[test_mask])

    results: dict[str, Any] = {}
    preds_val = pd.DataFrame({"listing_id": df.loc[val_mask, "listing_id"].values, "y_true_log": y_val})
    preds_cal = pd.DataFrame({"listing_id": df.loc[cal_mask, "listing_id"].values, "y_true_log": y_cal})
    preds_test = pd.DataFrame({"listing_id": df.loc[test_mask, "listing_id"].values, "y_true_log": y_test})

    # 1. Ridge Regression (Tabular Only)
    ridge = Ridge(alpha=float(cfg["baselines"]["ridge_alpha"]), random_state=seed)
    ridge.fit(X_tab_fit, y_fit)
    pv, pc, pt = ridge.predict(X_tab_val), ridge.predict(X_tab_cal), ridge.predict(X_tab_test)
    results["ridge_tabular"] = {"val": compute_metrics(y_val, pv), "cal": compute_metrics(y_cal, pc), "test": compute_metrics(y_test, pt)}
    preds_val["pred_ridge_tabular"], preds_cal["pred_ridge_tabular"], preds_test["pred_ridge_tabular"] = pv, pc, pt

    def fit_lgbm(X_tr, X_va, X_ca, X_te, name: str):
        model = lgb.LGBMRegressor(
            n_estimators=int(lgb_cfg["n_estimators"]),
            learning_rate=float(lgb_cfg["learning_rate"]),
            num_leaves=int(lgb_cfg["num_leaves"]),
            subsample=float(lgb_cfg["subsample"]),
            subsample_freq=int(lgb_cfg.get("subsample_freq", 1)),
            colsample_bytree=float(lgb_cfg["colsample_bytree"]),
            min_child_samples=int(lgb_cfg["min_child_samples"]),
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
        # Early stopping STRICTLY on train_val (cal is 100% UNTOUCHED!)
        model.fit(
            X_tr,
            y_fit,
            eval_set=[(X_va, y_val)],
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
        )
        pv_, pc_, pt_ = model.predict(X_va), model.predict(X_ca), model.predict(X_te)
        results[name] = {"val": compute_metrics(y_val, pv_), "cal": compute_metrics(y_cal, pc_), "test": compute_metrics(y_test, pt_)}
        preds_val[f"pred_{name}"], preds_cal[f"pred_{name}"], preds_test[f"pred_{name}"] = pv_, pc_, pt_
        return model

    # 2. Tabular-Only LightGBM (with cleaning_fee)
    fit_lgbm(X_tab_fit, X_tab_val, X_tab_cal, X_tab_test, "lgbm_tabular")

    # 2b. Ablation: Tabular-Only LightGBM WITHOUT cleaning_fee_usd
    pre_nocf = build_tabular_preprocessor(NUMERIC_COLS_BASE)
    fit_lgbm(
        pre_nocf.fit_transform(df.loc[fit_mask]),
        pre_nocf.transform(df.loc[val_mask]),
        pre_nocf.transform(df.loc[cal_mask]),
        pre_nocf.transform(df.loc[test_mask]),
        "lgbm_tabular_no_cleaning_fee",
    )

    # 3. Tabular + Text LightGBM
    fit_lgbm(
        np.hstack([X_tab_fit, X_txt_fit]),
        np.hstack([X_tab_val, X_txt_val]),
        np.hstack([X_tab_cal, X_txt_cal]),
        np.hstack([X_tab_test, X_txt_test]),
        "lgbm_tab_text",
    )

    # 4. Tabular + Image LightGBM
    fit_lgbm(
        np.hstack([X_tab_fit, X_img_fit]),
        np.hstack([X_tab_val, X_img_val]),
        np.hstack([X_tab_cal, X_img_cal]),
        np.hstack([X_tab_test, X_img_test]),
        "lgbm_tab_image",
    )

    # 5. Full Multimodal LightGBM (Tabular + Text + Image)
    X_mm_fit = np.hstack([X_tab_fit, X_txt_fit, X_img_fit])
    X_mm_val = np.hstack([X_tab_val, X_txt_val, X_img_val])
    X_mm_cal = np.hstack([X_tab_cal, X_txt_cal, X_img_cal])
    X_mm_test = np.hstack([X_tab_test, X_txt_test, X_img_test])
    mm_lgbm = fit_lgbm(X_mm_fit, X_mm_val, X_mm_cal, X_mm_test, "lgbm_multimodal")

    # Grouped SHAP for Multimodal LightGBM on test split
    explainer = shap.TreeExplainer(mm_lgbm)
    shap_raw = explainer.shap_values(X_mm_test)
    feature_groups = get_grouped_feature_map(pre, NUMERIC_COLS, n_txt=n_txt, n_img=n_img)
    shap_grouped = pd.DataFrame(shap_raw, columns=feature_groups).T.groupby(level=0).sum().T
    shap_grouped.insert(0, "listing_id", df.loc[test_mask, "listing_id"].values)
    shap_grouped["base_value_log"] = float(np.asarray(explainer.expected_value).ravel()[0])
    shap_grouped.to_parquet(out_dir / "test_shap_grouped.parquet", index=False)

    preds_val.to_parquet(out_dir / "baseline_preds_val.parquet", index=False)
    preds_cal.to_parquet(out_dir / "baseline_preds_cal.parquet", index=False)
    preds_test.to_parquet(out_dir / "baseline_preds_test.parquet", index=False)
    with open(out_dir / "baseline_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n=== V2 BASELINES & MODALITY ABLATION (TEST SPLIT, USD) ===")
    print(pd.DataFrame([{"model": k, **v["test"]} for k, v in results.items()]).to_string(index=False))
    return results


if __name__ == "__main__":
    train_baselines()
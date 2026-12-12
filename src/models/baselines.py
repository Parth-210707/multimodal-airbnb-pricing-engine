"""
Step 3: Leakage-free Tabular Baselines (Ridge, LightGBM) + Modality Ablation
(Tabular Only vs. Tabular+Text vs. Tabular+Image vs. Full Multimodal LightGBM)
+ Grouped SHAP Explainability.
"""

from __future__ import annotations

import json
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


NUMERIC_COLS = [
    "accommodates",
    "bedrooms",
    "beds",
    "bathrooms",
    "minimum_nights",
    "number_of_reviews",
    "review_score",
    "cleaning_fee",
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
    log_rmse = float(np.sqrt(mean_squared_error(y_true_log, y_pred_log)))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2_log = float(r2_score(y_true_log, y_pred_log))
    r2_price = float(r2_score(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.maximum(y_true, 1.0))) * 100.0)
    return {
        "log_rmse": round(log_rmse, 4),
        "rmse": round(rmse, 2),
        "mae": round(mae, 2),
        "r2_log": round(r2_log, 4),
        "r2_price": round(r2_price, 4),
        "mape_pct": round(mape, 2),
    }


def build_tabular_preprocessor() -> ColumnTransformer:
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
            ("num", num_pipe, NUMERIC_COLS),
            ("cat", cat_pipe, CATEGORICAL_COLS),
        ],
        remainder="drop",
    )


def get_grouped_feature_map(preprocessor: ColumnTransformer, n_txt: int, n_img: int) -> list[str]:
    """Map every transformed column back to a clean human-readable feature group."""
    groups: list[str] = []
    # Numeric features keep their exact name
    groups.extend(NUMERIC_COLS)
    # One-hot encoded categorical features map back to their original column name
    ohe = preprocessor.named_transformers_["cat"].named_steps["ohe"]
    for col, cats in zip(CATEGORICAL_COLS, ohe.categories_):
        groups.extend([col] * len(cats))
    # Multimodal embedding components map cleanly to their modality
    groups.extend(["Text_Embeddings (Description)"] * n_txt)
    groups.extend(["Image_Embeddings (CLIP Photo)"] * n_img)
    return groups


def train_baselines(config_path: str = "configs/config.yaml") -> dict[str, Any]:
    cfg = load_config(config_path)
    seed = int(cfg["project"]["seed"])
    n_img = int(cfg["data"]["svd_image_dim"])
    n_txt = int(cfg["data"]["svd_text_dim"])
    lgb_cfg = cfg["baselines"]["lgbm"]

    data_dir = Path("data")
    out_dir = Path("models")
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(data_dir / "listings_processed.parquet")
    img_emb = np.load(data_dir / "image_embeddings.npy").astype(np.float32)
    txt_emb = np.load(data_dir / "text_embeddings.npy").astype(np.float32)

    print("=== MEDIAN LISTED PRICE BY MARKET (CHECK CURRENCY SCALE) ===")
    print(df.groupby("market")["price"].agg(["count", "median", "mean"]).sort_values("count", ascending=False))

    train_mask = (df["split"] == "train").to_numpy()
    cal_mask = (df["split"] == "cal").to_numpy()
    test_mask = (df["split"] == "test").to_numpy()

    y_train = df.loc[train_mask, "log_price"].to_numpy()
    y_cal = df.loc[cal_mask, "log_price"].to_numpy()
    y_test = df.loc[test_mask, "log_price"].to_numpy()

    # Fit tabular preprocessor strictly on train split
    pre = build_tabular_preprocessor()
    X_tab_train = pre.fit_transform(df.loc[train_mask])
    X_tab_cal = pre.transform(df.loc[cal_mask])
    X_tab_test = pre.transform(df.loc[test_mask])

    # Fit TruncatedSVD strictly on train embeddings (zero leakage)
    svd_txt = TruncatedSVD(n_components=n_txt, random_state=seed)
    X_txt_train = svd_txt.fit_transform(txt_emb[train_mask])
    X_txt_cal = svd_txt.transform(txt_emb[cal_mask])
    X_txt_test = svd_txt.transform(txt_emb[test_mask])

    svd_img = TruncatedSVD(n_components=n_img, random_state=seed)
    X_img_train = svd_img.fit_transform(img_emb[train_mask])
    X_img_cal = svd_img.transform(img_emb[cal_mask])
    X_img_test = svd_img.transform(img_emb[test_mask])

    results: dict[str, Any] = {}
    preds_cal = pd.DataFrame({"listing_id": df.loc[cal_mask, "listing_id"].values, "y_true_log": y_cal})
    preds_test = pd.DataFrame({"listing_id": df.loc[test_mask, "listing_id"].values, "y_true_log": y_test})

    # 1. Ridge Regression (Tabular Only)
    ridge = Ridge(alpha=float(cfg["baselines"]["ridge_alpha"]), random_state=seed)
    ridge.fit(X_tab_train, y_train)
    p_cal = ridge.predict(X_tab_cal)
    p_test = ridge.predict(X_tab_test)
    results["ridge_tabular"] = {"cal": compute_metrics(y_cal, p_cal), "test": compute_metrics(y_test, p_test)}
    preds_cal["pred_ridge_tabular"] = p_cal
    preds_test["pred_ridge_tabular"] = p_test

    # Helper for LightGBM variants
    def fit_lgbm(X_tr: np.ndarray, X_ca: np.ndarray, X_te: np.ndarray, name: str):
        model = lgb.LGBMRegressor(
            n_estimators=int(lgb_cfg["n_estimators"]),
            learning_rate=float(lgb_cfg["learning_rate"]),
            num_leaves=int(lgb_cfg["num_leaves"]),
            subsample=float(lgb_cfg["subsample"]),
            colsample_bytree=float(lgb_cfg["colsample_bytree"]),
            min_child_samples=int(lgb_cfg["min_child_samples"]),
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(
            X_tr,
            y_train,
            eval_set=[(X_ca, y_cal)],
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
        )
        pc = model.predict(X_ca)
        pt = model.predict(X_te)
        results[name] = {"cal": compute_metrics(y_cal, pc), "test": compute_metrics(y_test, pt)}
        preds_cal[f"pred_{name}"] = pc
        preds_test[f"pred_{name}"] = pt
        return model

    # 2. Tabular-Only LightGBM
    fit_lgbm(X_tab_train, X_tab_cal, X_tab_test, "lgbm_tabular")

    # 3. Tabular + Text LightGBM
    fit_lgbm(
        np.hstack([X_tab_train, X_txt_train]),
        np.hstack([X_tab_cal, X_txt_cal]),
        np.hstack([X_tab_test, X_txt_test]),
        "lgbm_tab_text",
    )

    # 4. Tabular + Image LightGBM
    fit_lgbm(
        np.hstack([X_tab_train, X_img_train]),
        np.hstack([X_tab_cal, X_img_cal]),
        np.hstack([X_tab_test, X_img_test]),
        "lgbm_tab_image",
    )

    # 5. Full Multimodal LightGBM (Tabular + Text + Image)
    X_mm_train = np.hstack([X_tab_train, X_txt_train, X_img_train])
    X_mm_cal = np.hstack([X_tab_cal, X_txt_cal, X_img_cal])
    X_mm_test = np.hstack([X_tab_test, X_txt_test, X_img_test])
    mm_lgbm = fit_lgbm(X_mm_train, X_mm_cal, X_mm_test, "lgbm_multimodal")

    # Compute Grouped SHAP on Test Set for Full Multimodal LightGBM
    print("\nComputing grouped SHAP values on test split ...")
    explainer = shap.TreeExplainer(mm_lgbm)
    shap_raw = explainer.shap_values(X_mm_test)
    feature_groups = get_grouped_feature_map(pre, n_txt=n_txt, n_img=n_img)

    shap_df = pd.DataFrame(shap_raw, columns=feature_groups)
    # Sum SHAP contributions across columns belonging to the same original feature/modality
    shap_grouped = shap_df.T.groupby(level=0).sum().T
    shap_grouped.insert(0, "listing_id", df.loc[test_mask, "listing_id"].values)
    shap_grouped["base_value_log"] = float(np.asarray(explainer.expected_value).ravel()[0])
    shap_grouped.to_parquet(out_dir / "test_shap_grouped.parquet", index=False)

    # Save baseline metrics and predictions
    preds_cal.to_parquet(out_dir / "baseline_preds_cal.parquet", index=False)
    preds_test.to_parquet(out_dir / "baseline_preds_test.parquet", index=False)
    with open(out_dir / "baseline_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n=== BASELINE & MODALITY ABLATION (TEST SPLIT) ===")
    summary_rows = []
    for model_name, m in results.items():
        row = {"model": model_name, **m["test"]}
        summary_rows.append(row)
    print(pd.DataFrame(summary_rows).to_string(index=False))

    global_imp = shap_grouped.drop(columns=["listing_id", "base_value_log"]).abs().mean().sort_values(ascending=False)
    print("\n=== TOP 10 GLOBAL GROUPED SHAP DRIVERS (MEAN |LOG-PRICE|) ===")
    print(global_imp.head(10).round(4).to_string())

    return results


if __name__ == "__main__":
    train_baselines()
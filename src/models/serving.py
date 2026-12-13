import json
from pathlib import Path
from typing import Any, Dict

import lightgbm as lgb
import numpy as np
import pandas as pd


def load_serving_artifacts(models_dir: Path) -> tuple[Dict[str, Any], lgb.Booster]:
    with open(models_dir / "live_model_schema.json", "r", encoding="utf-8") as f:
        schema: Dict[str, Any] = json.load(f)
    booster = lgb.Booster(model_file=str(models_dir / "live_lgbm_model.txt"))
    return schema, booster


def predict_live_price(payload: Dict[str, Any], schema: Dict[str, Any], booster: lgb.Booster) -> Dict[str, Any]:
    num_cols = schema["numeric_features"]
    cat_cols = schema["categorical_features"]
    medians = schema["medians"]
    categories = schema["categories"]
    feature_names = schema["feature_names"]

    row: Dict[str, float] = {}
    for c in num_cols:
        val = payload.get(c, medians[c])
        row[c] = float(medians[c] if val is None else val)

    for c in cat_cols:
        val = str(payload.get(c, "Other"))
        for cat in categories[c]:
            row[f"{c}__{cat}"] = 1.0 if val == cat else 0.0

    X = pd.DataFrame([[row[col] for col in feature_names]], columns=feature_names)
    pred_log = float(booster.predict(X)[0])
    pred_usd = float(np.expm1(pred_log))

    market = str(payload["market"])
    q80 = float(schema["mondrian_q_80"].get(market, schema["global_q_80"]))
    q90 = float(schema["mondrian_q_90"].get(market, schema["global_q_90"]))

    return {
        "market": market,
        "predicted_price_usd": round(pred_usd, 2),
        "interval_80_usd": [round(float(np.expm1(pred_log - q80)), 2), round(float(np.expm1(pred_log + q80)), 2)],
        "interval_90_usd": [round(float(np.expm1(pred_log - q90)), 2), round(float(np.expm1(pred_log + q90)), 2)],
        "mondrian_q_80_log": round(q80, 4),
        "calibration_source": schema["conformal_calibration_source"],
        "model_type": schema["model_type"],
    }

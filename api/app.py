import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import lightgbm as lgb
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, field_validator

MODELS_DIR = Path("models")
SCHEMA_PATH = MODELS_DIR / "live_model_schema.json"
BOOSTER_PATH = MODELS_DIR / "live_lgbm_model.txt"
PARQUET_FILES = sorted(MODELS_DIR.glob("*.parquet"))
TEST_PREDS_PATH = PARQUET_FILES[0] if PARQUET_FILES else None

with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
    LIVE_SCHEMA: Dict[str, Any] = json.load(f)

LIVE_BOOSTER = lgb.Booster(model_file=str(BOOSTER_PATH))
ALLOWED_MARKETS: List[str] = LIVE_SCHEMA["allowed_markets"]
ALLOWED_ROOM_TYPES: List[str] = LIVE_SCHEMA.get("allowed_room_types", [])
ALLOWED_PROPERTY_TYPES: List[str] = LIVE_SCHEMA.get("allowed_property_types", [])

app = FastAPI(
    title="Airbnb Pricing Benchmark & Mondrian Conformal API",
    version="2.2.0",
    description="Live USD price prediction with self-calibrated Mondrian conformal intervals and strict schema validation.",
)


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    market: str = Field(..., description="One of the 12 supported markets.")
    room_type: str = Field("Entire home/apt", description="Listing room type.")
    property_type: str = Field("Apartment", description="Listing property type.")
    accommodates: float = Field(2, ge=1, le=20)
    bedrooms: float = Field(1, ge=0, le=15)
    beds: float = Field(1, ge=0, le=25)
    bathrooms: float = Field(1.0, ge=0, le=15)
    review_score: float = Field(95.0, ge=0, le=100)
    cleaning_fee_usd: float = Field(50.0, ge=0, le=1000)

    @field_validator("market")
    @classmethod
    def validate_market(cls, v: str) -> str:
        if v not in ALLOWED_MARKETS:
            raise ValueError(f"Unsupported market '{v}'. Allowed: {ALLOWED_MARKETS}")
        return v

    @field_validator("room_type")
    @classmethod
    def validate_room_type(cls, v: str) -> str:
        if ALLOWED_ROOM_TYPES and v not in ALLOWED_ROOM_TYPES:
            raise ValueError(f"Unsupported room_type '{v}'. Allowed: {ALLOWED_ROOM_TYPES}")
        return v

    @field_validator("property_type")
    @classmethod
    def validate_property_type(cls, v: str) -> str:
        if ALLOWED_PROPERTY_TYPES and v not in ALLOWED_PROPERTY_TYPES:
            raise ValueError(f"Unsupported property_type '{v}'. Allowed: {ALLOWED_PROPERTY_TYPES}")
        return v


class EvaluateDealRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    market: str
    listed_price_usd: float = Field(..., gt=0)
    predicted_fair_price_usd: float = Field(..., gt=0)

    @field_validator("market")
    @classmethod
    def validate_market(cls, v: str) -> str:
        if v not in ALLOWED_MARKETS:
            raise ValueError(f"Unsupported market '{v}'. Allowed: {ALLOWED_MARKETS}")
        return v


def predict_live_price(payload: Dict[str, Any]) -> Dict[str, Any]:
    num_cols = LIVE_SCHEMA["numeric_features"]
    cat_cols = LIVE_SCHEMA["categorical_features"]
    medians = LIVE_SCHEMA["medians"]
    categories = LIVE_SCHEMA["categories"]
    feature_names = LIVE_SCHEMA["feature_names"]

    row: Dict[str, float] = {}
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
        "market": market,
        "predicted_price_usd": round(pred_usd, 2),
        "interval_80_usd": [round(float(np.expm1(pred_log - q80)), 2), round(float(np.expm1(pred_log + q80)), 2)],
        "interval_90_usd": [round(float(np.expm1(pred_log - q90)), 2), round(float(np.expm1(pred_log + q90)), 2)],
        "mondrian_q_80_log": round(q80, 4),
        "calibration_source": LIVE_SCHEMA["conformal_calibration_source"],
        "model_type": LIVE_SCHEMA["model_type"],
    }


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "model_type": LIVE_SCHEMA["model_type"],
        "calibration_source": LIVE_SCHEMA["conformal_calibration_source"],
        "supported_markets": len(ALLOWED_MARKETS),
    }


@app.get("/markets")
def markets() -> Dict[str, Any]:
    return {
        "markets": ALLOWED_MARKETS,
        "room_types": ALLOWED_ROOM_TYPES,
        "property_types": ALLOWED_PROPERTY_TYPES,
    }


@app.post("/predict")
def predict(req: PredictRequest) -> Dict[str, Any]:
    return predict_live_price(req.model_dump())


@app.post("/evaluate-deal")
def evaluate_deal(req: EvaluateDealRequest) -> Dict[str, Any]:
    q80 = float(LIVE_SCHEMA["mondrian_q_80"].get(req.market, LIVE_SCHEMA["global_q_80"]))
    pred_log = float(np.log1p(req.predicted_fair_price_usd))
    lo_80 = float(np.expm1(pred_log - q80))
    hi_80 = float(np.expm1(pred_log + q80))

    if req.listed_price_usd < lo_80:
        band = "Below Fair Band (Potential Deal / Anomaly)"
    elif req.listed_price_usd > hi_80:
        band = "Above Fair Band (High-Price Outlier)"
    else:
        band = "Within Fair Band"

    return {
        "market": req.market,
        "listed_price_usd": round(req.listed_price_usd, 2),
        "predicted_fair_price_usd": round(req.predicted_fair_price_usd, 2),
        "interval_80_usd": [round(lo_80, 2), round(hi_80, 2)],
        "price_band": band,
    }


@app.get("/listings")
def listings(market: Optional[str] = None, limit: int = Query(default=25, ge=1, le=100)) -> Dict[str, Any]:
    if TEST_PREDS_PATH is None or not TEST_PREDS_PATH.exists():
        raise HTTPException(status_code=404, detail="Precomputed test predictions not found.")
    df = pd.read_parquet(TEST_PREDS_PATH)
    if market:
        if market not in ALLOWED_MARKETS:
            raise HTTPException(status_code=422, detail=f"Unsupported market '{market}'.")
        df = df[df["market"] == market]
    return {"count": int(len(df)), "items": df.head(limit).to_dict(orient="records")}

"""
FastAPI service for Multimodal Airbnb Pricing Benchmark & Conformal Outlier Engine.
Includes a real live /predict endpoint powered by the pickle-free LightGBM text booster
and Market-Conditional (Mondrian) Conformal intervals.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from src.uncertainty.conformal import tag_price_band

app = FastAPI(
    title="Airbnb Pricing & Mondrian Conformal Outlier API",
    version="2.0.0",
    description="Live USD fair-price prediction + Market-Conditional (Mondrian) Conformal intervals + Benchmark Explorer",
)

MODELS_DIR = Path("models")
_CACHE: dict[str, Any] = {}


def _load_artifacts() -> dict[str, Any]:
    if not _CACHE:
        listings_path = MODELS_DIR / "test_listings_enriched.parquet"
        live_model_path = MODELS_DIR / "live_lgbm_model.txt"
        schema_path = MODELS_DIR / "live_model_schema.json"
        if not listings_path.exists() or not live_model_path.exists():
            raise HTTPException(
                status_code=503,
                detail="Artifacts missing in models/. Run `python run_all.py` first.",
            )
        _CACHE["listings"] = pd.read_parquet(listings_path)
        _CACHE["shap"] = pd.read_parquet(MODELS_DIR / "test_shap_grouped.parquet") if (MODELS_DIR / "test_shap_grouped.parquet").exists() else None
        _CACHE["metrics"] = json.loads((MODELS_DIR / "all_model_metrics.json").read_text(encoding="utf-8"))
        _CACHE["conformal"] = json.loads((MODELS_DIR / "conformal_summary.json").read_text(encoding="utf-8"))
        _CACHE["booster"] = lgb.Booster(model_file=str(live_model_path))
        _CACHE["schema"] = json.loads(schema_path.read_text(encoding="utf-8"))
    return _CACHE


class RawListingRequest(BaseModel):
    market: str = Field("New York", description="City/market name (e.g. New York, Barcelona, Sydney)")
    room_type: str = Field("Entire home/apt")
    property_type: str = Field("Apartment")
    accommodates: int = Field(2, ge=1, le=20)
    bedrooms: int = Field(1, ge=0, le=15)
    beds: int = Field(1, ge=0, le=20)
    bathrooms: float = Field(1.0, ge=0.0, le=10.0)
    minimum_nights: int = Field(2, ge=1, le=90)
    review_score: float = Field(95.0, ge=0.0, le=100.0)
    amenity_count: int = Field(15, ge=0, le=100)
    has_wifi: int = Field(1, ge=0, le=1)
    has_ac: int = Field(1, ge=0, le=1)
    has_kitchen: int = Field(1, ge=0, le=1)
    has_pool: int = Field(0, ge=0, le=1)
    has_parking: int = Field(0, ge=0, le=1)
    dist_to_center_km: float = Field(3.0, ge=0.0, le=100.0)
    listed_price_usd: float | None = Field(default=None, gt=0, description="Optional actual price in USD to classify against 80% Mondrian band")


@app.get("/health")
def health() -> dict[str, Any]:
    ready = (MODELS_DIR / "live_lgbm_model.txt").exists() and (MODELS_DIR / "test_listings_enriched.parquet").exists()
    return {"status": "ok", "live_model_ready": ready}


@app.get("/metrics")
def get_metrics() -> dict[str, Any]:
    data = _load_artifacts()
    return {
        "benchmark_metrics": data["metrics"],
        "conformal_summary": data["conformal"],
    }


@app.post("/predict")
def predict_raw_listing(req: RawListingRequest) -> dict[str, Any]:
    """Live fair-price inference + Mondrian 80% & 90% Conformal Intervals for any new raw listing."""
    data = _load_artifacts()
    schema = data["schema"]
    booster: lgb.Booster = data["booster"]
    conformal = data["conformal"]

    row_vals: list[float] = []
    req_dict = req.model_dump()
    for col in schema["numeric_cols"]:
        row_vals.append(float(req_dict[col]))
    for col in schema["categorical_cols"]:
        cats: list[str] = schema["category_maps"][col]
        val = str(req_dict[col])
        code = cats.index(val) if val in cats else -1
        row_vals.append(float(code))

    pred_log = float(booster.predict(np.array([row_vals], dtype=np.float64))[0])
    pred_usd = max(1.0, math.expm1(pred_log))

    q80_table = conformal["mondrian_quantiles"]["80%"]
    q90_table = conformal["mondrian_quantiles"]["90%"]
    q80 = float(q80_table["by_market"].get(req.market, q80_table["global_fallback"]))
    q90 = float(q90_table["by_market"].get(req.market, q90_table["global_fallback"]))

    lo80, hi80 = max(1.0, math.expm1(pred_log - q80)), max(1.0, math.expm1(pred_log + q80))
    lo90, hi90 = max(1.0, math.expm1(pred_log - q90)), max(1.0, math.expm1(pred_log + q90))

    resp: dict[str, Any] = {
        "market": req.market,
        "predicted_fair_price_usd": round(pred_usd, 2),
        "mondrian_80_band_usd": [round(lo80, 2), round(hi80, 2)],
        "mondrian_90_band_usd": [round(lo90, 2), round(hi90, 2)],
    }
    if req.listed_price_usd is not None:
        resp["listed_price_usd"] = round(req.listed_price_usd, 2)
        resp["pct_diff_from_fair"] = round(((req.listed_price_usd - pred_usd) / pred_usd) * 100.0, 2)
        resp["band_status"] = tag_price_band(req.listed_price_usd, lo80, hi80)
    return resp


@app.get("/listings")
def list_test_listings(
    market: str | None = Query(default=None),
    band_status: str | None = Query(default=None),
    limit: int = Query(default=20, ge=1, le=100),
) -> dict[str, Any]:
    df = _load_artifacts()["listings"].copy()
    if market:
        df = df[df["market"].str.lower() == market.lower()]
    if band_status:
        df = df[df["band_status"].str.lower() == band_status.lower()]
    cols = [
        "listing_id",
        "name",
        "market",
        "price_usd",
        "pred_price_usd",
        "lower_80_usd",
        "upper_80_usd",
        "pct_diff_from_fair",
        "band_status",
    ]
    records = df[cols].head(limit).to_dict(orient="records")
    return {"count": len(records), "listings": records}
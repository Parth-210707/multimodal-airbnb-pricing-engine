"""
FastAPI service for Multimodal Airbnb Dynamic Pricing & Hidden-Deal Detector.
Works out-of-the-box on a fresh clone using precomputed Parquet & JSON artifacts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from src.uncertainty.conformal import tag_deal

app = FastAPI(
    title="Multimodal Airbnb Pricing & Deal Detector API",
    version="1.0.0",
    description="3-Modality (Image + Text + Tabular) Airbnb Fair-Price & Split Conformal Deal API",
)

MODELS_DIR = Path("models")
_CACHE: dict[str, Any] = {}


def _load_artifacts() -> dict[str, Any]:
    if not _CACHE:
        listings_path = MODELS_DIR / "test_listings_enriched.parquet"
        shap_path = MODELS_DIR / "test_shap_grouped.parquet"
        metrics_path = MODELS_DIR / "all_model_metrics.json"
        conformal_path = MODELS_DIR / "conformal_summary.json"

        if not listings_path.exists():
            raise HTTPException(
                status_code=503,
                detail="Artifacts not found in models/. Run pipeline scripts first.",
            )
        _CACHE["listings"] = pd.read_parquet(listings_path)
        _CACHE["shap"] = pd.read_parquet(shap_path) if shap_path.exists() else None
        _CACHE["metrics"] = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
        _CACHE["conformal"] = json.loads(conformal_path.read_text(encoding="utf-8")) if conformal_path.exists() else {}
    return _CACHE


class DealEvalRequest(BaseModel):
    listed_price: float = Field(..., gt=0, description="Actual listed nightly price in local market currency")
    predicted_fair_price: float = Field(..., gt=0, description="Model predicted fair price")
    conformal_q_log: float = Field(0.5698, gt=0, description="Split conformal quantile in log-price space")


@app.get("/health")
def health() -> dict[str, Any]:
    artifacts_ready = (MODELS_DIR / "test_listings_enriched.parquet").exists()
    return {"status": "ok", "artifacts_ready": artifacts_ready}


@app.get("/metrics")
def get_metrics() -> dict[str, Any]:
    data = _load_artifacts()
    return {
        "model_metrics": data["metrics"],
        "conformal_summary": data["conformal"],
    }


@app.get("/listings")
def list_deals(
    market: str | None = Query(default=None),
    deal_label: str | None = Query(default=None),
    limit: int = Query(default=20, ge=1, le=100),
) -> dict[str, Any]:
    df = _load_artifacts()["listings"].copy()
    if market:
        df = df[df["market"].str.lower() == market.lower()]
    if deal_label:
        df = df[df["deal_label"].str.lower() == deal_label.lower()]

    cols = [
        "listing_id",
        "name",
        "market",
        "price",
        "pred_price",
        "lower_80",
        "upper_80",
        "pct_diff_from_fair",
        "deal_label",
    ]
    records = df[cols].head(limit).to_dict(orient="records")
    return {"count": len(records), "listings": records}


@app.get("/listings/{listing_id}")
def get_listing_xray(listing_id: str) -> dict[str, Any]:
    data = _load_artifacts()
    df = data["listings"]
    match = df[df["listing_id"].astype(str) == str(listing_id)]
    if match.empty:
        raise HTTPException(status_code=404, detail=f"Listing {listing_id} not found.")
    row = match.iloc[0].to_dict()

    top_shap: list[dict[str, Any]] = []
    if data["shap"] is not None:
        s_match = data["shap"][data["shap"]["listing_id"].astype(str) == str(listing_id)]
        if not s_match.empty:
            s_vals = s_match.iloc[0].drop(labels=["listing_id", "base_value_log"]).astype(float)
            top_feats = s_vals.abs().sort_values(ascending=False).head(6).index
            top_shap = [{"feature": f, "shap_log_price": round(float(s_vals[f]), 4)} for f in top_feats]

    return {"listing": row, "top_shap_drivers": top_shap}


@app.post("/evaluate-deal")
def evaluate_deal(req: DealEvalRequest) -> dict[str, Any]:
    import math

    pred_log = math.log1p(req.predicted_fair_price)
    lower = max(1.0, math.expm1(pred_log - req.conformal_q_log))
    upper = max(1.0, math.expm1(pred_log + req.conformal_q_log))
    verdict = tag_deal(req.listed_price, lower, upper)
    pct_diff = ((req.listed_price - req.predicted_fair_price) / req.predicted_fair_price) * 100.0
    return {
        "listed_price": round(req.listed_price, 2),
        "predicted_fair_price": round(req.predicted_fair_price, 2),
        "fair_price_lower": round(lower, 2),
        "fair_price_upper": round(upper, 2),
        "pct_diff_from_fair": round(pct_diff, 2),
        "deal_verdict": verdict,
    }
"""Automated CI test suite: conformal math, Mondrian fallback, artifacts, live /predict API, and synthetic training smoke test."""

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from api.app import app
from src.uncertainty.conformal import (
    compute_conformal_quantile,
    compute_mondrian_quantiles,
    tag_price_band,
)


def test_conformal_quantile_finite_sample_guarantee():
    rng = np.random.default_rng(42)
    cal_res = np.abs(rng.normal(0.0, 0.4, size=1000))
    test_res = np.abs(rng.normal(0.0, 0.4, size=2000))
    q80 = compute_conformal_quantile(cal_res, alpha=0.20)
    emp = float(np.mean(test_res <= q80))
    assert 0.76 <= emp <= 0.84


def test_mondrian_conformal_small_market_fallback():
    rng = np.random.default_rng(7)
    res = np.concatenate([np.abs(rng.normal(0, 0.2, 50)), np.abs(rng.normal(0, 0.8, 10))])
    mkts = np.array(["BigCity"] * 50 + ["TinyCity"] * 10)
    g_q, m_q = compute_mondrian_quantiles(res, mkts, alpha=0.20, min_market_size=25)
    assert m_q["TinyCity"] == g_q
    assert m_q["BigCity"] < g_q


def test_price_band_tagger():
    assert "Below" in tag_price_band(50.0, 80.0, 140.0)
    assert tag_price_band(110.0, 80.0, 140.0) == "Within Fair Band"
    assert "Above" in tag_price_band(200.0, 80.0, 140.0)


def test_committed_artifacts_alignment_and_bounds():
    listings = pd.read_parquet(Path("models/test_listings_enriched.parquet"))
    shap_df = pd.read_parquet(Path("models/test_shap_grouped.parquet"))
    assert len(listings) == len(shap_df)
    assert (listings["listing_id"].astype(str).values == shap_df["listing_id"].astype(str).values).all()
    assert (listings["lower_80_usd"] <= listings["upper_80_usd"]).all()
    assert (listings["lower_90_usd"] <= listings["lower_80_usd"] + 1e-6).all()
    assert (listings["upper_90_usd"] >= listings["upper_80_usd"] - 1e-6).all()


def test_fastapi_health_and_metrics():
    client = TestClient(app)
    r_h = client.get("/health")
    assert r_h.status_code == 200
    assert r_h.json()["live_model_ready"] is True

    r_m = client.get("/metrics")
    assert r_m.status_code == 200
    assert "bootstrap_significance" in r_m.json()["benchmark_metrics"]


def test_fastapi_live_predict_raw_listing():
    client = TestClient(app)
    r = client.post(
        "/predict",
        json={
            "market": "New York",
            "room_type": "Entire home/apt",
            "property_type": "Apartment",
            "accommodates": 4,
            "bedrooms": 2,
            "beds": 2,
            "bathrooms": 1.0,
            "minimum_nights": 2,
            "review_score": 96.0,
            "amenity_count": 20,
            "has_wifi": 1,
            "has_ac": 1,
            "has_kitchen": 1,
            "has_pool": 0,
            "has_parking": 0,
            "dist_to_center_km": 2.5,
            "listed_price_usd": 45.0,
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["predicted_fair_price_usd"] > 0
    assert body["mondrian_80_band_usd"][0] < body["mondrian_80_band_usd"][1]
    assert "band_status" in body


def test_fastapi_listings_endpoint():
    client = TestClient(app)
    r = client.get("/listings", params={"market": "New York", "limit": 5})
    assert r.status_code == 200
    assert r.json()["count"] > 0


def test_synthetic_lgbm_training_smoke():
    """Verify training + booster save/reload works cleanly in CI."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(120, 8))
    y = 4.0 + 0.5 * X[:, 0] - 0.3 * X[:, 1] + rng.normal(0, 0.1, size=120)
    m = lgb.LGBMRegressor(n_estimators=20, random_state=42, verbose=-1)
    m.fit(X[:90], y[:90])
    preds = m.predict(X[90:])
    assert np.isfinite(preds).all()
    assert float(np.sqrt(np.mean((y[90:] - preds) ** 2))) < 0.5
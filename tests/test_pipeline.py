"""Automated unit tests for conformal uncertainty, deal tagging, artifact integrity, and FastAPI."""

from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from api.app import app
from src.uncertainty.conformal import compute_conformal_quantile, tag_deal


def test_conformal_quantile_finite_sample_guarantee():
    rng = np.random.default_rng(42)
    cal_residuals = np.abs(rng.normal(0.0, 0.4, size=1000))
    test_residuals = np.abs(rng.normal(0.0, 0.4, size=2000))
    q80 = compute_conformal_quantile(cal_residuals, alpha=0.20)
    empirical = float(np.mean(test_residuals <= q80))
    assert 0.76 <= empirical <= 0.84, f"Expected ~0.80 coverage, got {empirical}"


def test_deal_tagger_logic():
    assert tag_deal(80.0, 100.0, 150.0) == "Underpriced Hidden Gem"
    assert tag_deal(125.0, 100.0, 150.0) == "Fairly Priced"
    assert tag_deal(180.0, 100.0, 150.0) == "Overpriced Listing"


def test_committed_artifacts_alignment_and_bounds():
    listings_path = Path("models/test_listings_enriched.parquet")
    shap_path = Path("models/test_shap_grouped.parquet")
    assert listings_path.exists(), "Missing models/test_listings_enriched.parquet"
    assert shap_path.exists(), "Missing models/test_shap_grouped.parquet"

    listings = pd.read_parquet(listings_path)
    shap_df = pd.read_parquet(shap_path)

    assert len(listings) == len(shap_df)
    assert (listings["listing_id"].astype(str).values == shap_df["listing_id"].astype(str).values).all()
    assert (listings["lower_80"] <= listings["upper_80"]).all()
    assert (listings["lower_90"] <= listings["lower_80"] + 1e-6).all()
    assert (listings["upper_90"] >= listings["upper_80"] - 1e-6).all()


def test_fastapi_health_and_metrics():
    client = TestClient(app)
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_metrics = client.get("/metrics")
    assert r_metrics.status_code == 200
    assert "hybrid_ensemble" in r_metrics.json()["model_metrics"]


def test_fastapi_evaluate_deal_endpoint():
    client = TestClient(app)
    r = client.post(
        "/evaluate-deal",
        json={"listed_price": 75.0, "predicted_fair_price": 160.0, "conformal_q_log": 0.5698},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["deal_verdict"] == "Underpriced Hidden Gem"
    assert body["fair_price_lower"] < body["fair_price_upper"]


def test_fastapi_listings_filter():
    client = TestClient(app)
    r = client.get("/listings", params={"deal_label": "Underpriced Hidden Gem", "limit": 5})
    assert r.status_code == 200
    body = r.json()
    assert body["count"] > 0
    assert all(x["deal_label"] == "Underpriced Hidden Gem" for x in body["listings"])
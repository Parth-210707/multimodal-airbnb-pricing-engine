import json
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from api.app import app
from src.uncertainty.conformal import compute_conformal_quantile

client = TestClient(app)


def test_required_v2_artifacts_exist():
    required = [
        Path("models/live_lgbm_model.txt"),
        Path("models/live_model_schema.json"),
        Path("models/conformal_summary.json"),
        Path("models/all_model_metrics.json"),
        Path("models/test_listings_enriched.parquet"),
        Path("assets/model_ablation.png"),
        Path("assets/conformal_coverage.png"),
        Path("assets/conditional_coverage.png"),
    ]
    for path in required:
        assert path.exists(), f"Missing required artifact: {path}"


def test_live_schema_is_self_calibrated():
    with open("models/live_model_schema.json", "r", encoding="utf-8") as f:
        schema = json.load(f)
    assert schema["conformal_calibration_source"] == "live_lgbm_serving_cal_residuals"
    assert len(schema["allowed_markets"]) == 12
    assert "cleaning_fee_usd" in schema["numeric_features"]


def test_finite_sample_conformal_quantile_exact():
    residuals = np.arange(1, 101, dtype=float)
    assert compute_conformal_quantile(residuals, alpha=0.20) == 81.0
    assert compute_conformal_quantile(residuals, alpha=0.10) == 91.0


def test_health_endpoint():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["calibration_source"] == "live_lgbm_serving_cal_residuals"


def test_predict_valid_payload():
    payload = {
        "market": "New York",
        "room_type": "Entire home/apt",
        "property_type": "Apartment",
        "accommodates": 4,
        "bedrooms": 2,
        "beds": 2,
        "bathrooms": 1.5,
        "review_score": 95,
        "cleaning_fee_usd": 75,
    }
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    data = r.json()
    lo80, hi80 = data["interval_80_usd"]
    lo90, hi90 = data["interval_90_usd"]
    assert lo90 <= lo80 < data["predicted_price_usd"] < hi80 <= hi90


def test_predict_forbids_unknown_extra_fields():
    r = client.post("/predict", json={"market": "New York", "cleaning_fee_usd": 75, "num_amenities": 20})
    assert r.status_code == 422


def test_predict_rejects_unknown_market():
    r = client.post("/predict", json={"market": "Atlantis", "cleaning_fee_usd": 75})
    assert r.status_code == 422


def test_predict_rejects_unknown_room_type():
    r = client.post("/predict", json={"market": "New York", "room_type": "Spaceship"})
    assert r.status_code == 422


def test_predict_rejects_unknown_property_type():
    r = client.post("/predict", json={"market": "New York", "property_type": "Castle XYZ"})
    assert r.status_code == 422


def test_listings_happy_path_and_invalid_limit():
    r_bad = client.get("/listings?limit=-1")
    assert r_bad.status_code == 422
    r_ok = client.get("/listings?market=New York&limit=5")
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert len(body["items"]) == 5
    assert all(item["market"] == "New York" for item in body["items"])


def test_predict_cleaning_fee_sensitivity():
    base = {
        "market": "New York",
        "room_type": "Entire home/apt",
        "property_type": "Apartment",
        "accommodates": 4,
        "bedrooms": 2,
        "beds": 2,
        "bathrooms": 1.5,
        "review_score": 95,
    }
    r1 = client.post("/predict", json={**base, "cleaning_fee_usd": 75})
    r2 = client.post("/predict", json={**base, "cleaning_fee_usd": 500})
    assert r1.status_code == 200 and r2.status_code == 200
    assert r1.json()["predicted_price_usd"] != r2.json()["predicted_price_usd"]


def test_evaluate_deal_all_three_bands():
    r_within = client.post("/evaluate-deal", json={"market": "New York", "listed_price_usd": 120.0, "predicted_fair_price_usd": 125.0})
    r_below = client.post("/evaluate-deal", json={"market": "New York", "listed_price_usd": 15.0, "predicted_fair_price_usd": 200.0})
    r_above = client.post("/evaluate-deal", json={"market": "New York", "listed_price_usd": 900.0, "predicted_fair_price_usd": 125.0})
    assert r_within.status_code == 200 and "Within" in r_within.json()["price_band"]
    assert r_below.status_code == 200 and "Below" in r_below.json()["price_band"]
    assert r_above.status_code == 200 and "Above" in r_above.json()["price_band"]


def test_host_grouped_split_has_zero_overlap():
    from sklearn.model_selection import GroupShuffleSplit
    import pandas as pd

    hosts = np.repeat(np.arange(100), 3)
    df = pd.DataFrame({"host_id": hosts, "price_usd": np.linspace(50, 300, len(hosts))})
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tr_idx, te_idx = next(gss.split(df, groups=df["host_id"]))
    assert set(df.iloc[tr_idx]["host_id"]).isdisjoint(set(df.iloc[te_idx]["host_id"]))

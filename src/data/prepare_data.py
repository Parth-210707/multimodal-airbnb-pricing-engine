"""
Step 2: Load MongoDB/airbnb_embeddings, clean multimodal features,
engineer domain features, and create a leakage-free Host-Grouped
60% Train / 20% Calibration / 20% Test split.
"""

from __future__ import annotations

import gc
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from datasets import load_dataset
from sklearn.model_selection import GroupShuffleSplit


def load_config(config_path: str = "configs/config.yaml") -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def safe_float(val: Any, default: float = np.nan) -> float:
    if val is None:
        return default
    if isinstance(val, (int, float, np.number)):
        return float(val) if not np.isnan(val) else default
    if isinstance(val, dict):
        # Handle MongoDB Decimal128-style dicts if present
        for key in ("$numberDecimal", "$numberDouble", "$numberInt", "$numberLong"):
            if key in val:
                return safe_float(val[key], default)
        return default
    try:
        cleaned = str(val).replace("$", "").replace(",", "").strip()
        return float(cleaned) if cleaned else default
    except (ValueError, TypeError):
        return default


def safe_dict(val: Any) -> dict[str, Any]:
    if isinstance(val, dict):
        return val
    if isinstance(val, str):
        try:
            parsed = json.loads(val)
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}
    return {}


def safe_list(val: Any) -> list[Any]:
    if isinstance(val, list):
        return val
    if isinstance(val, np.ndarray):
        return val.tolist()
    return []


def haversine_km(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    r = 6371.0
    lat1_r, lon1_r = np.radians(lat1), np.radians(lon1)
    lat2_r, lon2_r = np.radians(lat2), np.radians(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def parse_embeddings(series: pd.Series, expected_dim: int) -> tuple[np.ndarray, np.ndarray]:
    """Convert embedding column to float16 matrix + boolean valid mask."""
    n = len(series)
    mat = np.zeros((n, expected_dim), dtype=np.float16)
    valid = np.zeros(n, dtype=bool)
    for i, item in enumerate(series):
        if item is None:
            continue
        arr = np.asarray(item, dtype=np.float32)
        if arr.ndim == 1 and arr.shape[0] == expected_dim and np.isfinite(arr).all():
            mat[i] = arr.astype(np.float16)
            valid[i] = True
    return mat, valid


def prepare_airbnb_dataset(config_path: str = "configs/config.yaml") -> dict[str, Any]:
    cfg = load_config(config_path)
    seed = int(cfg["project"]["seed"])
    min_price = float(cfg["data"]["min_price_usd"])
    max_price = float(cfg["data"]["max_price_usd"])
    hf_name = cfg["data"]["hf_dataset"]

    out_dir = Path("data")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/5] Loading Hugging Face dataset: {hf_name} ...")
    ds = load_dataset(hf_name, split="train")
    raw_df = ds.to_pandas()
    print(f"      Raw rows loaded: {len(raw_df):,}")

    print("[2/5] Parsing nested Airbnb metadata & multimodal embeddings ...")
    records = []
    for idx, row in raw_df.iterrows():
        address = safe_dict(row.get("address"))
        location = safe_dict(address.get("location"))
        coords = safe_list(location.get("coordinates"))
        lon = safe_float(coords[0]) if len(coords) >= 2 else np.nan
        lat = safe_float(coords[1]) if len(coords) >= 2 else np.nan

        host = safe_dict(row.get("host"))
        images = safe_dict(row.get("images"))
        review_scores = safe_dict(row.get("review_scores"))
        amenities = [str(a).lower() for a in safe_list(row.get("amenities"))]
        amenities_str = " | ".join(amenities)

        market = str(address.get("market") or "").strip()
        country = str(address.get("country") or "Unknown").strip()
        if not market:
            market = country

        description = str(row.get("description") or row.get("summary") or "").strip()
        name = str(row.get("name") or f"Listing {idx}").strip()

        records.append(
            {
                "listing_id": str(row.get("_id", idx)),
                "name": name,
                "description": description[:500],
                "picture_url": str(images.get("picture_url") or ""),
                "host_id": str(host.get("host_id") or f"unknown_host_{idx}"),
                "host_is_superhost": int(bool(host.get("host_is_superhost", False))),
                "host_listings_count": safe_float(host.get("host_total_listings_count", host.get("host_listings_count")), 1.0),
                "market": market,
                "country": country,
                "lat": lat,
                "lon": lon,
                "property_type": str(row.get("property_type") or "Other").strip(),
                "room_type": str(row.get("room_type") or "Other").strip(),
                "bed_type": str(row.get("bed_type") or "Real Bed").strip(),
                "cancellation_policy": str(row.get("cancellation_policy") or "moderate").strip(),
                "accommodates": safe_float(row.get("accommodates"), np.nan),
                "bedrooms": safe_float(row.get("bedrooms"), np.nan),
                "beds": safe_float(row.get("beds"), np.nan),
                "bathrooms": safe_float(row.get("bathrooms"), np.nan),
                "minimum_nights": safe_float(row.get("minimum_nights"), 1.0),
                "number_of_reviews": safe_float(row.get("number_of_reviews"), 0.0),
                "review_score": safe_float(review_scores.get("review_scores_rating"), np.nan),
                "cleaning_fee": safe_float(row.get("cleaning_fee"), 0.0),
                "guests_included": safe_float(row.get("guests_included"), 1.0),
                "amenity_count": len(amenities),
                "has_wifi": int("wifi" in amenities_str),
                "has_ac": int("air conditioning" in amenities_str),
                "has_kitchen": int("kitchen" in amenities_str),
                "has_pool": int("pool" in amenities_str),
                "has_parking": int("parking" in amenities_str),
                "desc_word_count": len(description.split()),
                "price": safe_float(row.get("price"), np.nan),
            }
        )

    df = pd.DataFrame(records)

    # Parse 512-dim CLIP image embeddings and 1536-dim text embeddings
    img_emb, img_ok = parse_embeddings(raw_df["image_embeddings"], expected_dim=512)
    txt_emb, txt_ok = parse_embeddings(raw_df["text_embeddings"], expected_dim=1536)

    del raw_df, ds
    gc.collect()

    print("[3/5] Filtering valid prices, coordinates & multimodal embeddings ...")
    valid_mask = (
        df["price"].between(min_price, max_price)
        & df["lat"].between(-90, 90)
        & df["lon"].between(-180, 180)
        & img_ok
        & txt_ok
    )

    df = df.loc[valid_mask].reset_index(drop=True)
    img_emb = img_emb[valid_mask.to_numpy()]
    txt_emb = txt_emb[valid_mask.to_numpy()]

    # Clean numeric edge cases & engineer ratios
    for col, fallback in [("accommodates", 2.0), ("bedrooms", 1.0), ("beds", 1.0), ("bathrooms", 1.0)]:
        df[col] = df[col].fillna(df[col].median() if df[col].notna().any() else fallback)
    df["review_score"] = df["review_score"].fillna(df["review_score"].median())
    df["minimum_nights"] = df["minimum_nights"].clip(lower=1.0, upper=90.0)
    df["host_listings_count"] = df["host_listings_count"].clip(lower=1.0, upper=100.0)
    df["cleaning_fee"] = df["cleaning_fee"].clip(lower=0.0, upper=500.0)

    df["beds_per_bedroom"] = df["beds"] / np.maximum(df["bedrooms"], 1.0)
    df["accommodates_per_bedroom"] = df["accommodates"] / np.maximum(df["bedrooms"], 1.0)
    df["log_price"] = np.log1p(df["price"])

    # Collapse rare markets (< 30 listings) into "Other" for clean UI & modeling
    market_counts = df["market"].value_counts()
    major_markets = set(market_counts[market_counts >= 30].index)
    df["market"] = df["market"].where(df["market"].isin(major_markets), "Other")

    # Distance to each market's median center (km)
    centers = df.groupby("market")[["lat", "lon"]].transform("median")
    df["dist_to_center_km"] = haversine_km(
        df["lat"].to_numpy(),
        df["lon"].to_numpy(),
        centers["lat"].to_numpy(),
        centers["lon"].to_numpy(),
    )

    print("[4/5] Creating leakage-free Host-Grouped 60 / 20 / 20 split ...")
    gss1 = GroupShuffleSplit(n_splits=1, test_size=cfg["data"]["test_ratio"], random_state=seed)
    train_cal_idx, test_idx = next(gss1.split(df, groups=df["host_id"]))

    cal_relative = cfg["data"]["cal_ratio"] / (1.0 - cfg["data"]["test_ratio"])
    gss2 = GroupShuffleSplit(n_splits=1, test_size=cal_relative, random_state=seed + 1)
    train_rel_idx, cal_rel_idx = next(gss2.split(df.iloc[train_cal_idx], groups=df.iloc[train_cal_idx]["host_id"]))

    train_idx = train_cal_idx[train_rel_idx]
    cal_idx = train_cal_idx[cal_rel_idx]

    df["split"] = "train"
    df.loc[cal_idx, "split"] = "cal"
    df.loc[test_idx, "split"] = "test"

    # Strict zero-leakage assertions
    train_hosts = set(df.loc[df["split"] == "train", "host_id"])
    cal_hosts = set(df.loc[df["split"] == "cal", "host_id"])
    test_hosts = set(df.loc[df["split"] == "test", "host_id"])
    assert len(train_hosts & cal_hosts) == 0, "Host leakage between train and cal!"
    assert len(train_hosts & test_hosts) == 0, "Host leakage between train and test!"
    assert len(cal_hosts & test_hosts) == 0, "Host leakage between cal and test!"

    print("[5/5] Saving processed Parquet + float16 embeddings + summary ...")
    df.to_parquet(out_dir / "listings_processed.parquet", index=False)
    np.save(out_dir / "image_embeddings.npy", img_emb)
    np.save(out_dir / "text_embeddings.npy", txt_emb)

    summary = {
        "total_clean_rows": int(len(df)),
        "unique_hosts": int(df["host_id"].nunique()),
        "splits": {k: int(v) for k, v in df["split"].value_counts().items()},
        "markets": {k: int(v) for k, v in df["market"].value_counts().items()},
        "price_usd": {
            "min": round(float(df["price"].min()), 2),
            "median": round(float(df["price"].median()), 2),
            "mean": round(float(df["price"].mean()), 2),
            "max": round(float(df["price"].max()), 2),
        },
        "embedding_shapes": {
            "image": list(img_emb.shape),
            "text": list(txt_emb.shape),
        },
        "zero_host_leakage_verified": True,
    }
    with open(out_dir / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== DATASET SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    prepare_airbnb_dataset()
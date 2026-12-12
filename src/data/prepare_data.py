"""
V2 Data Pipeline:
- Loads MongoDB/airbnb_embeddings
- Converts local listed prices to approximate USD via documented FX rates
- Applies market-wise 1st-99th percentile filtering (avoids uneven currency truncation)
- Performs Host-Grouped 60/20/20 Train/Cal/Test split + internal 85/15 train_fit/train_val
- Computes ALL imputations, rare-market collapses, and city centers STRICTLY on train_fit
"""

from __future__ import annotations

import gc
import json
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
    hf_name = cfg["data"]["hf_dataset"]
    fx_map: dict[str, float] = cfg["data"]["fx_to_usd"]
    q_low = float(cfg["data"]["price_quantile_low"])
    q_high = float(cfg["data"]["price_quantile_high"])
    min_mkt = int(cfg["data"]["min_market_count"])

    out_dir = Path(cfg["project"]["data_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/6] Loading Hugging Face dataset: {hf_name} ...")
    ds = load_dataset(hf_name, split="train")
    raw_df = ds.to_pandas()
    print(f"      Raw rows loaded: {len(raw_df):,}")

    print("[2/6] Parsing nested Airbnb metadata & multimodal embeddings ...")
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
        price_local = safe_float(row.get("price"), np.nan)
        fx = float(fx_map.get(market, 1.0))
        price_usd = price_local * fx if np.isfinite(price_local) else np.nan
        cleaning_local = safe_float(row.get("cleaning_fee"), 0.0)
        cleaning_usd = cleaning_local * fx

        records.append(
            {
                "listing_id": str(row.get("_id", idx)),
                "name": name,
                "description": description[:500],
                "picture_url": str(images.get("picture_url") or ""),
                "host_id": str(host.get("host_id") or f"unknown_host_{idx}"),
                "host_is_superhost": int(bool(host.get("host_is_superhost", False))),
                "host_listings_count": safe_float(
                    host.get("host_total_listings_count", host.get("host_listings_count")), 1.0
                ),
                "market_raw": market,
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
                "cleaning_fee_usd": cleaning_usd,
                "guests_included": safe_float(row.get("guests_included"), 1.0),
                "amenity_count": len(amenities),
                "has_wifi": int("wifi" in amenities_str),
                "has_ac": int("air conditioning" in amenities_str),
                "has_kitchen": int("kitchen" in amenities_str),
                "has_pool": int("pool" in amenities_str),
                "has_parking": int("parking" in amenities_str),
                "desc_word_count": len(description.split()),
                "price_local": price_local,
                "fx_rate_used": fx,
                "price_usd": price_usd,
            }
        )

    df = pd.DataFrame(records)
    img_emb, img_ok = parse_embeddings(raw_df["image_embeddings"], expected_dim=512)
    txt_emb, txt_ok = parse_embeddings(raw_df["text_embeddings"], expected_dim=1536)

    del raw_df, ds
    gc.collect()

    print("[3/6] Filtering valid coordinates, embeddings & positive prices ...")
    base_valid = (
        df["price_usd"].notna()
        & (df["price_usd"] >= 5.0)
        & df["lat"].between(-90, 90)
        & df["lon"].between(-180, 180)
        & img_ok
        & txt_ok
    )
    df = df.loc[base_valid].reset_index(drop=True)
    img_emb = img_emb[base_valid.to_numpy()]
    txt_emb = txt_emb[base_valid.to_numpy()]

    print("[4/6] Creating Host-Grouped 60 / 20 / 20 Split BEFORE any statistics ...")
    gss1 = GroupShuffleSplit(n_splits=1, test_size=float(cfg["data"]["test_ratio"]), random_state=seed)
    train_cal_idx, test_idx = next(gss1.split(df, groups=df["host_id"]))

    cal_rel = float(cfg["data"]["cal_ratio"]) / (1.0 - float(cfg["data"]["test_ratio"]))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=cal_rel, random_state=seed + 1)
    train_rel_idx, cal_rel_idx = next(
        gss2.split(df.iloc[train_cal_idx], groups=df.iloc[train_cal_idx]["host_id"])
    )
    train_idx = train_cal_idx[train_rel_idx]
    cal_idx = train_cal_idx[cal_rel_idx]

    # Internal host-grouped split inside train (train_fit / train_val) for early stopping & blend tuning
    gss3 = GroupShuffleSplit(n_splits=1, test_size=float(cfg["data"]["internal_val_ratio"]), random_state=seed + 2)
    tr_fit_rel, tr_val_rel = next(gss3.split(df.iloc[train_idx], groups=df.iloc[train_idx]["host_id"]))
    train_fit_idx = train_idx[tr_fit_rel]
    train_val_idx = train_idx[tr_val_rel]

    df["split"] = "train"
    df.loc[cal_idx, "split"] = "cal"
    df.loc[test_idx, "split"] = "test"

    df["sub_split"] = "train_fit"
    df.loc[train_val_idx, "sub_split"] = "train_val"
    df.loc[cal_idx, "sub_split"] = "cal"
    df.loc[test_idx, "sub_split"] = "test"

    # Market-wise 1%-99% price bounds fit STRICTLY on train_fit (zero test/cal leakage)
    print("[5/6] Fitting market collapse, price bounds, medians & city centers strictly on train_fit ...")
    fit_df = df.loc[df["sub_split"] == "train_fit"]

    mkt_counts = fit_df["market_raw"].value_counts()
    major_markets = set(mkt_counts[mkt_counts >= min_mkt].index)
    df["market"] = df["market_raw"].where(df["market_raw"].isin(major_markets), "Other")

    fit_df = df.loc[df["sub_split"] == "train_fit"]
    global_lo = float(fit_df["price_usd"].quantile(q_low))
    global_hi = float(fit_df["price_usd"].quantile(q_high))
    mkt_lo = fit_df.groupby("market")["price_usd"].quantile(q_low).to_dict()
    mkt_hi = fit_df.groupby("market")["price_usd"].quantile(q_high).to_dict()

    keep_price = np.array(
        [
            mkt_lo.get(m, global_lo) <= p <= mkt_hi.get(m, global_hi)
            for m, p in zip(df["market"], df["price_usd"])
        ],
        dtype=bool,
    )
    df = df.loc[keep_price].reset_index(drop=True)
    img_emb = img_emb[keep_price]
    txt_emb = txt_emb[keep_price]

    # Fit imputations & city centers strictly on train_fit
    fit_df = df.loc[df["sub_split"] == "train_fit"]
    medians = {
        col: float(fit_df[col].median())
        for col in ("accommodates", "bedrooms", "beds", "bathrooms", "review_score")
    }
    for col, med in medians.items():
        df[col] = df[col].fillna(med)

    df["minimum_nights"] = df["minimum_nights"].clip(lower=1.0, upper=90.0)
    df["host_listings_count"] = df["host_listings_count"].clip(lower=1.0, upper=100.0)
    df["cleaning_fee_usd"] = df["cleaning_fee_usd"].clip(lower=0.0, upper=500.0)
    df["beds_per_bedroom"] = df["beds"] / np.maximum(df["bedrooms"], 1.0)
    df["accommodates_per_bedroom"] = df["accommodates"] / np.maximum(df["bedrooms"], 1.0)
    df["log_price_usd"] = np.log1p(df["price_usd"])

    market_centers = fit_df.groupby("market")[["lat", "lon"]].median()
    global_lat = float(fit_df["lat"].median())
    global_lon = float(fit_df["lon"].median())
    center_lats = df["market"].map(market_centers["lat"]).fillna(global_lat).to_numpy()
    center_lons = df["market"].map(market_centers["lon"]).fillna(global_lon).to_numpy()
    df["dist_to_center_km"] = haversine_km(df["lat"].to_numpy(), df["lon"].to_numpy(), center_lats, center_lons)

    # Strict zero-leakage assertions across all 4 sub-splits
    host_sets = {s: set(df.loc[df["sub_split"] == s, "host_id"]) for s in ("train_fit", "train_val", "cal", "test")}
    for s1 in host_sets:
        for s2 in host_sets:
            if s1 < s2:
                assert len(host_sets[s1] & host_sets[s2]) == 0, f"Host leakage between {s1} and {s2}!"

    print("[6/6] Saving processed Parquet + float16 embeddings + train-fit metadata ...")
    df.to_parquet(out_dir / "listings_processed.parquet", index=False)
    np.save(out_dir / "image_embeddings.npy", img_emb)
    np.save(out_dir / "text_embeddings.npy", txt_emb)

    summary = {
        "total_clean_rows": int(len(df)),
        "unique_hosts": int(df["host_id"].nunique()),
        "sub_splits": {k: int(v) for k, v in df["sub_split"].value_counts().items()},
        "num_markets": int(df["market"].nunique()),
        "markets": {k: int(v) for k, v in df["market"].value_counts().items()},
        "price_usd": {
            "min": round(float(df["price_usd"].min()), 2),
            "median": round(float(df["price_usd"].median()), 2),
            "mean": round(float(df["price_usd"].mean()), 2),
            "max": round(float(df["price_usd"].max()), 2),
        },
        "train_fit_medians": medians,
        "train_fit_market_centers": {
            m: {"lat": round(float(r["lat"]), 5), "lon": round(float(r["lon"]), 5)}
            for m, r in market_centers.iterrows()
        },
        "zero_host_leakage_verified": True,
    }
    with open(out_dir / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== V2 DATASET SUMMARY (ALL USD, ZERO LEAKAGE) ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "train_fit_market_centers"}, indent=2))
    return summary


if __name__ == "__main__":
    prepare_airbnb_dataset()
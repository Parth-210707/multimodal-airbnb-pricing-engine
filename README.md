# Airbnb Pricing Benchmark & Mondrian Conformal Engine

<p align="left">
  <a href="https://multimodal-airbnb-pricing-engine-cpyxg5jrfk2utlthh8wrte.streamlit.app/">
    <img src="https://img.shields.io/badge/Live_Demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Live Demo" />
  </a>
  <a href="https://github.com/Parth-210707/multimodal-airbnb-pricing-engine/actions/workflows/ci.yml">
    <img src="https://img.shields.io/github/actions/workflow/status/Parth-210707/multimodal-airbnb-pricing-engine/ci.yml?style=for-the-badge&label=CI%20Tests&logo=githubactions&logoColor=white" alt="CI Tests" />
  </a>
  <a href="https://huggingface.co/datasets/MongoDB/airbnb_embeddings">
    <img src="https://img.shields.io/badge/Dataset-Hugging_Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Dataset" />
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-2EA44F?style=for-the-badge" alt="MIT License" />
  </a>
</p>

I built this project to test a straightforward question on the [`MongoDB/airbnb_embeddings`](https://huggingface.co/datasets/MongoDB/airbnb_embeddings) dataset (`5,555` raw listings across `12` global markets): **do frozen CLIP image embeddings (`512`-dim) and OpenAI text embeddings (`1536`-dim) actually improve Airbnb nightly price predictions over tabular features once data leakage and currency mismatches are fixed?**

**Short answer: no.** After grouping splits strictly by host, normalizing local currencies to USD, and checking paired 95% bootstrap confidence intervals on the unseen test split (`N = 878`), tabular LightGBM (`0.4673` Log-RMSE, `$34.50` MAE) matched or beat every multimodal variant (`multimodal_hybrid` vs `lgbm_tabular` delta `-0.0085`, 95% CI `[-0.0213, +0.0041]`). Notably, `multimodal_hybrid` edged out `lgbm_tabular` on the `cal` split (`0.4649` vs `0.4712`) before flipping on unseen `test` (`0.4758` vs `0.4673`), reinforcing that the difference is sampling noise at this dataset size (`2,326` training rows). Because of this negative multimodal finding, `lgbm_tabular` is selected for the conformal benchmark, paired with a standalone live FastAPI/Streamlit serving stack.

## Data Setup & Zero-Leakage Split

Raw prices in the dataset are stored in each city's local currency (HKD, TRY, BRL, CAD, AUD, EUR, USD). Filtering them on a single numeric cap truncates markets unevenly, so I first converted prices to approximate USD using explicit static FX rates (`$8.46` to `$1,169.48`, median `$72.80`) before applying per-market 1%-99% bounds.

To prevent the model from memorizing host pricing habits, the `4,512` clean listings (`4,240` unique hosts, verified zero host overlap) are split by `host_id` **before** any statistics are computed:

- `train_fit` (`2,326` rows): market collapse, 1%-99% per-market price bounds, median imputation, city center distances, SVD, and model fitting.
- `train_val` (`414` rows): LightGBM early stopping, PyTorch early stopping, and ensemble blend weights.
- `cal` (`894` rows): completely untouched during preprocessing and training; used only for finite-sample split conformal calibration.
- `test` (`878` rows): final unseen evaluation.

## Model Comparison (`N = 878`, USD)

To separate ensembling gains from modality gains, I included a tabular-only PyTorch MLP + LightGBM control ensemble (`tabular_control_ensemble`), along with an ablation dropping `cleaning_fee_usd` to check how much the model relies on host-set fees.

| Model | Log-RMSE | RMSE (USD) | MAE (USD) | R2 (Log) | R2 (Price) | MAPE (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`lgbm_tabular` (Selected)** | **0.4673** | **62.62** | **34.50** | **0.6222** | **0.5228** | **39.35** |
| `tabular_control_ensemble` | 0.4675 | 63.44 | 34.74 | 0.6218 | 0.5104 | 39.56 |
| `lgbm_tab_text` | 0.4716 | 62.74 | 34.95 | 0.6152 | 0.5211 | 40.52 |
| `lgbm_tab_image` | 0.4753 | 64.94 | 35.30 | 0.6091 | 0.4869 | 40.08 |
| `lgbm_tabular_no_cleaning_fee` | 0.4755 | 65.79 | 35.55 | 0.6089 | 0.4734 | 39.92 |
| `lgbm_multimodal` | 0.4757 | 65.05 | 35.59 | 0.6085 | 0.4851 | 40.23 |
| `multimodal_hybrid_ensemble` | 0.4758 | 64.41 | 35.47 | 0.6083 | 0.4951 | 40.91 |
| `pytorch_tabular_mlp` | 0.5136 | 70.46 | 38.71 | 0.5435 | 0.3960 | 45.24 |
| `pytorch_multimodal_net` | 0.5233 | 70.20 | 40.06 | 0.5262 | 0.4004 | 48.93 |
| `ridge_tabular` | 0.5385 | 158.63 | 42.75 | 0.4982 | -2.0620 | 54.59 |
| `naive_market_room_median` | 0.5884 | 81.70 | 42.87 | 0.4009 | 0.1878 | 46.25 |

Paired 95% bootstrap CIs (`1,000` resamples, Log-RMSE improvement):
- `multimodal_hybrid` vs `lgbm_tabular`: `-0.0085`, 95% CI `[-0.0213, +0.0041]` (not significant)
- `multimodal_hybrid` vs `tabular_control_ensemble`: `-0.0082`, 95% CI `[-0.0190, +0.0022]` (not significant)
- `tabular_control_ensemble` vs `lgbm_tabular`: `-0.0003`, 95% CI `[-0.0038, +0.0034]` (not significant)

Two quick notes from the table: dropping `cleaning_fee_usd` bumps Log-RMSE by `+0.0082` (helpful signal, not a crutch), and `ridge_tabular`'s negative price-space R2 (`-2.0620`) comes from linear log-space extrapolation blowing up on a few extreme listings after `expm1`.

<p align="center">
  <img src="assets/model_ablation.png" alt="Model Ablation" width="90%" />
</p>

## Global vs. Mondrian Conformal Prediction

A single global conformal quantile under-covered high-variance markets badly: Rio De Janeiro sat at `61.3%` and Istanbul at `67.0%` on an 80% target. Calibrating per-market **Mondrian quantiles** via the exact finite-sample k-th order statistic (`r[ceil((n+1)(1-alpha)) - 1]`) on the untouched `cal` split (`models/conformal_summary.json`, falling back to the global quantile when a market has `< 25` calibration rows) lifted both worst-covered markets sharply (`Rio 61.3% -> 81.1%`, `Istanbul 67.0% -> 86.8%`), with mixed shifts elsewhere given roughly +/-4 pp finite-sample noise at `N ~ 80-128` per market.

| Method | Target | Empirical Test Coverage | Median Width (USD) | Median Upper / Lower Ratio |
| :--- | :---: | :---: | :---: | :---: |
| Global Conformal | 80% | 78.47% | $78.54 | 2.86x |
| **Mondrian Conformal** | **80%** | **81.32%** | **$79.87** | **2.84x** |
| Global Conformal | 90% | 88.84% | $115.88 | 4.42x |
| **Mondrian Conformal** | **90%** | **91.34%** | **$115.74** | **3.99x** |

| Market | Test N | Global 80% Cov | Mondrian 80% Cov |
| :--- | :---: | :---: | :---: |
| Montreal | 128 | 82.81% | 80.47% |
| **Rio De Janeiro** | **111** | **61.26%** | **81.08%** |
| **Istanbul** | **106** | **66.98%** | **86.79%** |
| New York | 97 | 90.72% | 91.75% |
| Barcelona | 96 | 73.96% | 73.96% |
| Hong Kong | 95 | 78.95% | 78.95% |
| Porto | 91 | 87.91% | 81.32% |
| Sydney | 81 | 86.42% | 77.78% |
| Oahu | 29 | 79.31% | 68.97% |
| The Big Island | 20 | 80.00% | 80.00% |
| Maui | 16 | 81.25% | 81.25% |
| Other | 8 | 100.00% | 100.00% |

Across the `878` unseen test listings (80% Mondrian band): `714` (`81.3%`) fall `Within Fair Band`, `89` (`10.1%`) are `Above Fair Band (High-Price Outlier)`, and `75` (`8.5%`) are `Below Fair Band (Potential Deal / Anomaly)`.

<p align="center">
  <img src="assets/conditional_coverage.png" alt="Per-Market Conditional Coverage" width="90%" />
</p>
<p align="center">
  <img src="assets/conformal_coverage.png" alt="Conformal Coverage" width="90%" />
</p>

## Live Serving Model (`POST /predict`)

Real users entering a new listing do not have historical host stats or exact lat/lon coordinates handy, so the API and dashboard estimator serve a dedicated 48-feature pickle-free LightGBM booster (`models/live_lgbm_model.txt`) trained on user-supplied specs (`accommodates`, `bedrooms`, `beds`, `bathrooms`, `review_score`, `cleaning_fee_usd`, plus one-hot `market`, `room_type`, `property_type`). Its Mondrian quantiles (`models/live_model_schema.json`) are calibrated on **its own** `cal` residuals so the serving model and its intervals always match.

| Model | Features | Test Log-RMSE | Test MAE (USD) | Global 80% Cov | Mondrian 80% Cov | Median 80% Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `lgbm_tabular` (Benchmark) | Full tabular (incl. geo & host) | 0.4673 | $34.50 | 78.47% | 81.32% | 2.84x |
| `live_lgbm_serving` (`/predict`) | 48 user-input features | 0.4988 | $36.41 | 80.98% | 82.12% | 3.26x |

The FastAPI layer enforces `extra="forbid"` and returns HTTP `422` for unknown `market`, `room_type`, `property_type`, extra fields, or out-of-range `/listings?limit=` values.

## Running Locally

```bash
# 1. Start API and Streamlit dashboard
pip install -r requirements.txt
uvicorn api.app:app --reload
streamlit run dashboard/streamlit_app.py
```

Test live inference:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"market":"New York","room_type":"Entire home/apt","property_type":"Apartment","accommodates":4,"bedrooms":2,"beds":2,"bathrooms":1.5,"review_score":95,"cleaning_fee_usd":75}'
```

Reproduce the full training pipeline and test suite:

```bash
pip install -r requirements.txt -r requirements-train.txt
python run_all.py
pytest -q
```

## Limitations

- The dataset is a small, historical static single-snapshot sample (`4,512` clean rows) with no seasonality, calendar availability, or booking/occupancy outcomes; live estimator outputs reflect historical benchmark pricing, not current market rates.
- Both `cal` and `test` splits are filtered using `train_fit`-derived 1%-99% per-market price bounds, whereas live `/predict` traffic can include untrimmed luxury or edge-case listings.
- Local currencies are normalized with static approximate FX rates rather than historical daily exchange rates.
- Missing `cleaning_fee_usd` values are filled as `0` during data preparation (~36% of test rows have `$0`), so the cleaning-fee ablation conflates true `$0` fees with unreported fees; additionally, `cleaning_fee_usd` is host-set alongside nightly price, so live predictions for brand-new listings are sensitive to whatever fee the user estimates (default `$50`).
- Conformal bands are constant-width in log-space within each market (`~2.84x` benchmark, `~3.26x` live) and reflect unmeasured listing-level variance (interior quality, view, exact street block).
- Listings outside the 80% band are statistical residual outliers (including hostel dorms, specialty shoots, and data anomalies), not booking-verified bargains.
- Evaluation uses a single host-grouped split (`seed=42`) with paired bootstrap CIs on `test` rather than repeated outer K-fold cross-validation.

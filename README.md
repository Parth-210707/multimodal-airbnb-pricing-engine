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

**Short answer: no.** After grouping splits strictly by host, normalizing local currencies to USD, and checking paired 95% bootstrap confidence intervals on the unseen test split (`N = 878`), tabular LightGBM (`0.4680` Log-RMSE, `$34.38` MAE) matched or beat every multimodal variant (`multimodal_hybrid` vs `lgbm_tabular` delta `-0.0033`, 95% CI `[-0.0147, +0.0075]`). Multimodal hybrid actually led slightly on the `cal` split (`0.4618` vs `0.4715`) before flipping on `test` (`0.4713` vs `0.4680`), which further points to sampling noise at this dataset size (`2,326` training rows). Because of that, `lgbm_tabular` is the selected benchmark model, paired with per-market Mondrian conformal prediction intervals and a standalone live FastAPI/Streamlit serving stack.

## Data Setup & Zero-Leakage Split

Raw prices in the dataset are stored in each city's local currency (HKD, TRY, BRL, CAD, AUD, EUR, USD). Filtering them on a single numeric cap truncates markets unevenly, so I first converted prices to approximate USD using explicit static FX rates (`$8.46` to `$1,169.48`, median `$72.80`) before applying per-market 1%–99% bounds.

To prevent the model from memorizing host pricing habits, the `4,512` clean listings (`4,240` unique hosts, verified zero host overlap) are split by `host_id` **before** any statistics are computed:

- `train_fit` (`2,326` rows): market collapse, 1%–99% per-market price bounds, median imputation, city center distances, SVD, and model fitting.
- `train_val` (`414` rows): LightGBM early stopping, PyTorch early stopping, and ensemble blend weights.
- `cal` (`894` rows): completely untouched during preprocessing and training; used only for finite-sample split conformal calibration.
- `test` (`878` rows): final unseen evaluation.

## Model Comparison (`N = 878`, USD)

To separate ensembling gains from modality gains, I included a tabular-only PyTorch MLP + LightGBM control ensemble (`tabular_control_ensemble`), along with an ablation dropping `cleaning_fee_usd` to check how much the model relies on host-set fees.

| Model | Log-RMSE | RMSE (USD) | MAE (USD) | R2 (Log) | R2 (Price) | MAPE (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`lgbm_tabular` (Selected)** | **0.4680** | **62.46** | **34.38** | **0.6210** | **0.5254** | **39.32** |
| `tabular_control_ensemble` | 0.4684 | 63.36 | 34.59 | 0.6205 | 0.5115 | 39.52 |
| `lgbm_multimodal` | 0.4710 | 64.21 | 35.37 | 0.6162 | 0.4984 | 39.97 |
| `multimodal_hybrid_ensemble` | 0.4713 | 63.87 | 35.27 | 0.6157 | 0.5037 | 40.46 |
| `lgbm_tab_image` | 0.4716 | 64.08 | 35.24 | 0.6152 | 0.5003 | 39.76 |
| `lgbm_tab_text` | 0.4735 | 62.84 | 35.07 | 0.6120 | 0.5195 | 40.49 |
| `lgbm_tabular_no_cleaning_fee` | 0.4813 | 66.23 | 35.91 | 0.5992 | 0.4663 | 40.33 |
| `pytorch_tabular_mlp` | 0.5136 | 70.46 | 38.71 | 0.5435 | 0.3960 | 45.24 |
| `pytorch_multimodal_net` | 0.5233 | 70.20 | 40.06 | 0.5262 | 0.4004 | 48.93 |
| `ridge_tabular` | 0.5385 | 158.63 | 42.75 | 0.4982 | -2.0620 | 54.59 |

Paired 95% bootstrap CIs (`1,000` resamples, Log-RMSE improvement):
- `multimodal_hybrid` vs `lgbm_tabular`: `-0.0033`, 95% CI `[-0.0147, +0.0075]` (not significant)
- `multimodal_hybrid` vs `tabular_control_ensemble`: `-0.0029`, 95% CI `[-0.0127, +0.0061]` (not significant)
- `tabular_control_ensemble` vs `lgbm_tabular`: `-0.0004`, 95% CI `[-0.0038, +0.0031]` (not significant)

Two quick notes from the table: dropping `cleaning_fee_usd` bumps Log-RMSE by `+0.0133` (helpful signal, not a crutch), and `ridge_tabular`'s negative price-space R2 (`-2.0620`) comes from linear log-space extrapolation blowing up on a few extreme listings after `expm1`.

<p align="center">
  <img src="assets/model_ablation.png" alt="Model Ablation" width="90%" />
</p>

## Global vs. Mondrian Conformal Prediction

A single global conformal quantile under-covered high-variance markets badly: Rio De Janeiro sat at `62.2%` and Istanbul at `66.0%` on an 80% target. Calibrating per-market **Mondrian quantiles** on the untouched `cal` split (`models/conformal_summary.json`, falling back to the global quantile when a market has `< 25` calibration rows) fixed the two worst markets, with mixed shifts elsewhere (Montreal `81.3% -> 74.2%`, Sydney `87.7% -> 79.0%`, Barcelona flat at `72.9%`), which is expected given roughly +/-4 pp finite-sample noise at `N ≈ 80–128` per market.

| Method | Target | Empirical Test Coverage | Median Width (USD) | Median Upper / Lower Ratio |
| :--- | :---: | :---: | :---: | :---: |
| Global Conformal | 80% | 78.02% | $79.04 | 2.93x |
| **Mondrian Conformal** | **80%** | **80.75%** | **$79.72** | **2.86x** |
| Global Conformal | 90% | 89.75% | $116.24 | 4.54x |
| **Mondrian Conformal** | **90%** | **92.03%** | **$118.91** | **4.23x** |

| Market | Test N | Global 80% Cov | Mondrian 80% Cov |
| :--- | :---: | :---: | :---: |
| Montreal | 128 | 81.25% | 74.22% |
| **Rio De Janeiro** | **111** | **62.16%** | **85.59%** |
| **Istanbul** | **106** | **66.04%** | **81.13%** |
| New York | 97 | 89.69% | 89.69% |
| Barcelona | 96 | 72.92% | 72.92% |
| Hong Kong | 95 | 80.00% | 78.95% |
| Porto | 91 | 87.91% | 86.81% |
| Sydney | 81 | 87.65% | 79.01% |
| Oahu | 29 | 72.41% | 72.41% |
| The Big Island | 20 | 85.00% | 85.00% |
| Maui | 16 | 75.00% | 75.00% |
| Other | 8 | 100.00% | 100.00% |

Across the `878` unseen test listings (80% Mondrian band): `709` (`80.8%`) fall `Within Fair Band`, `91` (`10.4%`) are `Above Fair Band (High-Price Outlier)`, and `78` (`8.9%`) are `Below Fair Band (Potential Deal / Anomaly)`.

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
| `lgbm_tabular` (Benchmark) | Full tabular (incl. geo & host) | 0.4680 | $34.38 | 78.02% | 80.75% | 2.86x |
| `live_lgbm_serving` (`/predict`) | 48 user-input features | 0.5024 | $36.57 | 79.95% | 82.57% | 3.24x |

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

- The dataset is a small, single-snapshot sample (`4,512` clean rows) with no seasonality, calendar availability, or booking/occupancy outcomes.
- Both `cal` and `test` splits are filtered using `train_fit`-derived 1%–99% per-market price bounds, whereas live `/predict` traffic can include untrimmed luxury or edge-case listings.
- Local currencies are normalized with static approximate FX rates rather than historical daily exchange rates.
- `cleaning_fee_usd` is host-set alongside nightly price, so live predictions for brand-new listings are sensitive to whatever fee the user estimates (default `$50`).
- Prediction intervals remain wide (`~2.86x` benchmark, `~3.24x` live) because unmeasured property traits (interior finish, view, exact street block) drive a lot of nightly price variance.
- Listings outside the 80% band are statistical residual outliers (including hostel dorms, specialty shoots, and data anomalies), not booking-verified bargains.
- Evaluation uses a single host-grouped split with paired bootstrap CIs on `test` rather than repeated outer K-fold cross-validation.

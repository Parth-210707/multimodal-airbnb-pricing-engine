# Airbnb Pricing Benchmark & Mondrian Conformal Outlier Engine

[[https://github.com/Parth-210707/multimodal-airbnb-pricing-engine/actions/workflows/ci.yml/badge.svg]](https://github.com/Parth-210707/multimodal-airbnb-pricing-engine/actions)
[[https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B?logo=streamlit&logoColor=white]](https://multimodal-airbnb-pricing-engine-cpyxg5jrfk2utlthh8wrte.streamlit.app/)
[[https://img.shields.io/badge/License-MIT-green.svg]](LICENSE)

An end-to-end pricing benchmark, uncertainty quantification, and live inference system built on the Hugging Face [`MongoDB/airbnb_embeddings`](https://huggingface.co/datasets/MongoDB/airbnb_embeddings) dataset (`5,555` raw listings across `12` global markets with tabular specs, `512`-dim CLIP image embeddings, and `1536`-dim OpenAI text embeddings).

**Key Empirical Finding (No Overclaiming):** Under strict zero-leakage host-grouped splits (`N = 4,512` clean listings, `2,326` training rows) and FX-normalized USD pricing, adding frozen CLIP image and text embeddings does **not** yield a statistically significant improvement over well-engineered tabular LightGBM (`0.4680` Log-RMSE / `$34.38` MAE; paired 95% bootstrap CI `[-0.0147, +0.0075]` crosses zero). Because of this negative multimodal finding, **`lgbm_tabular`** is selected as the primary production pricing and conformal model.

---

## Live Links & Artifacts

- **Interactive Dashboard:** [Streamlit Cloud Live App](https://multimodal-airbnb-pricing-engine-cpyxg5jrfk2utlthh8wrte.streamlit.app/) (includes a live new-listing USD price + Mondrian interval estimator)
- **Live Inference API:** FastAPI `POST /predict` powered by a pickle-free LightGBM text booster (`models/live_lgbm_model.txt`) and per-market Mondrian quantiles (`models/conformal_metrics.json`)

---

## Leakage-Free Experimental Design

1. **Host-Grouped 4-Way Split Before Any Statistics:** Listings are grouped strictly by `host_id` (`4,240` unique hosts; `zero_host_leakage_verified = true`) into:
   - `train_fit` (`2,326` rows) — feature fitting, market collapse, 1%–99% per-market outlier bounds, median imputation, city centers, SVD, and model training
   - `train_val` (`414` rows) — LightGBM early stopping, PyTorch early stopping, and ensemble blend tuning
   - `cal` (`894` rows) — **100% untouched** during preprocessing, training, and tuning; reserved exclusively for finite-sample conformal calibration
   - `test` (`878` rows) — final unseen evaluation
2. **USD Currency Normalization:** Raw local-currency prices across markets (HKD, TRY, BRL, CAD, AUD, EUR, USD) are converted to approximate USD (`price_usd`) using explicit static FX rates before per-market percentile filtering (`$8.46`–`$1,169.48`, median `$72.80`), avoiding uneven local-currency truncation.
3. **Control & Feature Ablations:** Includes a **Tabular-Only PyTorch MLP + LightGBM Control Ensemble** (to separate ensembling gains from modality gains) and a **`cleaning_fee_usd` ablation** to quantify reliance on price-adjacent host fees.

---

## 10-Model Unseen Test Benchmark (`N = 878`, USD)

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

### Paired 95% Bootstrap Confidence Intervals (`n_boot = 1,000`, Log-RMSE Improvement)

| Comparison | Point Delta | 95% Bootstrap CI | Statistically Significant? |
| :--- | :---: | :---: | :---: |
| `multimodal_hybrid` vs `lgbm_tabular` | `-0.0033` | `[-0.0147, +0.0075]` | **No** |
| `multimodal_hybrid` vs `tabular_control_ensemble` | `-0.0029` | `[-0.0127, +0.0061]` | **No** |
| `tabular_control_ensemble` vs `lgbm_tabular` | `-0.0004` | `[-0.0038, +0.0031]` | **No** |

- Removing `cleaning_fee_usd` increases Log-RMSE modestly from `0.4680` to `0.4813` (`+0.0133`), confirming it helps as a size/service signal without dominating the model.

[assets/model_comparison.png]

---

## Global vs. Mondrian Conformal Prediction

A single global conformal quantile under-covers high-variance markets like Rio De Janeiro (`62.2%`) and Istanbul (`66.0%`). Applying **Mondrian (per-market) finite-sample split conformal calibration** on the untouched `cal` split (`894` rows, with global fallback for small markets) stabilizes market-level coverage while tightening the median upper/lower interval ratio.

| Method | Target | Empirical Test Coverage | Median Width (USD) | Median Upper / Lower Ratio |
| :--- | :---: | :---: | :---: | :---: |
| Global Conformal | 80% | 78.02% | $79.04 | 2.93x |
| **Mondrian Conformal** | **80%** | **80.75%** | **$79.72** | **2.86x** |
| Global Conformal | 90% | 89.75% | $116.24 | 4.54x |
| **Mondrian Conformal** | **90%** | **92.03%** | **$118.91** | **4.23x** |

### Per-Market 80% Conditional Coverage (Unseen Test, `N = 878`)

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

**Price-Band Outlier Counts (80% Mondrian Band, `N = 878`):**
- `Within Fair Band`: `709` (`80.8%`)
- `Above Fair Band (High-Price Outlier)`: `91` (`10.4%`)
- `Below Fair Band (Potential Deal / Anomaly)`: `78` (`8.9%`)

[assets/conditional_coverage.png]
[assets/conformal_intervals.png]

---

## Quickstart

### 1. Run Serving Stack (API + Dashboard)
```bash
pip install -r requirements.txt
uvicorn api.app:app --reload
streamlit run dashboard/streamlit_app.py
```

### 2. Live Price Prediction Example (`POST /predict`)
```bash
curl -X POST [http://127.0.0.1:8000/predict](http://127.0.0.1:8000/predict) \
  -H "Content-Type: application/json" \
  -d '{"market":"New York","room_type":"Entire home/apt","property_type":"Apartment","accommodates":4,"bedrooms":2,"beds":2,"bathrooms":1.5,"cleaning_fee_usd":75,"num_amenities":20,"review_score":95}'
```

### 3. Reproduce Full Training Pipeline & Tests
```bash
pip install -r requirements.txt -r requirements-train.txt
python run_all.py
pytest -q
```

---

## Limitations & Honest Caveats

- **Small Static Snapshot:** The dataset contains `4,512` usable listings from a single historical snapshot (`MongoDB/airbnb_embeddings`) without seasonality, calendar availability, or dynamic demand signals.
- **Approximate Static FX Rates:** Local prices are converted to USD via fixed approximate exchange rates; historical FX fluctuations are not modeled.
- **Wide Prediction Bands (`~2.86x`):** Nightly rental prices exhibit high idiosyncratic variance (interior quality, view, exact street block) not captured by tabular features or frozen embeddings.
- **Statistical Outliers, Not Verified Deals:** Listings flagged `Below Fair Band` or `Above Fair Band` are residual tail outliers (which include hostel dorms, data anomalies, and specialty rentals), not booking-validated bargains.
- **Single Host-Grouped Split:** Uncertainty is quantified via paired bootstrap CIs on the unseen test split (`N = 878`) and untouched conformal calibration (`N = 894`), rather than repeated outer K-fold CV.

# Multimodal Airbnb Dynamic Pricing & Hidden-Deal Detector

<p>
  <a href="https://multimodal-airbnb-pricing-engine-cpyxg5jrfk2utlthh8wrte.streamlit.app/"><img src="https://img.shields.io/badge/Live%20Demo-Streamlit-ff4b4b?logo=streamlit&logoColor=white" alt="Live Demo" /></a>
  <a href="https://github.com/Parth-210707/multimodal-airbnb-pricing-engine/actions/workflows/ci.yml">
    <img src="https://github.com/Parth-210707/multimodal-airbnb-pricing-engine/actions/workflows/ci.yml/badge.svg" alt="CI Status" />
  </a>
  <img src="https://img.shields.io/badge/Python-3.11-blue" alt="Python 3.11" />
  <img src="https://img.shields.io/badge/PyTorch-Multimodal%20Attention-ee4c2c" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Uncertainty-Split%20Conformal-0f766e" alt="Split Conformal" />
</p>

An end-to-end **3-Modality Machine Learning & Deep Learning pricing system** that combines **CLIP listing photo embeddings (512-dim)**, **listing description text embeddings (1536-dim)**, and **structured property specifications** to estimate fair nightly prices, construct finite-sample **Split Conformal Prediction intervals**, and detect **Underpriced Hidden Gems** vs. **Overpriced Listings** across 12 global Airbnb markets.

## Key Results (Unseen Host-Grouped Test Split, N = 891)

### 1. Multimodal Ablation Study
All preprocessing, SVD projections, and early-stopping validation were fit strictly inside the training split with **zero shared hosts** across Train (2,649), Calibration (901), and Test (891).

| Model | Test Log-RMSE | Test RMSE (Local) | Test MAE (Local) | Test R2 (Log) | Test R2 (Price) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Ridge Regression (Tabular Only) | 0.5107 | 136.11 | 77.96 | 0.6726 | 0.5411 |
| PyTorch 3-Branch Attention Net | 0.4868 | 124.63 | 73.77 | 0.7025 | 0.6153 |
| LightGBM (Tabular + Text SVD) | 0.4764 | 120.31 | 68.54 | 0.7151 | 0.6415 |
| LightGBM (Tabular + Image SVD) | 0.4753 | 121.26 | 68.76 | 0.7164 | 0.6358 |
| LightGBM (Tabular Only) | 0.4732 | 119.62 | **67.79** | 0.7189 | 0.6456 |
| LightGBM (Full Multimodal SVD) | 0.4716 | 120.21 | 68.29 | 0.7208 | 0.6421 |
| **Hybrid Ensemble (PyTorch + LGBM)** | **0.4617** | **118.84** | 68.05 | **0.7324** | **0.6502** |

*Takeaway:* While standalone PyTorch trails tree-based LightGBM on tabular-heavy features, combining the PyTorch 3-branch multimodal attention network with Multimodal LightGBM delivers the best test performance across Log-RMSE (0.4617, -9.6% vs. Ridge and -2.4% vs. Tabular LightGBM), RMSE (118.84), and R2 (0.7324 log / 0.6502 price).

<p><img src="assets/model_ablation.png" alt="Multimodal Ablation Study" width="760" /></p>

### 2. Split Conformal Uncertainty & Deal Detection
Using the untouched 901-row calibration split, finite-sample Split Conformal Prediction in log-price space produces multiplicative fair-price bands that closely match nominal guarantees on unseen test listings:

| Confidence Level | Target Coverage | Empirical Test Coverage | Conformal Quantile (Log) | Median Band Width (Local) |
| :--- | :---: | :---: | :---: | :---: |
| **80% Band** | 80.0% | **81.59%** | 0.5698 | 154.72 |
| **90% Band** | 90.0% | **89.34%** | 0.7318 | 205.60 |

- **80% Deal Breakdown (N = 891):** 727 Fairly Priced (81.6%), **82 Underpriced Hidden Gems** (9.2%), and **82 Overpriced Listings** (9.2%) — symmetric tail counts confirm unbiased predictions.

<p><img src="assets/conformal_coverage.png" alt="Split Conformal Coverage" width="760" /></p>
<p><img src="assets/deal_distribution.png" alt="Deal Distribution Across Markets" width="760" /></p>

## Quickstart
- Install: `pip install -r requirements.txt`
- Run automated tests: `python -m pytest -v`
- Start FastAPI server (works on fresh clone using committed Parquet artifacts): `uvicorn api.app:app --reload`
- Launch Map-First Streamlit app: `streamlit run dashboard/streamlit_app.py`

## Dataset Attribution & Limitations
- **Dataset:** MongoDB/airbnb_embeddings on Hugging Face (5,555 raw listings -> 4,441 clean multimodal listings with 512-dim CLIP image embeddings and 1536-dim text embeddings).
- **Local Currency Note:** Prices in the source dataset are reported in each market's local listed currency (e.g., HKD for Hong Kong, EUR for Barcelona/Porto, USD for New York). Modeling in log1p(price) with market features handles scale differences cleanly, and the UI explicitly labels prices as local listed currency.
- **Offline Snapshot:** Listings represent a static historical snapshot rather than live seasonal demand.


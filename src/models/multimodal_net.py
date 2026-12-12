"""
V2 Neural & Ensemble Evaluation:
- Trains BOTH a Tabular-Only PyTorch MLP (control) AND a 3-Branch Multimodal PyTorch Net
- Tunes ensemble blend weights strictly on train_val (cal split stays 100% UNTOUCHED!)
- Compares Tabular-Only Control Ensemble vs. Multimodal Hybrid Ensemble with 95% Paired Bootstrap CI
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.models.baselines import (
    NUMERIC_COLS,
    build_tabular_preprocessor,
    compute_metrics,
    load_config,
)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TabularMLP(nn.Module):
    """Control neural baseline using tabular features only."""

    def __init__(self, tab_dim: int, hidden_dim: int = 128, dropout: float = 0.25) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(tab_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x_tab: torch.Tensor) -> torch.Tensor:
        return self.net(x_tab).squeeze(-1)


class MultimodalFusionNet(nn.Module):
    """3-Branch Multimodal Fusion Network (Tabular + 1536-dim Text + 512-dim CLIP Image)."""

    def __init__(
        self,
        tab_dim: int,
        txt_dim: int = 1536,
        img_dim: int = 512,
        branch_dim: int = 64,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.tab_encoder = nn.Sequential(
            nn.Linear(tab_dim, branch_dim * 2),
            nn.LayerNorm(branch_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(branch_dim * 2, branch_dim),
            nn.LayerNorm(branch_dim),
            nn.GELU(),
        )
        self.txt_encoder = nn.Sequential(
            nn.Linear(txt_dim, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(dropout + 0.15),
            nn.Linear(192, branch_dim),
            nn.LayerNorm(branch_dim),
            nn.GELU(),
        )
        self.img_encoder = nn.Sequential(
            nn.Linear(img_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout + 0.15),
            nn.Linear(128, branch_dim),
            nn.LayerNorm(branch_dim),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(branch_dim * 3, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def forward(self, x_tab: torch.Tensor, x_txt: torch.Tensor, x_img: torch.Tensor) -> torch.Tensor:
        h = torch.cat(
            [self.tab_encoder(x_tab), self.txt_encoder(x_txt), self.img_encoder(x_img)],
            dim=-1,
        )
        return self.head(h).squeeze(-1)


def _train_torch_model(
    model: nn.Module,
    train_tensors: tuple[np.ndarray, ...],
    val_tensors: tuple[np.ndarray, ...],
    y_fit: np.ndarray,
    y_val: np.ndarray,
    net_cfg: dict[str, Any],
    device: torch.device,
) -> nn.Module:
    ds = TensorDataset(*[torch.tensor(t, dtype=torch.float32) for t in train_tensors], torch.tensor(y_fit, dtype=torch.float32))
    loader = DataLoader(ds, batch_size=int(net_cfg["batch_size"]), shuffle=True)

    opt = torch.optim.AdamW(model.parameters(), lr=float(net_cfg["lr"]), weight_decay=float(net_cfg["weight_decay"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(net_cfg["epochs"]))
    crit = nn.SmoothL1Loss(beta=0.25)

    best_rmse = float("inf")
    best_state = None
    bad_epochs = 0

    for _ in range(int(net_cfg["epochs"])):
        model.train()
        for batch in loader:
            *xs, by = [b.to(device) for b in batch]
            opt.zero_grad()
            loss = crit(model(*xs), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        vp = _predict_torch(model, val_tensors, device)
        v_rmse = float(np.sqrt(np.mean((y_val - vp) ** 2)))
        if v_rmse < best_rmse:
            best_rmse = v_rmse
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= int(net_cfg["patience"]):
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def _predict_torch(model: nn.Module, tensors: tuple[np.ndarray, ...], device: torch.device, batch_size: int = 256) -> np.ndarray:
    model.eval()
    ds = TensorDataset(*[torch.tensor(t, dtype=torch.float32) for t in tensors])
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    out = []
    for batch in loader:
        xs = [b.to(device) for b in batch]
        out.append(model(*xs).cpu().numpy())
    return np.concatenate(out)


def tune_blend_weight(y_val: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> float:
    """Tune ensemble weight strictly on train_val to minimize Log-RMSE."""
    best_w, best_rmse = 0.5, float("inf")
    for w in np.linspace(0.0, 1.0, 21):
        rmse = float(np.sqrt(np.mean((y_val - (w * pred_a + (1.0 - w) * pred_b)) ** 2)))
        if rmse < best_rmse:
            best_rmse, best_w = rmse, float(w)
    return round(best_w, 2)


def paired_bootstrap_log_rmse_diff(
    y_true: np.ndarray,
    pred_baseline: np.ndarray,
    pred_candidate: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Positive diff = candidate improves (lowers) Log-RMSE over baseline."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    sq_base = (y_true - pred_baseline) ** 2
    sq_cand = (y_true - pred_candidate) ** 2
    point_diff = float(np.sqrt(np.mean(sq_base)) - np.sqrt(np.mean(sq_cand)))

    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[b] = np.sqrt(np.mean(sq_base[idx])) - np.sqrt(np.mean(sq_cand[idx]))

    ci_lo, ci_hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
    return {
        "point_improvement_log_rmse": round(point_diff, 4),
        "ci_95_low": round(ci_lo, 4),
        "ci_95_high": round(ci_hi, 4),
        "statistically_significant_at_95pct": bool(ci_lo > 0.0),
    }


def train_multimodal_network(config_path: str = "configs/config.yaml") -> dict[str, Any]:
    cfg = load_config(config_path)
    seed = int(cfg["project"]["seed"])
    net_cfg = cfg["neural"]
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Tabular Control MLP + 3-Branch Multimodal Net on: {device}")

    data_dir = Path(cfg["project"]["data_dir"])
    models_dir = Path(cfg["project"]["models_dir"])

    df = pd.read_parquet(data_dir / "listings_processed.parquet")
    img_emb = np.load(data_dir / "image_embeddings.npy").astype(np.float32)
    txt_emb = np.load(data_dir / "text_embeddings.npy").astype(np.float32)

    img_emb = img_emb / np.maximum(np.linalg.norm(img_emb, axis=1, keepdims=True), 1e-8)
    txt_emb = txt_emb / np.maximum(np.linalg.norm(txt_emb, axis=1, keepdims=True), 1e-8)

    fit_idx = np.where(df["sub_split"] == "train_fit")[0]
    val_idx = np.where(df["sub_split"] == "train_val")[0]
    cal_idx = np.where(df["sub_split"] == "cal")[0]
    test_idx = np.where(df["sub_split"] == "test")[0]

    pre = build_tabular_preprocessor(NUMERIC_COLS)
    X_tab_fit = pre.fit_transform(df.iloc[fit_idx]).astype(np.float32)
    X_tab_val = pre.transform(df.iloc[val_idx]).astype(np.float32)
    X_tab_cal = pre.transform(df.iloc[cal_idx]).astype(np.float32)
    X_tab_test = pre.transform(df.iloc[test_idx]).astype(np.float32)

    y_fit = df.iloc[fit_idx]["log_price_usd"].to_numpy(dtype=np.float32)
    y_val = df.iloc[val_idx]["log_price_usd"].to_numpy(dtype=np.float32)
    y_cal = df.iloc[cal_idx]["log_price_usd"].to_numpy(dtype=np.float32)
    y_test = df.iloc[test_idx]["log_price_usd"].to_numpy(dtype=np.float32)

    # 1. Control: Tabular-Only PyTorch MLP
    tab_mlp = TabularMLP(X_tab_fit.shape[1], hidden_dim=128, dropout=float(net_cfg["dropout"])).to(device)
    tab_mlp = _train_torch_model(tab_mlp, (X_tab_fit,), (X_tab_val,), y_fit, y_val, net_cfg, device)
    p_val_tab_dl = _predict_torch(tab_mlp, (X_tab_val,), device)
    p_cal_tab_dl = _predict_torch(tab_mlp, (X_tab_cal,), device)
    p_test_tab_dl = _predict_torch(tab_mlp, (X_tab_test,), device)

    # 2. Multimodal: PyTorch 3-Branch Fusion Net
    set_seed(seed)
    mm_net = MultimodalFusionNet(
        tab_dim=X_tab_fit.shape[1],
        txt_dim=txt_emb.shape[1],
        img_dim=img_emb.shape[1],
        branch_dim=int(net_cfg["branch_dim"]),
        dropout=float(net_cfg["dropout"]),
    ).to(device)
    mm_net = _train_torch_model(
        mm_net,
        (X_tab_fit, txt_emb[fit_idx], img_emb[fit_idx]),
        (X_tab_val, txt_emb[val_idx], img_emb[val_idx]),
        y_fit,
        y_val,
        net_cfg,
        device,
    )
    p_val_mm_dl = _predict_torch(mm_net, (X_tab_val, txt_emb[val_idx], img_emb[val_idx]), device)
    p_cal_mm_dl = _predict_torch(mm_net, (X_tab_cal, txt_emb[cal_idx], img_emb[cal_idx]), device)
    p_test_mm_dl = _predict_torch(mm_net, (X_tab_test, txt_emb[test_idx], img_emb[test_idx]), device)

    # Load LightGBM predictions
    base_val = pd.read_parquet(models_dir / "baseline_preds_val.parquet")
    base_cal = pd.read_parquet(models_dir / "baseline_preds_cal.parquet")
    base_test = pd.read_parquet(models_dir / "baseline_preds_test.parquet")
    with open(models_dir / "baseline_metrics.json", "r", encoding="utf-8") as f:
        all_metrics = json.load(f)

    # Tune BOTH blend weights strictly on train_val (cal remains 100% untouched!)
    w_tab_ctrl = tune_blend_weight(y_val, p_val_tab_dl, base_val["pred_lgbm_tabular"].to_numpy())
    p_cal_tab_ens = w_tab_ctrl * p_cal_tab_dl + (1.0 - w_tab_ctrl) * base_cal["pred_lgbm_tabular"].to_numpy()
    p_test_tab_ens = w_tab_ctrl * p_test_tab_dl + (1.0 - w_tab_ctrl) * base_test["pred_lgbm_tabular"].to_numpy()

    w_mm_ens = tune_blend_weight(y_val, p_val_mm_dl, base_val["pred_lgbm_multimodal"].to_numpy())
    p_cal_mm_ens = w_mm_ens * p_cal_mm_dl + (1.0 - w_mm_ens) * base_cal["pred_lgbm_multimodal"].to_numpy()
    p_test_mm_ens = w_mm_ens * p_test_mm_dl + (1.0 - w_mm_ens) * base_test["pred_lgbm_multimodal"].to_numpy()

    all_metrics["pytorch_tabular_mlp"] = {"cal": compute_metrics(y_cal, p_cal_tab_dl), "test": compute_metrics(y_test, p_test_tab_dl)}
    all_metrics["tabular_control_ensemble"] = {"dl_weight_tuned_on_val": w_tab_ctrl, "cal": compute_metrics(y_cal, p_cal_tab_ens), "test": compute_metrics(y_test, p_test_tab_ens)}
    all_metrics["pytorch_multimodal_net"] = {"cal": compute_metrics(y_cal, p_cal_mm_dl), "test": compute_metrics(y_test, p_test_mm_dl)}
    all_metrics["multimodal_hybrid_ensemble"] = {"dl_weight_tuned_on_val": w_mm_ens, "cal": compute_metrics(y_cal, p_cal_mm_ens), "test": compute_metrics(y_test, p_test_mm_ens)}

    # Paired 95% Bootstrap CIs (Honest Statistical Significance Testing)
    bootstrap_tests = {
        "multimodal_hybrid_vs_lgbm_tabular": paired_bootstrap_log_rmse_diff(
            y_test, base_test["pred_lgbm_tabular"].to_numpy(), p_test_mm_ens, n_boot=1000, seed=seed
        ),
        "multimodal_hybrid_vs_tabular_control_ensemble": paired_bootstrap_log_rmse_diff(
            y_test, p_test_tab_ens, p_test_mm_ens, n_boot=1000, seed=seed
        ),
        "tabular_control_ensemble_vs_lgbm_tabular": paired_bootstrap_log_rmse_diff(
            y_test, base_test["pred_lgbm_tabular"].to_numpy(), p_test_tab_ens, n_boot=1000, seed=seed
        ),
    }

    out_cal = base_cal.copy()
    out_cal["pred_pytorch_tabular_mlp"] = p_cal_tab_dl
    out_cal["pred_tabular_control_ensemble"] = p_cal_tab_ens
    out_cal["pred_pytorch_multimodal"] = p_cal_mm_dl
    out_cal["pred_multimodal_hybrid_ensemble"] = p_cal_mm_ens
    out_cal.to_parquet(models_dir / "multimodal_preds_cal.parquet", index=False)

    out_test = base_test.copy()
    out_test["pred_pytorch_tabular_mlp"] = p_test_tab_dl
    out_test["pred_tabular_control_ensemble"] = p_test_tab_ens
    out_test["pred_pytorch_multimodal"] = p_test_mm_dl
    out_test["pred_multimodal_hybrid_ensemble"] = p_test_mm_ens
    out_test.to_parquet(models_dir / "multimodal_preds_test.parquet", index=False)

    payload = {"models": all_metrics, "bootstrap_significance": bootstrap_tests}
    with open(models_dir / "all_model_metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("\n=== V2 FULL MODEL COMPARISON (TEST SPLIT, USD) ===")
    print(pd.DataFrame([{"model": k, **v["test"]} for k, v in all_metrics.items()]).to_string(index=False))
    print("\n=== PAIRED 95% BOOTSTRAP CI TESTS (LOG-RMSE IMPROVEMENT) ===")
    print(json.dumps(bootstrap_tests, indent=2))

    del tab_mlp, mm_net
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return payload


if __name__ == "__main__":
    train_multimodal_network()
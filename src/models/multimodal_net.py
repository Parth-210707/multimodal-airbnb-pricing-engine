"""
Step 4: PyTorch 3-Branch Multimodal Gated Attention Network
(Tabular + Full 1536-dim Text + Full 512-dim CLIP Image)
+ Hybrid Ensemble (PyTorch Multimodal + LightGBM Multimodal).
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
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, TensorDataset

from src.models.baselines import (
    build_tabular_preprocessor,
    compute_metrics,
    load_config,
)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class MultimodalGatedNet(nn.Module):
    """
    3-Branch Multimodal Pricing Network with a Learnable Cross-Modal Attention Gate:
      - Tabular branch  -> branch_dim
      - Text branch     -> branch_dim (1536-dim embeddings)
      - Image branch    -> branch_dim (512-dim CLIP embeddings)
    Learns per-listing softmax modality weights (w_tab, w_txt, w_img)
    and fuses gated representations + residual tabular skip connection.
    """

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
            nn.Linear(txt_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout + 0.10),
            nn.Linear(256, branch_dim),
            nn.LayerNorm(branch_dim),
            nn.GELU(),
        )

        self.img_encoder = nn.Sequential(
            nn.Linear(img_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout + 0.10),
            nn.Linear(128, branch_dim),
            nn.LayerNorm(branch_dim),
            nn.GELU(),
        )

        # Learnable Cross-Modal Attention Gate -> outputs 3 weights per listing
        self.gate = nn.Sequential(
            nn.Linear(branch_dim * 3, 64),
            nn.GELU(),
            nn.Linear(64, 3),
        )

        # Prediction head on gated fused representation + concatenated modalities
        self.head = nn.Sequential(
            nn.Linear(branch_dim * 4, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def forward(
        self, x_tab: torch.Tensor, x_txt: torch.Tensor, x_img: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h_tab = self.tab_encoder(x_tab)
        h_txt = self.txt_encoder(x_txt)
        h_img = self.img_encoder(x_img)

        concat = torch.cat([h_tab, h_txt, h_img], dim=-1)
        attn_weights = torch.softmax(self.gate(concat), dim=-1)  # (B, 3)

        # Weighted fusion of the 3 modality vectors
        stacked = torch.stack([h_tab, h_txt, h_img], dim=1)  # (B, 3, D)
        gated_sum = (stacked * attn_weights.unsqueeze(-1)).sum(dim=1)  # (B, D)

        fused = torch.cat([gated_sum, concat], dim=-1)  # (B, 4*D)
        pred_log_price = self.head(fused).squeeze(-1)
        return pred_log_price, attn_weights


@torch.no_grad()
def predict_model(
    model: nn.Module,
    x_tab: np.ndarray,
    x_txt: np.ndarray,
    x_img: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    ds = TensorDataset(
        torch.tensor(x_tab, dtype=torch.float32),
        torch.tensor(x_txt, dtype=torch.float32),
        torch.tensor(x_img, dtype=torch.float32),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    preds, weights = [], []
    for bt, bx, bi in loader:
        bt, bx, bi = bt.to(device), bx.to(device), bi.to(device)
        p, w = model(bt, bx, bi)
        preds.append(p.cpu().numpy())
        weights.append(w.cpu().numpy())
    return np.concatenate(preds), np.vstack(weights)


def train_multimodal_network(config_path: str = "configs/config.yaml") -> dict[str, Any]:
    cfg = load_config(config_path)
    seed = int(cfg["project"]["seed"])
    net_cfg = cfg["multimodal_net"]
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training PyTorch 3-Branch Multimodal Attention Net on: {device}")

    data_dir = Path("data")
    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(data_dir / "listings_processed.parquet")
    img_emb = np.load(data_dir / "image_embeddings.npy").astype(np.float32)
    txt_emb = np.load(data_dir / "text_embeddings.npy").astype(np.float32)

    # L2-normalize embeddings for stable neural optimization
    img_emb = img_emb / np.maximum(np.linalg.norm(img_emb, axis=1, keepdims=True), 1e-8)
    txt_emb = txt_emb / np.maximum(np.linalg.norm(txt_emb, axis=1, keepdims=True), 1e-8)

    train_idx = np.where(df["split"] == "train")[0]
    cal_idx = np.where(df["split"] == "cal")[0]
    test_idx = np.where(df["split"] == "test")[0]

    # Internal host-grouped 85/15 split inside train for early stopping & blend tuning
    # (keeps cal_idx 100% untouched for pure Split Conformal Prediction!)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed + 10)
    tr_rel, val_rel = next(gss.split(df.iloc[train_idx], groups=df.iloc[train_idx]["host_id"]))
    tr_idx = train_idx[tr_rel]
    val_idx = train_idx[val_rel]

    pre = build_tabular_preprocessor()
    X_tab_tr = pre.fit_transform(df.iloc[tr_idx]).astype(np.float32)
    X_tab_val = pre.transform(df.iloc[val_idx]).astype(np.float32)
    X_tab_cal = pre.transform(df.iloc[cal_idx]).astype(np.float32)
    X_tab_test = pre.transform(df.iloc[test_idx]).astype(np.float32)

    y_tr = df.iloc[tr_idx]["log_price"].to_numpy(dtype=np.float32)
    y_val = df.iloc[val_idx]["log_price"].to_numpy(dtype=np.float32)
    y_cal = df.iloc[cal_idx]["log_price"].to_numpy(dtype=np.float32)
    y_test = df.iloc[test_idx]["log_price"].to_numpy(dtype=np.float32)

    train_ds = TensorDataset(
        torch.tensor(X_tab_tr),
        torch.tensor(txt_emb[tr_idx]),
        torch.tensor(img_emb[tr_idx]),
        torch.tensor(y_tr),
    )
    train_loader = DataLoader(train_ds, batch_size=int(net_cfg["batch_size"]), shuffle=True)

    model = MultimodalGatedNet(
        tab_dim=X_tab_tr.shape[1],
        txt_dim=txt_emb.shape[1],
        img_dim=img_emb.shape[1],
        branch_dim=int(net_cfg["branch_dim"]),
        dropout=float(net_cfg["dropout"]),
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(net_cfg["lr"]),
        weight_decay=float(net_cfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=int(net_cfg["epochs"])
    )
    criterion = nn.SmoothL1Loss(beta=0.25)

    best_val_rmse = float("inf")
    best_state = None
    patience_counter = 0
    patience = int(net_cfg["patience"])

    for epoch in range(1, int(net_cfg["epochs"]) + 1):
        model.train()
        for bt, bx, bi, by in train_loader:
            bt, bx, bi, by = bt.to(device), bx.to(device), bi.to(device), by.to(device)
            optimizer.zero_grad()
            preds, _ = model(bt, bx, bi)
            loss = criterion(preds, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()

        val_preds, _ = predict_model(model, X_tab_val, txt_emb[val_idx], img_emb[val_idx], device)
        val_rmse = float(np.sqrt(np.mean((y_val - val_preds) ** 2)))

        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if epoch % 5 == 0 or epoch == 1:
            print(f"  Epoch {epoch:02d} | Internal Val Log-RMSE: {val_rmse:.4f} (Best: {best_val_rmse:.4f})")

        if patience_counter >= patience:
            print(f"  Early stopping at epoch {epoch} (best val log_rmse={best_val_rmse:.4f})")
            break

    assert best_state is not None
    model.load_state_dict(best_state)
    torch.save(best_state, models_dir / "multimodal_net.pt")

    # Predict on cal and test splits
    p_cal_dl, w_cal = predict_model(model, X_tab_cal, txt_emb[cal_idx], img_emb[cal_idx], device)
    p_test_dl, w_test = predict_model(model, X_tab_test, txt_emb[test_idx], img_emb[test_idx], device)

    # Load LightGBM multimodal predictions for Hybrid Ensemble
    base_cal = pd.read_parquet(models_dir / "baseline_preds_cal.parquet")
    base_test = pd.read_parquet(models_dir / "baseline_preds_test.parquet")
    with open(models_dir / "baseline_metrics.json", "r", encoding="utf-8") as f:
        all_metrics = json.load(f)

    # Fixed 50/50 or grid-free 0.45 DL + 0.55 LightGBM hybrid blend
    # (avoids overfitting cal split so Split Conformal stays 100% valid!)
    dl_weight = 0.45
    p_cal_hybrid = dl_weight * p_cal_dl + (1.0 - dl_weight) * base_cal["pred_lgbm_multimodal"].to_numpy()
    p_test_hybrid = dl_weight * p_test_dl + (1.0 - dl_weight) * base_test["pred_lgbm_multimodal"].to_numpy()

    all_metrics["pytorch_multimodal_attn"] = {
        "cal": compute_metrics(y_cal, p_cal_dl),
        "test": compute_metrics(y_test, p_test_dl),
    }
    all_metrics["hybrid_ensemble"] = {
        "dl_weight": dl_weight,
        "cal": compute_metrics(y_cal, p_cal_hybrid),
        "test": compute_metrics(y_test, p_test_hybrid),
    }

    # Save enriched cal & test prediction tables
    out_cal = base_cal.copy()
    out_cal["pred_pytorch_multimodal"] = p_cal_dl
    out_cal["pred_hybrid_ensemble"] = p_cal_hybrid
    out_cal["attn_tabular"] = w_cal[:, 0]
    out_cal["attn_text"] = w_cal[:, 1]
    out_cal["attn_image"] = w_cal[:, 2]
    out_cal.to_parquet(models_dir / "multimodal_preds_cal.parquet", index=False)

    out_test = base_test.copy()
    out_test["pred_pytorch_multimodal"] = p_test_dl
    out_test["pred_hybrid_ensemble"] = p_test_hybrid
    out_test["attn_tabular"] = w_test[:, 0]
    out_test["attn_text"] = w_test[:, 1]
    out_test["attn_image"] = w_test[:, 2]
    out_test.to_parquet(models_dir / "multimodal_preds_test.parquet", index=False)

    with open(models_dir / "all_model_metrics.json", "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)

    print("\n=== FULL 7-MODEL COMPARISON (TEST SPLIT) ===")
    rows = []
    for name, m in all_metrics.items():
        rows.append({"model": name, **m["test"]})
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n=== LEARNED MODALITY ATTENTION WEIGHTS (TEST MEAN) ===")
    print(
        f"  Tabular Specs: {w_test[:, 0].mean()*100:.1f}% | "
        f"Text Description: {w_test[:, 1].mean()*100:.1f}% | "
        f"CLIP Photo: {w_test[:, 2].mean()*100:.1f}%"
    )

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return all_metrics


if __name__ == "__main__":
    train_multimodal_network()
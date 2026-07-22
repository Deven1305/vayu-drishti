"""
PhysicsCNNLSTM — full spatial+temporal model for Colab/Kaggle P100 (16 GB).

Architecture:
  SpatialCNN  : Conv2d(26->64->128, kernel 5×5, BN, GELU) on each day's spatial patch
  TemporalLSTM: 128-dim, 2-layer, unidirectional, applied across 7-day sequence
  Fusion      : concat(CNN_last, LSTM_last) -> Linear(256->128) -> 2×Dropout(0.15) -> 5-head output

Loss:
  HuberLoss(δ=50) + β·MSE(pred_PM2.5, pm25_phys) + γ·mean(ReLU(-pred)²)
  β=0.15 (ablate vs β=0), γ=0.05

MC-Dropout inference: keep dropout ON, T=100 passes -> mean + std.

INPUT shapes (all collocation outputs must be saved to Drive first):
  X_spatial  : (N, 7, 26, H, W)   – daily 0.1° patches, 26 features, 7-day window
  X_physics  : (N, 5)             – pm25_phys and derived priors per sample
  y_targets  : (N, 5)             – [PM2.5, NO2, SO2, CO, O3]

Colab setup:
  from google.colab import drive
  drive.mount('/content/drive')
  DATA_DIR = '/content/drive/MyDrive/aqi_hcho_data/processed'

This file runs on Kaggle P100 / Colab without modification.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Set DATA_DIR via env var or default for Colab
DATA_DIR  = Path(os.environ.get("AQI_DATA_DIR",
                                "/content/drive/MyDrive/aqi_hcho_data/processed"))
CKPT_DIR  = Path(os.environ.get("AQI_CKPT_DIR",
                                "/content/drive/MyDrive/aqi_hcho_data/checkpoints"))
CKPT_DIR.mkdir(parents=True, exist_ok=True)

N_FEATURES = 26
SEQ_LEN    = 7
N_POLLUTANTS = 5   # PM2.5, NO2, SO2, CO, O3


# -- Dataset -------------------------------------------------------------------

class SpatialAQIDataset(Dataset):
    """
    Expects NPY files written by collocate_all.py:
      X_spatial.npy   (N, 7, 26, H, W)
      X_physics.npy   (N, 5)
      y_targets.npy   (N, 5)
    """

    def __init__(self, data_dir: Path, split: str) -> None:
        self.X_spatial = np.load(data_dir / f"X_spatial_{split}.npy",  mmap_mode="r")
        self.X_physics = np.load(data_dir / f"X_physics_{split}.npy",  mmap_mode="r")
        self.y         = np.load(data_dir / f"y_targets_{split}.npy",  mmap_mode="r")

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return (
            torch.tensor(self.X_spatial[idx], dtype=torch.float32),
            torch.tensor(self.X_physics[idx], dtype=torch.float32),
            torch.tensor(self.y[idx],          dtype=torch.float32),
        )


# -- Spatial CNN ---------------------------------------------------------------

class SpatialCNN(nn.Module):
    """
    Per-timestep 2D CNN over the India grid patch.

    Input : (B, C_in=26, H, W)
    Output: (B, 128) feature vector
    """

    def __init__(self, in_channels: int = N_FEATURES) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 64,  kernel_size=5, padding=2), nn.BatchNorm2d(64),  nn.GELU(),
            nn.Conv2d(64,          128, kernel_size=5, padding=2), nn.BatchNorm2d(128), nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).flatten(1)  # (B, 128)


# -- Full model ----------------------------------------------------------------

class PhysicsCNNLSTM(nn.Module):
    """
    PhysicsCNNLSTM as specified in the hackathon compute strategy.

    Two ablation modes (controlled by beta in the loss, NOT by model weights):
      β=0   -> standard supervised only
      β=0.15 -> physics-consistent (headline result)
    """

    def __init__(self, n_features: int = N_FEATURES,
                 lstm_hidden: int = 128,
                 fusion_hidden: int = 256,
                 n_pollutants: int = N_POLLUTANTS,
                 dropout: float = 0.15) -> None:
        super().__init__()
        self.spatial_cnn = SpatialCNN(n_features)

        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=lstm_hidden,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
        )

        self.fusion = nn.Sequential(
            nn.Linear(lstm_hidden + 128, fusion_hidden),  # LSTM last + CNN last day
            nn.GELU(),
            nn.Dropout(dropout),          # kept ON at inference -> MC-Dropout
            nn.Linear(fusion_hidden, 128),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Per-pollutant heads
        self.heads = nn.ModuleList([nn.Linear(128, 1) for _ in range(n_pollutants)])

    def encode_spatial(self, x_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        x_seq: (B, T, C, H, W) -> CNN per time-step -> (B, T, 128)
        Returns CNN sequence and last-day CNN feature.
        """
        B, T, C, H, W = x_seq.shape
        flat  = x_seq.view(B * T, C, H, W)
        feats = self.spatial_cnn(flat).view(B, T, -1)   # (B, T, 128)
        return feats, feats[:, -1, :]                   # seq, last day

    def forward(self, x_seq: torch.Tensor,
                x_phys: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        x_seq : (B, T, C, H, W)
        x_phys: (B, 5) physics priors — not used in fusion here; fed into loss externally
        Returns: (B, N_POLLUTANTS)
        """
        cnn_seq, cnn_last = self.encode_spatial(x_seq)
        lstm_out, _       = self.lstm(cnn_seq)           # (B, T, 128)
        lstm_last         = lstm_out[:, -1, :]           # (B, 128)

        fused = self.fusion(torch.cat([lstm_last, cnn_last], dim=1))  # (B, 128)
        return torch.stack([h(fused).squeeze(-1) for h in self.heads], dim=1)  # (B, P)

    def mc_predict(self, x_seq: torch.Tensor,
                   x_phys: Optional[torch.Tensor] = None,
                   T: int = 100) -> tuple[torch.Tensor, torch.Tensor]:
        """MC-Dropout: dropout stays ON (train mode) for T stochastic passes."""
        self.train()
        preds = torch.stack([self(x_seq, x_phys) for _ in range(T)], dim=0)  # (T, B, P)
        return preds.mean(0), preds.std(0)


# -- Loss ----------------------------------------------------------------------

class PhysicsLoss(nn.Module):
    """
    HuberLoss(δ=50) + β·MSE(pred_PM2.5, pm25_phys) + γ·non-negativity.

    ABLATION: set beta=0.0 to drop physics consistency term.
    Compare spatial-CV R² and rural extrapolation between β=0 and β=0.15.
    """

    def __init__(self, delta: float = 50.0,
                 beta: float = 0.15, gamma: float = 0.05) -> None:
        super().__init__()
        self.huber = nn.HuberLoss(delta=delta)
        self.mse   = nn.MSELoss()
        self.beta  = beta
        self.gamma = gamma

    def forward(self, pred: torch.Tensor, target: torch.Tensor,
                pm25_phys: Optional[torch.Tensor] = None) -> torch.Tensor:
        loss = self.huber(pred, target)
        if self.beta > 0 and pm25_phys is not None:
            loss = loss + self.beta * self.mse(pred[:, 0], pm25_phys)
        neg_penalty = torch.mean(torch.relu(-pred) ** 2)
        return loss + self.gamma * neg_penalty


# -- Training loop -------------------------------------------------------------

def train_epoch(model: PhysicsCNNLSTM, loader: DataLoader,
                optim: torch.optim.Optimizer,
                criterion: PhysicsLoss) -> float:
    model.train()
    total = 0.0
    for Xs, Xp, y in loader:
        Xs, Xp, y = Xs.to(DEVICE), Xp.to(DEVICE), y.to(DEVICE)
        optim.zero_grad()
        pred = model(Xs, Xp)
        pm25_phys = Xp[:, 0] if Xp.shape[1] > 0 else None
        loss = criterion(pred, y, pm25_phys)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()
        total += loss.item() * len(y)
    return total / len(loader.dataset)


@torch.no_grad()
def eval_epoch(model: PhysicsCNNLSTM, loader: DataLoader,
               criterion: PhysicsLoss) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    total, preds, trues = 0.0, [], []
    for Xs, Xp, y in loader:
        Xs, Xp, y = Xs.to(DEVICE), Xp.to(DEVICE), y.to(DEVICE)
        pred = model(Xs, Xp)
        pm25_phys = Xp[:, 0] if Xp.shape[1] > 0 else None
        loss = criterion(pred, y, pm25_phys)
        total += loss.item() * len(y)
        preds.append(pred.cpu().numpy())
        trues.append(y.cpu().numpy())
    return total / len(loader.dataset), np.vstack(preds), np.vstack(trues)


def train(beta: float = 0.15, epochs: int = 100) -> None:
    """
    Full training run. Call twice (beta=0 and beta=0.15) for the headline ablation.

    Checkpoints every epoch to Drive (survives Colab disconnects).
    """
    print(f"\n[CNN-LSTM] Training  β={beta}  device={DEVICE}")

    # -- Try to load real data; fall back to synthetic -------------------------
    try:
        train_ds = SpatialAQIDataset(DATA_DIR, "train")
        val_ds   = SpatialAQIDataset(DATA_DIR, "val")
        print(f"[CNN-LSTM] Real data loaded: train={len(train_ds)}, val={len(val_ds)}")
    except FileNotFoundError:
        print("[CNN-LSTM] Spatial NPY files not found — running synthetic smoke test  # TODO: real data")
        # Synthetic: 512 samples, 7 days, 26 features, 8×8 patch
        B, T, C, H, W, P = 512, SEQ_LEN, N_FEATURES, 8, 8, N_POLLUTANTS
        rng = np.random.default_rng(0)
        Xs = rng.normal(0, 1, (B, T, C, H, W)).astype(np.float32)
        Xp = rng.uniform(0, 1, (B, 5)).astype(np.float32)
        y  = rng.uniform(10, 400, (B, P)).astype(np.float32)
        from torch.utils.data import TensorDataset
        full = TensorDataset(torch.tensor(Xs), torch.tensor(Xp), torch.tensor(y))
        split = int(0.8 * B)
        train_ds = torch.utils.data.Subset(full, range(split))
        val_ds   = torch.utils.data.Subset(full, range(split, B))

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True,  num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=16, shuffle=False, num_workers=2, pin_memory=True)

    model     = PhysicsCNNLSTM().to(DEVICE)
    criterion = PhysicsLoss(beta=beta)
    optim     = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epochs)

    best_val  = float("inf")
    patience_ctr = 0
    patience     = 20

    # Resume from last checkpoint if it exists
    last_ckpt = sorted(CKPT_DIR.glob(f"cnnlstm_b{int(beta*100):03d}_ep*.pt"))
    start_epoch = 1
    if last_ckpt:
        ck = torch.load(last_ckpt[-1], map_location=DEVICE)
        model.load_state_dict(ck["model"])
        optim.load_state_dict(ck["optim"])
        start_epoch = ck["epoch"] + 1
        print(f"[CNN-LSTM] Resumed from epoch {ck['epoch']}")

    for epoch in range(start_epoch, epochs + 1):
        tr_loss = train_epoch(model, train_loader, optim, criterion)
        va_loss, va_pred, va_true = eval_epoch(model, val_loader, criterion)
        scheduler.step()

        if epoch % 5 == 0:
            r2_pm25 = float(np.corrcoef(va_true[:, 0], va_pred[:, 0])[0, 1]) ** 2
            print(f"  Ep {epoch}/{epochs}  train={tr_loss:.2f}  val={va_loss:.2f}  PM2.5_R²={r2_pm25:.4f}")

        # Checkpoint every epoch to Drive
        ckpt_path = CKPT_DIR / f"cnnlstm_b{int(beta*100):03d}_ep{epoch:03d}.pt"
        torch.save({"epoch": epoch, "model": model.state_dict(),
                    "optim": optim.state_dict(), "val_loss": va_loss}, ckpt_path)

        if va_loss < best_val:
            best_val = va_loss
            patience_ctr = 0
            torch.save(model.state_dict(), CKPT_DIR / f"cnnlstm_b{int(beta*100):03d}_best.pt")
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                print(f"[CNN-LSTM] Early stop epoch {epoch}")
                break

    print(f"[CNN-LSTM] Done  best_val_loss={best_val:.3f}")


if __name__ == "__main__":
    # Ablation: train β=0 then β=0.15 — compare in 03_evaluate
    train(beta=0.0,  epochs=100)
    train(beta=0.15, epochs=100)


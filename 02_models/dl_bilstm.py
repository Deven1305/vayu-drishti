"""
DL Model: BiLSTM + MLP head for AQI prediction with MC-Dropout uncertainty.

Architecture:
  Input  : (batch, seq_len, n_features)  – sliding window of seq_len days
  BiLSTM : hidden=128, num_layers=2, dropout=0.30 (between layers)
  Fusion : LayerNorm -> Linear(256->128) -> GELU -> Dropout(0.15) -> Linear(128->1)
  Output : scalar AQI per time-step (last step only)

MC-Dropout inference (T=50 forward passes with dropout ON):
  -> mean AQI  + std (uncertainty layer)

Loss: HuberLoss(δ=50) + γ·ReLU(-pred)² penalty (non-negativity)

Local laptop (RTX 5050 8GB) training: ~30 min for 50 epochs.
Colab/Kaggle: use cnn_lstm_model.py for the full spatial model.

Run:
    python 02_models/dl_bilstm.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PROC_DIR   = ROOT / "data" / "processed"
MODEL_DIR  = ROOT / "models" / "checkpoints"
OUTPUT_DIR = ROOT / "outputs" / "maps"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[DL] Device: {DEVICE}")

SEQ_LEN    = 7      # rolling 7-day window
BATCH_SIZE = 256
EPOCHS     = 80
LR         = 1e-3
WD         = 1e-4
PATIENCE   = 15
GAMMA      = 0.05   # non-negativity penalty weight


# -- Dataset -------------------------------------------------------------------

class AQISequenceDataset(Dataset):
    """
    Sliding window dataset.

    Groups by City to avoid leaking future info from a different city
    into a city's sequence.
    """

    def __init__(self, X: np.ndarray, y: np.ndarray,
                 meta: pd.DataFrame, seq_len: int = SEQ_LEN) -> None:
        self.seq_len = seq_len
        self.samples: list[tuple[np.ndarray, float]] = []

        for city in meta["City"].unique():
            mask = (meta["City"] == city).values
            Xc = X[mask]
            yc = y[mask]
            for i in range(seq_len, len(Xc)):
                self.samples.append((Xc[i - seq_len : i], float(yc[i])))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x, label = self.samples[idx]
        return (torch.tensor(x, dtype=torch.float32),
                torch.tensor(label, dtype=torch.float32))


# -- Model ---------------------------------------------------------------------

class BiLSTMAQI(nn.Module):
    """
    Bidirectional LSTM for AQI regression with MC-Dropout uncertainty.

    During inference call mc_predict() which keeps dropout ON for T passes.
    """

    def __init__(self, n_features: int, hidden: int = 128,
                 num_layers: int = 2, dropout: float = 0.30) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        lstm_out = hidden * 2  # bidirectional

        self.head = nn.Sequential(
            nn.LayerNorm(lstm_out),
            nn.Linear(lstm_out, 128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F) -> take last time-step output
        out, _ = self.lstm(x)          # (B, T, 2*hidden)
        last   = out[:, -1, :]         # (B, 2*hidden)
        return self.head(last).squeeze(-1)  # (B,)

    def mc_predict(self, x: torch.Tensor, T: int = 50) -> tuple[torch.Tensor, torch.Tensor]:
        """MC-Dropout: keep model in train mode for T stochastic passes."""
        self.train()
        preds = torch.stack([self(x) for _ in range(T)], dim=0)  # (T, B)
        return preds.mean(0), preds.std(0)


# -- Loss ----------------------------------------------------------------------

class PhysicsHuberLoss(nn.Module):
    def __init__(self, delta: float = 50.0, gamma: float = GAMMA) -> None:
        super().__init__()
        self.huber = nn.HuberLoss(delta=delta)
        self.gamma = gamma

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = self.huber(pred, target)
        # Non-negativity penalty
        neg_penalty = torch.mean(torch.relu(-pred) ** 2)
        return loss + self.gamma * neg_penalty


# -- Training ------------------------------------------------------------------

def train_epoch(model: nn.Module, loader: DataLoader,
                optim: torch.optim.Optimizer,
                criterion: nn.Module,
                grad_clip: float = 1.0) -> float:
    model.train()
    total_loss = 0.0
    for Xb, yb in loader:
        Xb, yb = Xb.to(DEVICE), yb.to(DEVICE)
        optim.zero_grad()
        pred = model(Xb)
        loss = criterion(pred, yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optim.step()
        total_loss += loss.item() * len(yb)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def eval_epoch(model: nn.Module, loader: DataLoader,
               criterion: nn.Module) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    all_pred, all_true = [], []
    for Xb, yb in loader:
        Xb, yb = Xb.to(DEVICE), yb.to(DEVICE)
        pred = model(Xb)
        loss = criterion(pred, yb)
        total_loss += loss.item() * len(yb)
        all_pred.append(pred.cpu().numpy())
        all_true.append(yb.cpu().numpy())
    return (total_loss / len(loader.dataset),
            np.concatenate(all_pred),
            np.concatenate(all_true))


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    eps  = 1e-9
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae  = float(mean_absolute_error(y_true, y_pred))
    r2   = float(r2_score(y_true, y_pred))
    r    = float(np.corrcoef(y_true, y_pred)[0, 1])
    return dict(RMSE=rmse, MAE=mae, R=r, R2=r2)


# -- MC calibration plot -------------------------------------------------------

def calibration_plot(model: nn.Module, loader: DataLoader,
                     T: int = 50, n_pi: int = 9) -> None:
    """90% prediction-interval coverage plot."""
    model.train()  # keep dropout ON
    all_mean, all_std, all_true = [], [], []
    with torch.no_grad():
        for Xb, yb in loader:
            Xb = Xb.to(DEVICE)
            mean_, std_ = model.mc_predict(Xb, T=T)
            all_mean.append(mean_.cpu().numpy())
            all_std.append(std_.cpu().numpy())
            all_true.append(yb.numpy())

    mean_ = np.concatenate(all_mean)
    std_  = np.concatenate(all_std)
    true_ = np.concatenate(all_true)

    alphas   = np.linspace(0.05, 0.95, n_pi)
    coverage = []
    for alpha in alphas:
        z   = float(np.abs(np.percentile(np.random.randn(100_000), (1 - alpha) / 2 * 100 + 50)))
        lo  = mean_ - z * std_
        hi  = mean_ + z * std_
        cov = float(np.mean((true_ >= lo) & (true_ <= hi)))
        coverage.append(cov)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(alphas, coverage, "o-", color="steelblue", label="Observed coverage")
    ax.plot([0, 1], [0, 1], "r--", label="Perfect calibration")
    ax.set_xlabel("Nominal coverage")
    ax.set_ylabel("Actual coverage")
    ax.set_title("MC-Dropout Calibration")
    ax.legend()
    plt.tight_layout()
    out = OUTPUT_DIR / "dl_calibration.png"
    fig.savefig(out, dpi=150)
    plt.close()
    print(f"[DL] Calibration plot -> {out}")


# -- main ----------------------------------------------------------------------

def main() -> None:
    X    = np.load(PROC_DIR / "X_features.npy")
    y    = np.load(PROC_DIR / "y_aqi.npy")
    meta = pd.read_parquet(PROC_DIR / "meta.parquet")

    train_mask = (meta["split"] == "train").values
    val_mask   = (meta["split"] == "val").values
    test_mask  = (meta["split"] == "test").values

    meta_train = meta[train_mask].reset_index(drop=True)
    meta_val   = meta[val_mask].reset_index(drop=True)
    meta_test  = meta[test_mask].reset_index(drop=True)

    train_ds = AQISequenceDataset(X[train_mask], y[train_mask], meta_train)
    val_ds   = AQISequenceDataset(X[val_mask],   y[val_mask],   meta_val)
    test_ds  = AQISequenceDataset(X[test_mask],  y[test_mask],  meta_test) if test_mask.any() else None

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    n_features = X.shape[1]
    model      = BiLSTMAQI(n_features=n_features).to(DEVICE)
    criterion  = PhysicsHuberLoss()
    optim      = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    scheduler  = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=EPOCHS)

    best_val_loss = float("inf")
    patience_ctr  = 0
    history: dict[str, list] = {"train_loss": [], "val_loss": [], "val_r2": []}

    print(f"\n[DL] Training BiLSTM  params={sum(p.numel() for p in model.parameters()):,}")
    print(f"     train={len(train_ds):,}  val={len(val_ds):,}  features={n_features}")

    for epoch in range(1, EPOCHS + 1):
        tr_loss = train_epoch(model, train_loader, optim, criterion)
        va_loss, va_pred, va_true = eval_epoch(model, val_loader, criterion)
        scheduler.step()

        va_r2 = regression_metrics(va_true, va_pred)["R2"]
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["val_r2"].append(va_r2)

        if epoch % 5 == 0 or epoch == 1:
            print(f"  Ep {epoch:3d}/{EPOCHS}  train={tr_loss:.2f}  "
                  f"val={va_loss:.2f}  val_R²={va_r2:.4f}")

        # Checkpoint every epoch (important for Colab sessions)
        ckpt = MODEL_DIR / f"bilstm_epoch{epoch:03d}.pt"
        torch.save({"epoch": epoch, "model": model.state_dict(),
                    "optim": optim.state_dict(), "val_r2": va_r2}, ckpt)

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            patience_ctr  = 0
            torch.save(model.state_dict(), MODEL_DIR / "bilstm_best.pt")
        else:
            patience_ctr += 1
            if patience_ctr >= PATIENCE:
                print(f"[DL] Early stop at epoch {epoch}")
                break

    # Load best weights
    model.load_state_dict(torch.load(MODEL_DIR / "bilstm_best.pt", map_location=DEVICE))

    # Final evaluation
    _, va_pred, va_true = eval_epoch(model, val_loader, criterion)
    m = regression_metrics(va_true, va_pred)
    print(f"\n-- BiLSTM Temporal holdout 2023 --")
    for k, v in m.items():
        print(f"  {k}: {v:.4f}")

    if test_ds is not None:
        test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
        _, te_pred, te_true = eval_epoch(model, test_loader, criterion)
        mt = regression_metrics(te_true, te_pred)
        print(f"\n-- BiLSTM CPCB validation (2018-2019) --")
        for k, v in mt.items():
            print(f"  {k}: {v:.4f}")

    # Calibration
    if len(val_ds) > 0:
        calibration_plot(model, val_loader, T=50)

    # Loss curve
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(history["train_loss"], label="Train")
    ax1.plot(history["val_loss"],   label="Val")
    ax1.set_title("Loss curve")
    ax1.set_xlabel("Epoch")
    ax1.legend()
    ax2.plot(history["val_r2"])
    ax2.set_title("Val R² per epoch")
    ax2.set_xlabel("Epoch")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "dl_training_curves.png", dpi=150)
    plt.close()
    print(f"[DL] Training curves -> {OUTPUT_DIR / 'dl_training_curves.png'}")

    # Scatter: pred vs obs
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(va_true, va_pred, alpha=0.3, s=8, color="darkorange")
    lim = [0, max(va_true.max(), va_pred.max())]
    ax.plot(lim, lim, "r--")
    ax.set_title(f"BiLSTM 2023 holdout  R²={m['R2']:.3f}")
    ax.set_xlabel("Observed AQI")
    ax.set_ylabel("Predicted AQI")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "dl_scatter_2023.png", dpi=150)
    plt.close()
    print(f"[DL] Scatter plot -> {OUTPUT_DIR / 'dl_scatter_2023.png'}")


if __name__ == "__main__":
    main()


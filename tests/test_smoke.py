"""
Pytest smoke tests — run in <60 sec, no GPU required.

    cd aqi_hcho_india
    pytest tests/test_smoke.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.imports import load_module

_cpcb_mod = load_module("01_preprocess/cpcb_aqi.py")
_dl_mod   = load_module("00_download/download_kaggle_aqi.py")


# -- AQI computation -----------------------------------------------------------

def test_pm25_110_aqi():
    """CPCB unit test: PM2.5=110 -> AQI=265.86 (±0.01)."""
    result = _cpcb_mod.sub_index("PM2.5", 110.0)
    assert result is not None
    assert abs(result - 265.86) < 0.01, f"Got {result}"


def test_composite_aqi_requires_pm():
    """Composite AQI must be None when no PM pollutant sub-index is present."""
    result = _cpcb_mod.compute_aqi({"NO2": 80.0, "SO2": 40.0, "O3": 50.0})
    assert result is None


def test_composite_aqi_min3():
    """Composite AQI is None when fewer than 3 sub-indices available."""
    result = _cpcb_mod.compute_aqi({"PM2.5": 50.0, "NO2": 40.0})
    assert result is None


def test_composite_aqi_severe():
    """PM2.5=350 -> AQI > 400."""
    result = _cpcb_mod.compute_aqi({"PM2.5": 350.0, "PM10": 600.0, "NO2": 500.0})
    assert result is not None and result > 400


def test_aqi_bucket_mapping():
    b = _cpcb_mod._bucket
    assert b(40)  == "Good"
    assert b(75)  == "Satisfactory"
    assert b(150) == "Moderate"
    assert b(250) == "Poor"
    assert b(350) == "Very Poor"
    assert b(450) == "Severe"


# -- Feature engineering -------------------------------------------------------

def test_synthetic_data_generation():
    """Synthetic stub must produce a non-empty DataFrame with required columns."""
    _dl_mod._stub_synthetic()
    df = _dl_mod.load_city_day(_dl_mod.RAW_DIR)
    assert len(df) > 0
    for col in ["PM2.5", "PM10", "NO2", "SO2"]:
        assert col in df.columns, f"Missing {col}"


def test_prepare_features_shapes():
    """Feature matrix must have correct shapes and no all-NaN rows."""
    _prep = load_module("01_preprocess/prepare_features.py")
    X, y, meta = _prep.prepare(save=False)
    assert X.ndim == 2 and y.ndim == 1
    assert X.shape[0] == y.shape[0] == len(meta)
    assert not np.all(np.isnan(X), axis=1).any(), "Some rows are all-NaN"
    assert (y > 0).all(), "Non-positive AQI values found"


def test_temporal_split_no_leak():
    """2023 data must not appear in the train split."""
    _prep = load_module("01_preprocess/prepare_features.py")
    _, _, meta = _prep.prepare(save=False)
    train_years = meta[meta["split"] == "train"]["Date"].dt.year.unique()
    assert 2023 not in train_years, "2023 data leaked into train split!"


# -- ML model smoke -------------------------------------------------------------

def test_xgb_fit_predict():
    """XGBoost must fit and predict without errors on tiny synthetic data."""
    import xgboost as xgb
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (200, 10)).astype(np.float32)
    y = rng.uniform(10, 300, 200).astype(np.float32)
    m = xgb.XGBRegressor(n_estimators=10, tree_method="hist", device="cpu")
    m.fit(X[:160], y[:160])
    pred = m.predict(X[160:])
    assert pred.shape == (40,)
    assert np.isfinite(pred).all()


def test_regression_metrics():
    _ml = load_module("02_models/ml_baseline.py")
    y_true = np.array([100.0, 200.0, 300.0, 400.0])
    y_pred = y_true + 10
    m = _ml.regression_metrics(y_true, y_pred)
    assert abs(m["MB"] - 10.0) < 0.01
    assert m["R2"] > 0.99
    assert 0 <= m["FAC2"] <= 1


# -- DL model smoke -------------------------------------------------------------

def test_bilstm_forward():
    """BiLSTM must forward-pass on CPU without errors."""
    import torch
    _dl_model = load_module("02_models/dl_bilstm.py")
    BiLSTMAQI = _dl_model.BiLSTMAQI
    model = BiLSTMAQI(n_features=18, hidden=32, num_layers=2)
    x   = torch.randn(4, 7, 18)
    out = model(x)
    assert out.shape == (4,), f"Expected (4,) got {out.shape}"


def test_bilstm_mc_dropout_variance():
    """MC-Dropout must produce non-zero std (stochasticity active)."""
    import torch
    _dl_model = load_module("02_models/dl_bilstm.py")
    model = _dl_model.BiLSTMAQI(n_features=18, hidden=32, num_layers=2)
    x = torch.randn(8, 7, 18)
    mean_, std_ = model.mc_predict(x, T=20)
    assert mean_.shape == (8,)
    assert std_.mean().item() > 0, "MC-Dropout produced zero variance"


def test_cnn_lstm_forward():
    """PhysicsCNNLSTM must forward-pass on tiny spatial patch."""
    import torch
    _spatial = load_module("02_models/cnn_lstm_model.py")
    model  = _spatial.PhysicsCNNLSTM(n_features=26)
    x_seq  = torch.randn(2, 7, 26, 8, 8)
    x_phys = torch.randn(2, 5)
    out    = model(x_seq, x_phys)
    assert out.shape == (2, 5), f"Expected (2,5) got {out.shape}"


def test_physics_loss_nonnegativity():
    """Non-negativity penalty must be > 0 for negative predictions."""
    import torch
    _spatial = load_module("02_models/cnn_lstm_model.py")
    criterion = _spatial.PhysicsLoss(beta=0.0, gamma=0.05)
    pred   = torch.tensor([[-10.0, 5.0, 3.0, 2.0, 1.0]])
    target = torch.tensor([[100.0, 50.0, 30.0, 20.0, 10.0]])
    loss_with_neg = criterion(pred, target)
    pred_pos = pred.abs()
    loss_pos = criterion(pred_pos, target)
    assert loss_with_neg > loss_pos, "Non-negativity penalty not applied"


# -- CPCB validation smoke ------------------------------------------------------

def test_seasonal_breakdown():
    _val = load_module("03_evaluate/validate_cpcb.py")
    rng   = np.random.default_rng(1)
    dates = pd.date_range("2023-01-01", periods=200, freq="D")
    y_true = rng.uniform(10, 400, 200)
    y_pred = y_true + rng.normal(0, 20, 200)
    sea = _val.seasonal_breakdown(y_true, y_pred, pd.Series(dates))
    assert len(sea) >= 2
    assert "R2" in sea.columns


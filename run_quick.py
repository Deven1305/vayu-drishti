"""
Quick end-to-end runner — no Kaggle credentials needed.

Steps:
  1. Generate synthetic CPCB-like data (~5 sec)
  2. Preprocess + feature engineering
  3. Train XGBoost baseline (~2 min on CPU, 30s GPU)
  4. Train BiLSTM (~5 min on RTX 5050 / 20 min CPU)
  5. Validate both models + save plots to outputs/maps/

Run:
    cd aqi_hcho_india
    python run_quick.py
    python run_quick.py --skip-dl    # XGBoost only
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from utils.imports import load_module


def main(skip_dl: bool = False) -> None:
    print("=" * 60)
    print("STEP 1 — Synthetic data download stub")
    print("=" * 60)
    _dl = load_module("00_download/download_kaggle_aqi.py")
    _dl.download_via_kaggle_api()

    print("\n" + "=" * 60)
    print("STEP 2 — Feature engineering")
    print("=" * 60)
    _prep = load_module("01_preprocess/prepare_features.py")
    X, y, meta = _prep.prepare(save=True)
    print(f"  X={X.shape}  y={y.shape}")
    print(f"  splits:\n{meta['split'].value_counts().to_string()}")

    # CPCB AQI unit test
    _cpcb = load_module("01_preprocess/cpcb_aqi.py")
    _cpcb._test_pm25_110()

    print("\n" + "=" * 60)
    print("STEP 3 — ML baseline (XGBoost + RF)")
    print("=" * 60)
    _ml = load_module("02_models/ml_baseline.py")
    _ml.main()

    if not skip_dl:
        print("\n" + "=" * 60)
        print("STEP 4 — DL model (BiLSTM)")
        print("=" * 60)
        _dl_model = load_module("02_models/dl_bilstm.py")
        _dl_model.main()

    print("\n" + "=" * 60)
    print("STEP 5 — CPCB validation (XGBoost)")
    print("=" * 60)
    _val = load_module("03_evaluate/validate_cpcb.py")
    _val.run_validation(model_name="xgb")

    if not skip_dl:
        print("\n" + "=" * 60)
        print("STEP 5b — CPCB validation (BiLSTM)")
        print("=" * 60)
        _val.run_validation(model_name="bilstm")

    print("\n[OK] Full pipeline complete. Check outputs/maps/ for plots.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-dl", action="store_true",
                        help="Skip BiLSTM, XGBoost only")
    args = parser.parse_args()
    main(skip_dl=args.skip_dl)

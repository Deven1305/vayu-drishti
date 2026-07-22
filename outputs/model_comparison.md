# Model comparison — untouched 2026 test, identical split/features

| model | +1d RMSE / skill | +2d RMSE / skill | +3d RMSE / skill | train s (+1d) |
|---|---|---|---|---|
| ensemble_mean | 22.62 / 0.156 | 24.23 / 0.18 | 24.8 / 0.218 | 0.0 |
| random_forest | 22.63 / 0.156 | 24.25 / 0.179 | 24.8 / 0.219 | 49.9 |
| xgboost | 22.69 / 0.154 | 24.31 / 0.177 | 24.85 / 0.217 | 4.7 |
| lightgbm | 22.73 / 0.152 | 24.2 / 0.181 | 24.86 / 0.217 | 1.3 |
| hist_gbdt | 22.82 / 0.149 | 24.52 / 0.17 | 25.06 / 0.21 | 51.9 |
| persistence | 26.81 / 0.0 | 29.54 / 0.0 | 31.73 / 0.0 | 0.0 |
| elasticnet | 37.08 / -0.383 | 29.03 / 0.017 | 28.27 / 0.109 | 2.0 |

DL (BiLSTM/CNN-LSTM): requires torch (not in this env) — see docstring & doc 12 §6.
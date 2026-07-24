<div align="center">

# ◦ VAYU-Drishti (वायु-दृष्टि)
### The intelligence layer India's air-quality network never got

**72-hour ward-level AQI forecasts · source attribution with confidence · enforcement targeting · citizen advisories — cutting signal-to-intervention time from days to minutes.**

*Economic Times Hackathon — Problem Statement 5: AI-Powered Urban Air Quality Intelligence for Smart City Intervention*

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](#)
[![XGBoost](https://img.shields.io/badge/Model-XGBoost%20quantile-EC4A3B)](#)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)](#)
[![Next.js](https://img.shields.io/badge/Frontend-Next.js%2014-000000?logo=next.js)](#)
[![PostgreSQL](https://img.shields.io/badge/DB-PostgreSQL-4169E1?logo=postgresql&logoColor=white)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**[▶ Watch the demo video](Demo_video.mp4)**

</div>

---

## 1. The problem, in one breath

Air pollution causes **~1.67 million deaths a year in India (17.8% of all deaths)** and a
**$36.8 billion economic loss (1.36% of GDP)** — GBD India 2019, *Lancet Planetary Health*.
India has spent a decade building **~900+ CAAQMS monitoring stations**, yet those stations only
tell you **what the air is right now, at a handful of points**. They do not tell a city:

- **What** the air will be **tomorrow, or in 3 days, at ward level** — so nothing can be scheduled ahead.
- **Why** it is bad today — which *sources* (traffic, stubble fires, industry, dust) are responsible, and with what confidence.
- **Where to act** — which specific sites an inspector should visit first.
- **Who to warn**, in **their own language**, before the exposure happens.

That missing decision layer is the whole problem. Monitoring is not intelligence.
**VAYU-Drishti is the intelligence layer on top of the monitoring India already paid for.**

---

## 2. What it does (five capabilities, one platform)

| # | Capability | What the user sees | Backing evidence |
|---|---|---|---|
| ① | **Forecast** | 72-hour PM2.5 → AQI for **121 cities**, +1/+2/+3 days, each with a p10–p90 confidence band, plotted against ground truth | XGBoost quantile model; **skill +16% over persistence** at +1d, **99% category-±1 accuracy** on an untouched 2026 test set |
| ② | **Attribution** | A per-city donut splitting today's pollution into **6 source buckets** (traffic, biomass/fire, industry, dust/construction, residential, meteorology) | SHAP (Shapley) values on the forecaster, aggregated to physically-meaningful buckets, cross-checkable against TERI-ARAI / IIT-Kanpur inventories |
| ③ | **Enforcement** | A **priority-ranked queue** of real emitter sites (from OpenStreetMap + NASA fire clusters) + a **greedy inspector route** on the map | `priority = severity × source-share × actionability × exposure` |
| ④ | **Simulator** | A **What-If policy sandbox**: "cut traffic 30% / suppress upwind fires 50%" → the forecast redraws with the delta | feature-knockout re-scoring of the same model |
| ⑤ | **Advisor** | Ward × **persona** (citizen, elderly, school, outdoor worker) advisories in **multiple Indian languages** | deterministic templates over the forecast JSON (numbers never invented by an LLM) |

Everything is served from **one canonical inference module** (`04_serve/predict_lib.py`), so the
accuracy the test suite measured is byte-for-byte the accuracy the live API returns.

---

## 3. Why it is credible (headline numbers, all reproducible)

> Every number below comes from `outputs/test_report.json` / `outputs/metrics.json`, produced by
> `03_evaluate/test_model.py` on an **untouched 2026 test window** (Jan–Jul 2026, never used for
> training or model selection). Re-run the pipeline and you get them back.

| Metric (untouched 2026 test) | +1 day | +2 day | +3 day |
|---|---|---|---|
| RMSE (µg/m³) | 22.8 | 24.0 | 24.4 |
| R² | 0.54 | 0.49 | 0.46 |
| **Skill vs persistence** | **+0.16** | **+0.19** | **+0.22** |
| AQI category within ±1 | 98.6% | 98.3% | 98.0% |
| Severe-day recall (p90 rule, backtest) | 0.77 | 0.75 | 0.73 |

- **Skill vs persistence grows with lead time** — the model's advantage is largest exactly where a
  forecast is worth having (3 days out, and hardest in winter).
- **86 GB across 12 distinct official datasets** (7 categories): CPCB/OpenAQ ground truth (1.4M rows,
  121 cities), ERA5 reanalysis, CAMS, NASA FIRMS fires (5.5M VIIRS + 0.76M MODIS detections),
  TROPOMI columns, land-use/calendar, and more.
- **234,000+ stored forecasts** continuously validated against ground truth in PostgreSQL — a live,
  queryable accuracy ledger (`GET /validation/{city}`), not a one-time claim.
- **Model choice justified, not assumed**: before committing to XGBoost, we benchmarked it against
  four other ML families (ElasticNet, Random Forest, HistGradientBoosting, LightGBM) on the
  identical train/test split. The linear model collapsed; gradient-boosted trees won by a wide
  margin, exactly as the literature predicts (Grinsztajn et al., NeurIPS 2022). **XGBoost is the
  only one taken to production** — it's what `predict_lib.py` actually loads and serves; the other
  four exist only as a comparison artifact (`outputs/model_comparison.json`). Deep-learning
  architectures (BiLSTM, CNN-LSTM) are **implemented and documented** in `02_models/` but not yet
  executed in this environment (pending a GPU/torch setup).

---

## 4. Architecture

![VAYU-Drishti architecture](docs/images/generated/fig04_1_architecture.png)

Three planes, orchestrated as a **multi-agent system** where each "agent" is a real module with its
own inputs, outputs, and tests:

```
DATA PLANE      →  20+ fetchers (00_download/): CPCB/OpenAQ · ERA5 · Open-Meteo/CAMS ·
                   NASA FIRMS · TROPOMI · OSM/WorldCover/WorldPop · EDGAR · calendar
                        │  ingest → clean → UTC-align → common grid → feature table (parquet)
INTELLIGENCE    →  ① FORECASTER  XGBoost × 3 leads + quantile heads (p10/p50/p90)
   PLANE             ② ATTRIBUTOR  SHAP → 6 source buckets + confidence
   (04_serve/         ③ ENFORCER    priority ranking + inspector route
    agents.py)        ④ ADVISOR     persona × language advisories
                      ⑤ SIMULATOR   what-if feature knockout → forecast delta
                        │  precomputed outputs: predictions → PostgreSQL · GeoJSON · JSON APIs
EXPERIENCE      →  Next.js + MapLibre + deck.gl dashboard: ward/station/1-km-grid map,
   PLANE             72-h forecast, attribution, enforcement queue+routes, simulator,
                     advisory, live validation, one-click "Live fetch"
```

**Single-source-of-truth inference:** the FastAPI backend and the test suite both `import` the exact
same `predict_lib.py`. There is no separate "serving" code that could drift from what was validated.

---

## 5. Tech stack

| Layer | Technology |
|---|---|
| Data / ML | Python 3.11, pandas, numpy, xarray/rioxarray, geopandas, **XGBoost** (quantile), scikit-learn, LightGBM, **SHAP** |
| Deep-learning rung (coded) | PyTorch — BiLSTM + CNN-LSTM (physics-consistency loss), in `02_models/` |
| Backend | **FastAPI** + Uvicorn, SQLAlchemy |
| Database | **PostgreSQL** (cities, observations, 234k+ predictions) |
| Frontend | **Next.js 14** (React 18), **MapLibre GL** + **deck.gl**, Recharts, Three.js globe |
| Live data | Open-Meteo (weather + CAMS mirror), data.gov.in (CPCB), NASA FIRMS — all free/public |
| Evidence packs / reports | reportlab (roadmap) |

---

## 6. Repository layout

```
vayu-drishti/
├── 00_download/      data ingestion — 20+ fetchers (OpenAQ, ERA5, FIRMS, CAMS, OSM, GEE…) + live_update.py
├── 01_preprocess/    pipeline_lib.py (features), build_table_a.py (training table), cpcb_aqi.py (CPCB AQI math)
├── 02_models/        train_forecast.py (XGBoost ladder), model_comparison.py, dl_bilstm.py, cnn_lstm_model.py
├── 03_evaluate/      eda_report.py, test_model.py (2026 test), test_backend.py, analyze_coverage.py
├── 04_serve/         api.py (FastAPI), predict_lib.py (canonical inference), agents.py (5 agents), db.py
├── frontend/         Next.js dashboard (app/, components: Forecast, Attribution, Enforcement, Simulator, Advisor, Validation)
├── utils/            imports.py (dynamic module loader for numeric-prefix packages)
├── tests/            package init (the real test suite lives in 03_evaluate/)
├── outputs/          metrics.json, test_report.json, model_comparison.md, maps/*.png  ← reproducible proof
├── docs/             EDA report, TECHNICAL_DOCUMENTATION.md, images/
├── config.yaml       grids, features, model hyperparameters
├── requirements.txt / environment.yml
└── README.md
```

> The 86 GB of `datasets/` and the built `data/processed/` tables are **not** in the repo (see
> `.gitignore`); they are re-created by the fetchers in `00_download/`. The repo ships the code,
> the results, and the reproducibility recipe.

---

## 7. How to run it

### 7.0 Prerequisites
- **Python 3.11** via conda/mamba (recommended) — `environment.yml` provided
- **PostgreSQL 14+** running locally
- **Node.js 18+** (for the frontend)
- Free API keys (only for *live* refresh, not for the offline demo): NASA FIRMS `MAP_KEY`,
  data.gov.in key. Historical training data needs no keys.

### 7.1 Backend / model environment
```bash
conda env create -f environment.yml      # creates the 'aqi' env
conda activate aqi
# or: pip install -r requirements.txt
```

### 7.2 (Optional) rebuild the data → model pipeline
> Only needed if you are regenerating from raw data. The repo already ships the trained model
> outputs (`outputs/`, `models/checkpoints/`) so you can serve immediately.
```bash
# 1) download the datasets (free API keys: NASA FIRMS, data.gov.in — see 00_download/*.py docstrings)
python 00_download/download_all.py

# 2) build the feature table (caches BLH-fill + fire features on first run)
python 01_preprocess/build_table_a.py        # -> data/processed/table_a_daily.parquet

# 3) train the model ladder (baselines → XGBoost + quantiles → LOSO)
python 02_models/train_forecast.py           # -> models/checkpoints/, outputs/metrics.json

# 4) evaluate on the untouched 2026 test set
python 03_evaluate/test_model.py             # -> outputs/test_report.json + figures
```

### 7.3 Serve the API + database
```bash
# load the DB (cities, observations, predictions) — see 04_serve/db.py
python 04_serve/db.py --init                 # create tables + load
# start the API
conda run -n aqi python -m uvicorn 04_serve.api:app --host 0.0.0.0 --port 8000
# API docs: http://localhost:8000/docs
```
Key endpoints: `/forecast/{city}` · `/attribution/{city}` · `/enforcement/{city}` ·
`/whatif/{city}` · `/advisory/{city}` · `/validation/{city}` · `/metrics` · `/geo/wards/{city}`.

### 7.4 Run the dashboard
```bash
cd frontend
npm install
npm run dev                                   # http://localhost:3000
```
Open **http://localhost:3000** → click **Enter Dashboard**. Select a city, then explore the tabs:
**Forecast · Attribution · Enforcement · Simulator · Advisor · Validation**, and the map layers
**All cities · Stations · 1-km grid · Wards**.

### 7.5 One-click live refresh (optional, in-dashboard)
The **Live fetch** button in the dashboard runs `00_download/live_update.py` — it pulls fresh
weather + CAMS + CPCB observations + fires for the selected city, rebuilds features, re-predicts,
and reloads the DB (~1–3 min for one city).

---

## 8. Data sources & attribution

All sources are **free / public**; VAYU-Drishti adds no proprietary data cost per city.

| Source | Used for | Licence |
|---|---|---|
| **CPCB / OpenAQ** (via data.gov.in) | ground-truth PM2.5/PM10/NO2/SO2/O3/CO | Govt Open Data Licence – India |
| **ERA5** (Copernicus CDS) | meteorology: BLH, wind, T, pressure, precip | Copernicus open licence |
| **Open-Meteo** | live/forecast met + **CAMS** air-quality mirror | CC-BY 4.0 |
| **NASA FIRMS** | VIIRS/MODIS active-fire detections | NASA open / public domain |
| **TROPOMI** (Sentinel-5P) | NO2/HCHO/SO2/CO/O3 columns (static layers live; time-series pending) | Copernicus open licence |
| **OSM / WorldCover / WorldPop / EDGAR** | roads, industry, construction, population, emission inventories | ODbL / open |

---


<div align="center">
<i>Monitoring tells you the air is bad. VAYU-Drishti tells you what it will be, why, where to act, and who to warn — in time to matter.</i>
</div>

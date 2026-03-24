# Solar Energy Forecasting

**1-Hour-Ahead DC Power Prediction using Weather & Solar Geometry Features**

Predicts solar plant DC power output 1 hour ahead using ambient weather conditions and solar angle features.

## Results

| Model | R² | MAE (W) | RMSE (W) |
|---|---|---|---|
| Ridge | **0.883** | 18,426 | 27,936 |
| Linear Regression | 0.868 | 20,124 | 29,645 |
| Random Forest | 0.865 | 15,819 | 30,032 |
| XGBoost | 0.858 | 16,922 | 30,793 |
| LightGBM | 0.855 | 17,153 | 31,136 |

## Key Findings

- **Irradiation** is the dominant predictor confirmed by both feature importance and SHAP
- **Solar elevation angle** improves predictions at dawn/dusk where irradiation alone is insufficient
- **Ambient temperature** has a secondary effect, visible in SHAP dependence plots
- Residual analysis shows the model slightly underestimates peak afternoon power, which is a known limitation without cloud cover data

## Project Structure

```
solar_forecasting/
├── build_features.py          # Merge generation + weather CSVs
├── feature_engineering.py     # Engineer 22 features, save features.csv
├── train_models.py            # Train 5 models, evaluate, save best_model.pkl
├── solar_forecasting.ipynb    # Full analysis notebook with plots and SHAP
└── requirements.txt
```

## Feature Engineering

22 features engineered from 3 sources:
- **Time**: hour, day-of-year, month with cyclical sin/cos encoding
- **Solar geometry**: elevation, azimuth, zenith via `pvlib` (Plant located in India, ~17°N 77°E)
- **Interactions**: irradiation × elevation, irradiation², temperature × elevation
- **Rolling weather stats**: ambient temperature rolling mean/std (4 and 8 step windows)

**Note on MODULE_TEMPERATURE**: excluded because it rises as a *consequence* of power generation, so including it would inflate scores artificially.

**Target**: DC Power at t+4 (1 hour ahead at 15-min resolution), using a strict chronological 80/20 train/test split to prevent leakage.

## Setup & Run

```bash
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt

# Option 1 — scripts
python build_features.py
python feature_engineering.py
python train_models.py

# Option 2 — notebook (recommended)
jupyter notebook solar_forecasting.ipynb
```

## Dataset

[Solar Power Generation Data](https://www.kaggle.com/datasets/anikannal/solar-power-generation-data) — Kaggle  
Plant 1, India | 34 days | 15-minute intervals | ~3,100 samples

## Stack

`pandas` · `numpy` · `pvlib` · `scikit-learn` · `XGBoost` · `LightGBM` · `SHAP` · `matplotlib`

# 🚀 5G User Prediction

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.5+-green.svg)](https://lightgbm.readthedocs.io/)
[![Scikit-learn](https://img.shields.io/badge/scikit--learn-1.5+-orange.svg)](https://scikit-learn.org/)
[![Optuna](https://img.shields.io/badge/Optuna-4.0+-red.svg)](https://optuna.org/)
[![SHAP](https://img.shields.io/badge/SHAP-0.45+-purple.svg)](https://shap.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![CI](https://github.com/linsting/5g-user-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/linsting/5g-user-prediction/actions)

> **Three-model comparison for predicting 5G user adoption from structured tabular data with extreme class imbalance (1.32% positive rate).**

---

## 📋 Overview

We compare three ML approaches — **Logistic Regression** (baseline), **Random Forest** (bagging), and **LightGBM** (boosting) — on a binary classification task with 800,000 samples and 60 features.

| Model | Type | Tuning | Explainability |
|-------|------|--------|----------------|
| **LightGBM** 🥇 | Boosting | Optuna (TPE, 50 trials) | SHAP TreeExplainer |
| Random Forest 🥈 | Bagging | Tuned defaults (300 trees) | Feature importance |
| Logistic Regression 🥉 | Baseline | Manual (C=0.1) | Coefficient magnitude |

---

## 📊 Dataset

- **800,000 samples**, 60 features (20 categorical + 38 numerical + id + target)
- **Extreme class imbalance**: only 1.32% positive (5G users)
- Three-way stratified split: Train 70% / Validation 15% / Test 15%
- Heavily skewed features (`num_34`, `num_35`, `num_36`) transformed via `log(1+x)`

---

## 🔧 Quick Start

```bash
# 1. Clone and set up environment
git clone https://github.com/linsting/5g-user-prediction.git
cd 5g-user-prediction
conda env create -f environment.yml
conda activate 5g-uid

# 2. Run the full pipeline
jupyter notebook 5G_User_Prediction.ipynb
# Kernel → Restart & Run All

# 3. Make predictions on new data
python predict.py --input data/new_users.csv --output results/predictions.csv
```

---

## 🧪 Methodology

### Data Preprocessing
- `log(1+x)` transform on `num_34`, `num_35`, `num_36` (max values 100–10,000× the 99th percentile)
- `StandardScaler` on all numerical features (fit on train, applied to all splits)
- Test set strictly held out — never seen during training, early stopping, or hyperparameter tuning

### Hyperparameter Tuning
| Model | Method | Search Space | Trials |
|-------|--------|-------------|--------|
| LightGBM | Optuna (TPE) | n_estimators, lr, num_leaves, max_depth, subsample, colsample_bytree, reg_alpha, reg_lambda, max_bin | 50 |
| Random Forest | Tuned defaults | n_estimators=300, max_depth=15, min_samples_leaf=20 | — |
| Logistic Regression | Manual | C=0.1 (inverse regularization) | — |

### Evaluation
- **PR-AUC** is prioritized over ROC-AUC for this imbalanced task
- All final metrics on **held-out test set** (15% of data)
- 5-fold stratified CV confirms model stability
- F1-optimal threshold (not Youden's index) for precision-recall balance

### Probability Calibration
- Platt scaling (`sigmoid`) for LightGBM & Random Forest
- Isotonic regression for Logistic Regression
- **Critical**: `CalibratedClassifierCV(FrozenEstimator(base_model), cv=3)` — wraps the base model with `FrozenEstimator` so only the sigmoid calibrator is fitted across 3 CV folds; the base model trained on 560K samples is preserved

---

## 📈 Results

> ✅ **Final metrics on held-out test set** (120K samples, 15% of data). Run the notebook end-to-end to reproduce.

| Model | AUC (Test) | PR-AUC (Test) | F1 (Test) | Precision | Recall |
|-------|------------|---------------|-----------|-----------|--------|
| Logistic Regression | 0.8428 | 0.0636 | 0.1252 | 0.0767 | 0.3409 |
| Random Forest | 0.9071 | 0.1243 | 0.2171 | 0.1540 | 0.3679 |
| **LightGBM** 🥇 | **0.9104** | **0.1891** | **0.2625** | 0.2210 | 0.3233 |

### Generated Figures
| Figure | Description |
|--------|-------------|
| `figures/roc_pr_comparison.png` | ROC & PR curves for all three models |
| `figures/threshold_tuning.png` | Precision/Recall/F1 vs. decision threshold |
| `figures/lgb_importance.png` | LightGBM feature importance (Gain + Split) |
| `figures/shap_summary.png` | SHAP beeswarm summary plot |
| `figures/shap_importance.png` | SHAP feature importance bar chart |
| `figures/shap_waterfall.png` | SHAP waterfall for a single prediction |
| `figures/shap_dependence_*.png` | SHAP dependence plots for top 3 features |

---

## 📁 Project Structure

```
5g-user-prediction/
├── 5G_User_Prediction.ipynb    # Main notebook — full pipeline
├── predict.py                  # Inference script for new data
├── environment.yml             # Conda environment specification
├── README.md                   # This file
├── .gitignore
├── data/
│   └── train.csv               # Training data (not tracked in git)
├── models/                     # Trained models & predictions (not tracked)
├── figures/                    # Generated plots (not tracked)
├── results/                    # Output CSVs (not tracked)
├── scripts/                    # Individual analysis scripts
└── .github/                    # CI/CD workflows
```

---

## 🔮 Known Issues & Fixes

### Fixed (2026-06-10)
| Issue | Root Cause | Fix |
|-------|-----------|-----|
| LGB model degraded after calibration | `CalibratedClassifierCV(cv=3)` retrained base model on validation subsets (~80K vs 560K samples) | Changed to `FrozenEstimator` + `cv=3` — base model is frozen, only calibrator is fitted |
| Notebook hangs in SHAP section | `shap.TreeExplainer` received `CalibratedClassifierCV` wrapper instead of raw `LGBMClassifier` | Use `best_model_lgb_raw` |
| `lgb.plot_importance` errors | Same as above — calibrated wrapper is not a tree model | Use raw model |
| `predict.py` missing log1p transform | Inference skipped `log(1+x)` on skewed features | Added `apply_preprocessing()` with log1p |

### Design Considerations
- **PR-AUC > ROC-AUC**: With 1.32% positives, ROC-AUC can be misleading. Always report PR-AUC.
- **Precision bottleneck**: Even the best model achieves only ~20-30% precision at the F1-optimal threshold.
- **Business threshold**: Choose the operating point based on cost of false positives vs. false negatives.

---

## 👥 Team

| Role | Member | Responsibilities |
|------|--------|-----------------|
| **组长** | 林思庭 | EDA, LightGBM tuning, Integration, Presentation, Code integration & QA |
| 成员2 | 赵媛媛 | Preprocessing, Random Forest, CV |
| 成员3 | 张家颖 | Logistic Regression, Report |
| 成员4 | 童鑫 | PPT, GitHub, README, SHAP, Error Analysis, CI/CD |

---

## 📝 Reproducibility

- All random seeds centralized in `CFG` dictionary (`random_state=42`)
- `scale_pos_weight` computed from training data — not hardcoded
- Test set strictly held out — no information leakage
- `FrozenEstimator` + `cv=3` for probability calibration — base model preserved
- All random operations seeded (splits, CV, Optuna, RandomizedSearchCV)
- Fixed preprocessing pipeline with `log(1+x)` transform

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

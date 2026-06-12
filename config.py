"""
Shared configuration for the 5G User Prediction project.

Import this module from notebooks, scripts, and predict.py to ensure
consistent parameters across the entire codebase.

Usage:
    from config import CFG, SKEWED_FEATURES
"""

# ============================================================
# Central configuration
# ============================================================
CFG = {
    # Reproducibility
    "random_state": 42,

    # Data split
    "test_size": 0.15,
    "val_ratio_of_remaining": 0.15 / 0.85,

    # Skewed features — log(1+x) transform
    "skewed_features": ["num_34", "num_35", "num_36"],

    # LightGBM baseline
    "lgb_baseline_n_estimators": 300,
    "lgb_baseline_learning_rate": 0.05,

    # Optuna
    "optuna_n_trials": 50,
    "optuna_early_stopping_rounds": 50,
    "optuna_pr_auc_weight": 0.6,
    "optuna_n_jobs": 4,

    # Random Forest — skip search (too slow on 680K), use solid defaults
    "rf_n_estimators": 300,
    "rf_max_depth": 15,
    "rf_min_samples_leaf": 20,
    "rf_n_jobs": 4,
    "rf_cv_n_iter": 1,
    "rf_cv_folds": 2,
    "rf_calibration_cv": 3,

    # Logistic Regression
    "lr_C": 0.1,
    "lr_max_iter": 2000,

    # Calibration
    "use_calibration": True,

    # Cross-validation
    "cv_folds": 5,
    "cv_early_stopping_rounds": 50,

    # Sampling
    "eda_kde_sample": 10000,
    "shap_sample": 3000,
}

# Convenience alias
SKEWED_FEATURES = CFG["skewed_features"]

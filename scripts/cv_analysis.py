"""5-fold stratified cross-validation using the OPTUNA-TUNED parameters.

Loads the best LightGBM hyperparameters from models/lgb_study.pkl and
runs 5-fold CV to verify stability. Falls back to sensible defaults
if the Optuna study is not available.
"""

import os, sys, warnings, joblib
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import lightgbm as lgb

# Resolve project root relative to this script — works from any CWD
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from config import CFG

warnings.filterwarnings("ignore")
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)

# --- Load data ---
X_train, X_val, X_test, y_train, y_val, y_test = joblib.load(
    os.path.join(ROOT, "data", "processed_data.pkl")
)
# CV on train+val only — test set must be held out (matches notebook Cell 15)
X = pd.concat([X_train, X_val], axis=0)
y = pd.concat([y_train, y_val], axis=0)
scale_pos_weight = (y == 0).sum() / (y == 1).sum()

# --- Load best LGB params from Optuna study ---
lgb_params = {
    "scale_pos_weight": scale_pos_weight,
    "n_estimators": 500,
    "learning_rate": 0.05,
    "random_state": CFG["random_state"],
    "n_jobs": CFG["optuna_n_jobs"],
    "verbose": -1,
}

study_path = os.path.join(ROOT, "models", "lgb_study.pkl")
if os.path.exists(study_path):
    study = joblib.load(study_path)
    lgb_params.update(study.best_params)
    lgb_params["scale_pos_weight"] = scale_pos_weight
    lgb_params["random_state"] = CFG["random_state"]
    lgb_params["n_jobs"] = CFG["optuna_n_jobs"]
    lgb_params["verbose"] = -1
    print(f"Loaded Optuna best params from {study_path}")
    print(f"  Best composite score (val): {study.best_value:.4f}")
else:
    print(f"[WARN] {study_path} not found, using default LGB params.")

skf = StratifiedKFold(
    n_splits=CFG["cv_folds"], shuffle=True, random_state=CFG["random_state"],
)

results = {"LR": [], "RF": [], "LGB": []}

print(f"\n===== {CFG['cv_folds']}-Fold Cross-Validation =====")
for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):
    Xt, Xv = X.iloc[train_idx], X.iloc[val_idx]
    yt, yv = y.iloc[train_idx], y.iloc[val_idx]

    # Logistic Regression
    lr = LogisticRegression(
        C=CFG["lr_C"], class_weight="balanced",
        max_iter=CFG["lr_max_iter"], random_state=CFG["random_state"],
    )
    lr.fit(Xt, yt)
    results["LR"].append(roc_auc_score(yv, lr.predict_proba(Xv)[:, 1]))

    # Random Forest
    rf = RandomForestClassifier(
        class_weight="balanced", n_estimators=CFG["rf_n_estimators"],
        max_depth=CFG["rf_max_depth"], min_samples_leaf=CFG["rf_min_samples_leaf"],
        n_jobs=CFG["optuna_n_jobs"], random_state=CFG["random_state"],
    )
    rf.fit(Xt, yt)
    results["RF"].append(roc_auc_score(yv, rf.predict_proba(Xv)[:, 1]))

    # LightGBM (with Optuna best params)
    lgbm = lgb.LGBMClassifier(**lgb_params)
    lgbm.fit(
        Xt, yt,
        eval_set=[(Xv, yv)],
        eval_metric="auc",
        callbacks=[
            lgb.early_stopping(CFG["cv_early_stopping_rounds"]),
            lgb.log_evaluation(0),
        ],
    )
    results["LGB"].append(roc_auc_score(yv, lgbm.predict_proba(Xv)[:, 1]))

    print(f"  Fold {fold}: LR={results['LR'][-1]:.4f}  "
          f"RF={results['RF'][-1]:.4f}  LGB={results['LGB'][-1]:.4f}")

# --- Summary ---
cv_df = pd.DataFrame({
    "Model": ["Logistic Regression", "Random Forest", "LightGBM"],
    "AUC Mean": [np.mean(results["LR"]), np.mean(results["RF"]), np.mean(results["LGB"])],
    "AUC Std":  [np.std(results["LR"]),  np.std(results["RF"]),  np.std(results["LGB"])],
})
print(f"\n{cv_df.to_string(index=False)}")
cv_df.to_csv(os.path.join(ROOT, "results", "cv_results.csv"), index=False)

# --- Boxplot ---
fig, ax = plt.subplots(figsize=(8, 5))
ax.boxplot(
    [results["LR"], results["RF"], results["LGB"]],
    labels=["Logistic Regression", "Random Forest", "LightGBM"],
)
ax.set_ylabel("ROC-AUC")
ax.set_title(f"{CFG['cv_folds']}-Fold Cross-Validation AUC Comparison")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig(os.path.join(ROOT, "figures", "cv_boxplot.png"), dpi=200)
plt.close()

print("\nSaved: figures/cv_boxplot.png, results/cv_results.csv")


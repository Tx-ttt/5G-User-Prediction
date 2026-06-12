"""ROC/PR curves and threshold optimization using OPTUNA-TUNED models.

Loads the best hyperparameters from models/lgb_study.pkl (or falls back
to defaults) and evaluates all three models on the held-out test set.
"""

import os, sys, warnings, joblib
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_curve, roc_auc_score,
    precision_recall_curve, average_precision_score,
    confusion_matrix, f1_score,
)
import lightgbm as lgb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import CFG

warnings.filterwarnings("ignore")
os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)

# --- Load data ---
X_train, X_val, X_test, y_train, y_val, y_test = joblib.load(
    "data/processed_data.pkl"
)
scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

# --- Load best LGB params from Optuna ---
lgb_params = {
    "scale_pos_weight": scale_pos_weight,
    "n_estimators": 500,
    "learning_rate": 0.05,
    "random_state": CFG["random_state"],
    "n_jobs": CFG["optuna_n_jobs"],
    "verbose": -1,
}

study_path = "models/lgb_study.pkl"
if os.path.exists(study_path):
    study = joblib.load(study_path)
    lgb_params.update(study.best_params)
    lgb_params["scale_pos_weight"] = scale_pos_weight
    lgb_params["random_state"] = CFG["random_state"]
    lgb_params["n_jobs"] = CFG["optuna_n_jobs"]
    lgb_params["verbose"] = -1
    print(f"Loaded Optuna best params from {study_path}")
else:
    print(f"[WARN] {study_path} not found, using default LGB params.")

# --- Train models on train set ---
print("Training models on train set...")
model_lr = LogisticRegression(
    C=CFG["lr_C"], class_weight="balanced",
    max_iter=CFG["lr_max_iter"], random_state=CFG["random_state"],
)
model_rf = RandomForestClassifier(
    n_estimators=CFG["rf_n_estimators"], max_depth=CFG["rf_max_depth"],
    min_samples_leaf=CFG["rf_min_samples_leaf"],
    class_weight="balanced", n_jobs=CFG["optuna_n_jobs"],
    random_state=CFG["random_state"],
)
model_lgb = lgb.LGBMClassifier(**lgb_params)

model_lr.fit(X_train, y_train)
model_rf.fit(X_train, y_train)
model_lgb.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    eval_metric="auc",
    callbacks=[
        lgb.early_stopping(CFG["optuna_early_stopping_rounds"]),
        lgb.log_evaluation(0),
    ],
)

# --- Predict on TEST set ---
y_prob_lr = model_lr.predict_proba(X_test)[:, 1]
y_prob_rf = model_rf.predict_proba(X_test)[:, 1]
y_prob_lgb = model_lgb.predict_proba(X_test)[:, 1]
y_true = y_test.values

# Save predictions
pd.DataFrame({"y_true": y_true, "y_pred_proba": y_prob_lr}).to_csv(
    "results/lr_preds.csv", index=False
)
pd.DataFrame({"y_true": y_true, "y_pred_proba": y_prob_rf}).to_csv(
    "results/rf_preds.csv", index=False
)
pd.DataFrame({"y_true": y_true, "y_pred_proba": y_prob_lgb}).to_csv(
    "results/lgb_preds.csv", index=False
)

# --- ROC + PR Curves ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
models_plot = [
    ("Logistic Regression", y_prob_lr, "#2ca02c"),
    ("Random Forest", y_prob_rf, "#ff7f0e"),
    ("LightGBM", y_prob_lgb, "#1f77b4"),
]

for label, prob, color in models_plot:
    # PR curve (left)
    precision, recall, _ = precision_recall_curve(y_true, prob)
    axes[0].plot(recall, precision, color=color, lw=2,
                 label=f"{label} (PR-AUC={average_precision_score(y_true, prob):.4f})")
    # ROC curve (right)
    fpr, tpr, _ = roc_curve(y_true, prob)
    axes[1].plot(fpr, tpr, color=color, lw=2,
                 label=f"{label} (AUC={roc_auc_score(y_true, prob):.4f})")

axes[0].set_xlabel("Recall"); axes[0].set_ylabel("Precision")
axes[0].set_title("Precision-Recall Curve (Test Set)")
axes[0].legend(fontsize=9); axes[0].grid(alpha=0.3)

axes[1].plot([0, 1], [0, 1], "k--", alpha=0.3)
axes[1].set_xlabel("False Positive Rate"); axes[1].set_ylabel("True Positive Rate")
axes[1].set_title("ROC Curve (Test Set)")
axes[1].legend(fontsize=9); axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("figures/pr_roc_curves.png", dpi=200)
plt.close()
print("Saved: figures/pr_roc_curves.png")

# --- Threshold Optimization (LGB, F1-max) ---
precision, recall, thresholds = precision_recall_curve(y_true, y_prob_lgb)
f1_scores = 2 * (precision[:-1] * recall[:-1]) / (
    precision[:-1] + recall[:-1] + 1e-10
)
best_idx = np.argmax(f1_scores)
best_threshold = thresholds[best_idx]

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(thresholds, f1_scores, "b-", lw=2)
ax.axvline(best_threshold, color="r", linestyle="--",
           label=f"Best threshold = {best_threshold:.4f}")
ax.set_xlabel("Threshold"); ax.set_ylabel("F1 Score")
ax.set_title("F1 Score vs Threshold (LightGBM, Test Set)")
ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("figures/threshold_optimization.png", dpi=200)
plt.close()
print("Saved: figures/threshold_optimization.png")

# --- Confusion Matrix at best threshold ---
pred_best = (y_prob_lgb >= best_threshold).astype(int)
cm = confusion_matrix(y_true, pred_best)
print(f"\nBest threshold: {best_threshold:.4f}, Best F1: {f1_scores[best_idx]:.4f}")
print(f"Confusion matrix:\n{cm}")
print(f"Precision: {cm[1,1] / (cm[1,1] + cm[0,1] + 1e-10):.4f}")
print(f"Recall:    {cm[1,1] / (cm[1,1] + cm[1,0] + 1e-10):.4f}")

joblib.dump({
    "best_threshold": best_threshold,
    "best_f1": f1_scores[best_idx],
    "confusion_matrix": cm.tolist(),
}, "results/error_analysis.pkl")
print("Saved: results/error_analysis.pkl")

"""SHAP-based explanations for the LightGBM model.

IMPORTANT: Uses the RAW LightGBM model (lgb_raw.pkl), NOT the calibrated
wrapper (lgb_final.pkl), because shap.TreeExplainer requires a native tree model.
"""

import os, joblib, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
try:
    import shap
except ImportError:
    raise SystemExit("Install shap: pip install shap")

os.makedirs("figures", exist_ok=True)

# ── Load model and data ──────────────────────────────────────────
# USE RAW MODEL — TreeExplainer does NOT work with CalibratedClassifierCV
model_path = "models/lgb_raw.pkl"
if not os.path.exists(model_path):
    raise SystemExit(
        f"ERROR: {model_path} not found. "
        "Run the notebook first to generate trained models."
    )
best_model = joblib.load(model_path)
print(f"Loaded raw model: {model_path}")

X_train, X_val, X_test, y_train, y_val, y_test = joblib.load(
    "data/processed_data.pkl"
)

# ── SHAP TreeExplainer ───────────────────────────────────────────
print("Initializing SHAP TreeExplainer (may take 1–2 min)...")
explainer = shap.TreeExplainer(
    best_model,
    feature_perturbation="interventional",
    model_output="probability",
)

X_sample = X_test.sample(n=min(5000, len(X_test)), random_state=42)
shap_values_raw = explainer.shap_values(X_sample)

# Handle different SHAP output formats
if isinstance(shap_values_raw, list):
    shap_values = shap_values_raw[1]  # positive class
else:
    shap_values = shap_values_raw
shap_values = np.atleast_2d(shap_values)

ev = explainer.expected_value
base_val = ev[1] if isinstance(ev, list) else ev

print(f"SHAP base value: {base_val:.4f}")
print(f"SHAP values shape: {shap_values.shape}")

# ── 1. Summary plot ──────────────────────────────────────────────
print("\nGenerating SHAP summary plot...")
shap.summary_plot(shap_values, X_sample, show=False, max_display=20)
plt.tight_layout()
plt.savefig("figures/shap_summary.png", dpi=200)
plt.close()
print("Saved: figures/shap_summary.png")

# ── 2. Importance bar ────────────────────────────────────────────
print("Generating SHAP importance bar chart...")
shap.summary_plot(shap_values, X_sample, plot_type="bar", show=False, max_display=20)
plt.tight_layout()
plt.savefig("figures/shap_importance.png", dpi=200)
plt.close()
print("Saved: figures/shap_importance.png")

# Print top-10 features
importance = pd.DataFrame({
    "feature": X_sample.columns,
    "mean_abs_shap": np.abs(shap_values).mean(0),
}).sort_values("mean_abs_shap", ascending=False)
print("\nTop 10 features by mean |SHAP|:")
print(importance.head(10).to_string(index=False))
importance.to_csv("figures/shap_top_features.csv", index=False)

# ── 3. Waterfall ─────────────────────────────────────────────────
print("Generating SHAP waterfall plot...")
shap.waterfall_plot(
    shap.Explanation(
        values=shap_values[0],
        base_values=base_val,
        data=X_sample.iloc[0].values,
        feature_names=X_sample.columns.tolist(),
    ),
    show=False,
)
plt.tight_layout()
plt.savefig("figures/shap_waterfall.png", dpi=200)
plt.close()
print("Saved: figures/shap_waterfall.png")

# ── 4. Dependence plots for top 3 features ───────────────────────
print("Generating SHAP dependence plots...")
top3 = importance.nlargest(3, "mean_abs_shap")["feature"].tolist()
for feat in top3:
    shap.dependence_plot(feat, shap_values, X_sample, show=False)
    plt.tight_layout()
    plt.savefig(f"figures/shap_dependence_{feat}.png", dpi=200)
    plt.close()
    print(f"Saved: figures/shap_dependence_{feat}.png")

print("\n✅ SHAP analysis complete! All figures saved to figures/")

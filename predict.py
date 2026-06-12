"""5G User Prediction — Inference Script.

Applies the same preprocessing pipeline as the training notebook:
  1. log(1+x) transform on skewed features (num_34, num_35, num_36)
  2. StandardScaler on all numerical features
  3. Probability averaging across all three models (LGB + RF + LR)

Usage:
    python predict.py --input new_data.csv --output predictions.csv

Requirements:
    - models/lgb_final.pkl, models/rf_final.pkl, models/lr_final.pkl
    - models/scaler.pkl
"""

import argparse
import joblib
import numpy as np
import os
import pandas as pd
import sys

# Import shared config for consistency with the training notebook
try:
    from config import SKEWED_FEATURES
except ImportError:
    SKEWED_FEATURES = ["num_34", "num_35", "num_36"]

MODEL_FILES = [
    ("lr", "lr_final.pkl"),
    ("rf", "rf_final.pkl"),
    ("lgb", "lgb_final.pkl"),
]


def load_models(models_dir: str = "models") -> dict:
    """Load all available trained models from models_dir.

    Returns:
        dict[str, object]: Mapping from model name to loaded model.
        Exits with code 1 if no model could be loaded.
    """
    models = {}
    for name, file_name in MODEL_FILES:
        path = os.path.join(models_dir, file_name)
        if os.path.exists(path):
            try:
                models[name] = joblib.load(path)
                print(f"✓ Loaded {name}: {path}")
            except Exception as exc:
                print(f"✗ Failed to load {name}: {exc}")
    if not models:
        print("ERROR: No model files found in models/. Train models first.")
        sys.exit(1)
    return models


def apply_preprocessing(
    df: pd.DataFrame,
    models_dir: str = "models",
) -> pd.DataFrame:
    """Apply the same preprocessing used during training.

    Steps:
    1. Drop id/target columns if present
    2. log(1+x) transform on skewed features
    3. StandardScaler on numerical features
    """
    X = df.drop(
        columns=[c for c in ("id", "target") if c in df.columns],
        errors="ignore",
    )

    # Step 1: log(1+x) transform on heavily skewed features
    for col in SKEWED_FEATURES:
        if col in X.columns:
            # Clip negatives to 0 before log1p (safety — raw data shouldn't have them)
            X[col] = np.log1p(np.clip(X[col], 0, None))

    # Step 2: StandardScaler
    scaler_path = os.path.join(models_dir, "scaler.pkl")
    if os.path.exists(scaler_path):
        scaler = joblib.load(scaler_path)
        num_cols = [c for c in X.columns if c.startswith("num_")]
        if num_cols:
            X[num_cols] = scaler.transform(X[num_cols])
            print(f"✓ Scaled {len(num_cols)} numerical features")
    else:
        print("⚠ scaler.pkl not found — skipping standardization")

    return X


def predict(
    input_path: str,
    output_path: str,
    models_dir: str = "models",
    threshold: float = 0.5,
) -> None:
    """Run inference on new data.

    Args:
        input_path: Path to input CSV file.
        output_path: Path for output predictions CSV.
        models_dir: Directory containing model .pkl files and scaler.
        threshold: Decision threshold for binary prediction (default 0.5).
    """
    # Load data
    print(f"Loading input: {input_path}")
    df = pd.read_csv(input_path)
    print(f"  {len(df):,} rows, {len(df.columns)} columns")

    # Preserve IDs
    if "id" in df.columns:
        ids = df["id"].copy()
    else:
        ids = pd.Series(range(len(df)), name="id")

    # Preprocess
    X = apply_preprocessing(df, models_dir=models_dir)

    # Load models
    models = load_models(models_dir)

    # Generate predictions from each model
    probs = []
    for name, model in models.items():
        try:
            # Both CalibratedClassifierCV and raw classifiers support predict_proba
            prob = model.predict_proba(X)[:, 1]
            probs.append(prob)
            pos_rate = (prob >= threshold).mean()
            print(f"  [{name}] predicted {len(prob):,} samples "
                  f"(positive rate @ {threshold}: {pos_rate:.2%})")
        except Exception as exc:
            print(f"  [{name}] FAILED: {exc}")

    if not probs:
        print("ERROR: All model predictions failed.")
        sys.exit(1)

    # Ensemble: average probabilities across all available models
    avg_prob = np.mean(np.vstack(probs), axis=0)

    # Build output
    result = pd.DataFrame({
        "id": ids,
        "prob_5g": avg_prob,
        "pred_5g": (avg_prob >= threshold).astype(int),
    })

    # Also save per-model probabilities for transparency
    for i, (name, _) in enumerate(MODEL_FILES):
        if i < len(probs):
            result[f"prob_{name}"] = probs[i]

    # Save
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    result.to_csv(output_path, index=False, float_format="%.6f")

    print(f"\n✓ Saved {len(result):,} predictions → {output_path}")
    print(f"  Ensemble positive rate: {result['pred_5g'].mean():.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="5G User Prediction — Run inference with all three models."
    )
    parser.add_argument(
        "--input", required=True,
        help="Path to input CSV file (must match training schema)."
    )
    parser.add_argument(
        "--output", default="results/predictions.csv",
        help="Path for output predictions CSV (default: results/predictions.csv)."
    )
    parser.add_argument(
        "--models", default="models",
        help="Directory containing model .pkl files (default: models/)."
    )
    parser.add_argument(
        "--threshold", type=float, default=0.5,
        help="Decision threshold for binary classification (default: 0.5)."
    )
    args = parser.parse_args()

    predict(args.input, args.output, args.models, args.threshold)

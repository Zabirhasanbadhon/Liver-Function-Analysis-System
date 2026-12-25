"""
LiverCare AI - model training
Place the ILPD CSV at: dataset/liver_dataset.csv
Run: python train_model.py

Educational prototype only. This model is not a medical diagnostic tool.
"""

from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=UserWarning)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "liver_dataset.csv"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

# Canonical ILPD column order: 10 predictors + target.
COLUMNS = [
    "Age", "Gender", "TB", "DB", "Alkphos", "Sgpt",
    "Sgot", "TP", "ALB", "A/G Ratio", "Selector"
]
TARGET = "Selector"
CATEGORICAL_FEATURES = ["Gender"]
NUMERIC_FEATURES = [c for c in COLUMNS[:-1] if c not in CATEGORICAL_FEATURES]


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found:\n{path}\n\n"
            "Put your CSV file in the dataset folder and name it liver_dataset.csv."
        )

    # Read once with header inference, then detect whether the first row is data.
    df = pd.read_csv(path)
    normalized = {str(c).strip().lower() for c in df.columns}
    expected = {c.lower() for c in COLUMNS}

    if not expected.issubset(normalized):
        # The original UCI ILPD file is often distributed without headers.
        df = pd.read_csv(path, header=None)
        if df.shape[1] != len(COLUMNS):
            raise ValueError(
                f"Expected 11 columns (10 features + Selector), but found {df.shape[1]}.\n"
                "Check that this is the Indian Liver Patient Dataset (ILPD)."
            )
        df.columns = COLUMNS
    else:
        # Normalize common header spelling/spacing differences.
        rename = {}
        for col in df.columns:
            key = str(col).strip().lower()
            for canonical in COLUMNS:
                if key == canonical.lower():
                    rename[col] = canonical
        df = df.rename(columns=rename)
        missing = [c for c in COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Missing expected columns: {missing}")

    df = df[COLUMNS].copy()
    df.columns = [c.strip() for c in df.columns]

    # Clean text values and convert numeric fields.
    df["Gender"] = df["Gender"].astype("string").str.strip().str.title()
    for col in NUMERIC_FEATURES + [TARGET]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    before = len(df)
    df = df.dropna(subset=[TARGET])
    if len(df) != before:
        print(f"Removed {before - len(df)} row(s) with a missing target.")

    # ILPD convention: 1 = liver patient, 2 = non-liver patient.
    # Also accept an already-binary target (0 = non-liver, 1 = liver).
    target_values = set(df[TARGET].dropna().unique().tolist())
    if target_values.issubset({1, 2}):
        df[TARGET] = df[TARGET].map({1: 1, 2: 0})
    elif target_values.issubset({0, 1}):
        df[TARGET] = df[TARGET].astype(int)
    else:
        raise ValueError(
            f"Unexpected Selector values: {sorted(target_values)}. "
            "Expected ILPD labels 1/2 or binary labels 0/1. "
            "Do not train until the label meaning has been verified."
        )

    # Keep only known gender categories; missing values are imputed later.
    df["Gender"] = df["Gender"].replace({"M": "Male", "F": "Female"})
    invalid_gender = ~df["Gender"].isin(["Male", "Female"]) & df["Gender"].notna()
    if invalid_gender.any():
        print("Warning: unexpected Gender values found; they will be treated as missing.")
        df.loc[invalid_gender, "Gender"] = np.nan

    # Drop rows that contain no usable predictor values at all.
    feature_cols = COLUMNS[:-1]
    all_missing = df[feature_cols].isna().all(axis=1)
    if all_missing.any():
        df = df.loc[~all_missing].copy()

    if df[TARGET].nunique() != 2:
        raise ValueError("Training requires both target classes to be present.")

    return df


def build_pipeline(model):
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
    ])
    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])


def main():
    print("=" * 60)
    print("LiverCare AI - Training and Evaluation")
    print("=" * 60)

    df = load_dataset(DATA_PATH)
    X = df[COLUMNS[:-1]]
    y = df[TARGET].astype(int)

    print(f"\nDataset: {DATA_PATH}")
    print(f"Rows used: {len(df)}")
    print(f"Class counts (0 = non-liver, 1 = liver):\n{y.value_counts().sort_index()}")
    print("\nNote: these labels follow the commonly used ILPD encoding; verify "
          "the source file's label documentation.")

    # A stratified holdout set gives a more balanced class split.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=300, random_state=42, class_weight="balanced"
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=3000, class_weight="balanced", random_state=42
        ),
        "Support Vector Machine": SVC(
            kernel="rbf", C=1.0, probability=True,
            class_weight="balanced", random_state=42
        )
    }

    results = []
    fitted_models = {}

    for name, estimator in models.items():
        print(f"\nTraining {name}...")
        pipeline = build_pipeline(estimator)
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test)[:, 1]

        metrics = {
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(y_test, predictions, zero_division=0),
            "Recall": recall_score(y_test, predictions, zero_division=0),
            "F1 Score": f1_score(y_test, predictions, zero_division=0),
            "ROC AUC": roc_auc_score(y_test, probabilities)
        }
        results.append(metrics)
        fitted_models[name] = pipeline

        print(classification_report(
            y_test, predictions,
            target_names=["Non-liver class", "Liver class"],
            zero_division=0
        ))
        print("Confusion matrix (rows=actual, columns=predicted):")
        print(confusion_matrix(y_test, predictions))

    results_df = pd.DataFrame(results).sort_values(
        by=["F1 Score", "Recall", "ROC AUC"], ascending=False
    )
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(REPORT_DIR / "model_comparison.csv", index=False)

    best_name = results_df.iloc[0]["Model"]
    best_pipeline = fitted_models[best_name]

    # Save the full pipeline, including imputers, scaling and encoding.
    model_path = MODEL_DIR / "livercare_model.pkl"
    joblib.dump(best_pipeline, model_path)

    metadata = {
        "selected_model": best_name,
        "target_column": TARGET,
        "positive_class": 1,
        "class_meaning": {"0": "Non-liver class", "1": "Liver class"},
        "feature_order": COLUMNS[:-1],
        "test_metrics": results_df.iloc[0].to_dict(),
        "warning": "Educational estimate only; not clinically validated or a diagnosis."
    }
    with open(MODEL_DIR / "model_metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4, default=float)

    print("\n" + "=" * 60)
    print("MODEL COMPARISON (held-out test set)")
    print(results_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nSelected model: {best_name}")
    print(f"Saved model: {model_path}")
    print(f"Saved metrics: {REPORT_DIR / 'model_comparison.csv'}")
    print("\nTraining complete. Do not interpret this prototype as a medical diagnosis.")


if __name__ == "__main__":
    main()

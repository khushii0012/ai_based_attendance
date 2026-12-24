"""Train, evaluate, and save the student engagement Random Forest model."""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT_DIR / "dataset" / "student_data.csv"
MODEL_PATH = ROOT_DIR / "ml_model" / "predictor.pkl"
METRICS_PATH = ROOT_DIR / "ml_model" / "model_metrics.json"
FEATURE_COLUMNS = [
    "attendance_percentage",
    "study_hours_per_day",
    "assignment_completion",
    "quiz_average",
    "previous_gpa",
    "late_submissions",
    "class_participation",
    "lms_logins",
]
LABEL_ORDER = ["Low", "Medium", "High"]


def train_and_evaluate():
    """Fit the model and persist metrics and the fitted preprocessing pipeline."""
    if not DATASET_PATH.is_file():
        raise FileNotFoundError(
            f"Dataset not found at {DATASET_PATH}. Run ml_model/generate_dataset.py first."
        )
    dataset = pd.read_csv(DATASET_PATH)
    required_columns = set(FEATURE_COLUMNS + ["engagement_level"])
    missing_columns = required_columns.difference(dataset.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {', '.join(sorted(missing_columns))}")
    if dataset.empty or dataset["engagement_level"].isna().any():
        raise ValueError("Dataset must contain rows and non-missing engagement labels.")

    features = dataset[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    labels = dataset["engagement_level"].astype(str)
    if features.isna().all(axis=None):
        raise ValueError("Dataset has no usable numeric feature values.")
    if not set(labels.unique()).issubset(LABEL_ORDER):
        raise ValueError(f"Engagement labels must be drawn from {LABEL_ORDER}.")

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=0.20,
        random_state=42,
        stratify=labels,
    )
    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=250,
                    min_samples_leaf=2,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision_weighted": float(precision_score(y_test, predictions, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_test, predictions, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_test, predictions, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=LABEL_ORDER).tolist(),
        "labels": LABEL_ORDER,
        "train_size": int(len(x_train)),
        "test_size": int(len(x_test)),
    }

    joblib.dump({"model": model, "features": FEATURE_COLUMNS, "labels": LABEL_ORDER}, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"Training records: {len(x_train)} | Test records: {len(x_test)}")
    print(f"Accuracy:  {metrics['accuracy']:.3f}")
    print(f"Precision: {metrics['precision_weighted']:.3f} (weighted)")
    print(f"Recall:    {metrics['recall_weighted']:.3f} (weighted)")
    print(f"F1-score:  {metrics['f1_weighted']:.3f} (weighted)")
    print("Confusion matrix (rows=true, columns=predicted; Low, Medium, High):")
    print(pd.DataFrame(metrics["confusion_matrix"], index=LABEL_ORDER, columns=LABEL_ORDER))
    print(f"Saved model: {MODEL_PATH}")
    print(f"Saved metrics: {METRICS_PATH}")
    return model, metrics


if __name__ == "__main__":
    train_and_evaluate()

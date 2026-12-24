"""Load the saved Random Forest and return predictions with class probabilities."""

from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from django.conf import settings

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


class ModelUnavailableError(RuntimeError):
    """Raised when the saved predictor cannot be loaded or used."""


@lru_cache(maxsize=1)
def get_model_bundle():
    """Load the saved predictor once per Django process."""
    model_path: Path = settings.BASE_DIR / "ml_model" / "predictor.pkl"
    try:
        bundle = joblib.load(model_path)
    except (OSError, ValueError, EOFError, ImportError) as exc:
        raise ModelUnavailableError(
            f"Trained model is unavailable at {model_path}."
        ) from exc

    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ModelUnavailableError("The saved model artifact has an invalid format.")
    return bundle


def predict_engagement_with_probabilities(student_data):
    """Return the predicted label and a probability for each model class."""
    values = {column: student_data[column] for column in FEATURE_COLUMNS}
    model = get_model_bundle()["model"]
    profile = pd.DataFrame([values], columns=FEATURE_COLUMNS)
    label = str(model.predict(profile)[0])
    class_probabilities = model.predict_proba(profile)[0]
    probabilities = {
        str(class_name): float(probability)
        for class_name, probability in zip(model.classes_, class_probabilities)
    }
    return label, probabilities

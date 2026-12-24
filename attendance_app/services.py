"""Small service layer for formatting predictions and feedback."""

import pandas as pd

from ml_model.predict_utils import (
    FEATURE_COLUMNS,
    ModelUnavailableError,
    get_model_bundle,
    predict_engagement_with_probabilities,
)

def predict_engagement(student_data):
    label, _confidence = predict_engagement_with_confidence(student_data)
    return label


def predict_engagement_with_confidence(student_data):
    """Return the saved model's class and its highest predicted class probability."""
    label, probabilities = predict_engagement_with_probabilities(student_data)
    return label, max(probabilities.values())


def make_explanation(student_data):
    """Describe concrete strengths and next steps without claiming model causality."""
    strengths = []
    improvement_areas = []

    if student_data["attendance_percentage"] >= 80:
        strengths.append("regular attendance")
    else:
        improvement_areas.append("attend more classes consistently")
    if student_data["assignment_completion"] >= 75:
        strengths.append("assignment completion")
    else:
        improvement_areas.append("complete and submit more assignments on time")
    if student_data["quiz_average"] >= 70:
        strengths.append("quiz performance")
    else:
        improvement_areas.append("review course material regularly to improve quiz results")
    if student_data["class_participation"] >= 6:
        strengths.append("class participation")
    else:
        improvement_areas.append("take part more actively in class")
    if student_data["late_submissions"] > 4:
        improvement_areas.append("plan ahead to reduce late submissions")

    parts = []
    if strengths:
        parts.append("Positive signals include " + ", ".join(strengths) + ".")
    if improvement_areas:
        parts.append("Potential next steps: " + "; ".join(improvement_areas) + ".")
    if not parts:
        parts.append("The supplied indicators are generally balanced; keep these habits consistent.")
    parts.append(
        "The category is the Random Forest's learned pattern, while these notes summarize the submitted profile."
    )
    return " ".join(parts)

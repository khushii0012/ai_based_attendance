"""Generate a reproducible synthetic dataset with behavior-based engagement labels."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_PATH = ROOT_DIR / "dataset" / "student_data.csv"
RANDOM_SEED = 42
RECORD_COUNT = 1_000


def generate_dataset(record_count=RECORD_COUNT, seed=RANDOM_SEED):
    """Return records whose class label is derived from meaningful behaviors."""
    rng = np.random.default_rng(seed)
    engagement_tendency = rng.beta(2.2, 2.0, record_count)

    attendance = np.clip(48 + 48 * engagement_tendency + rng.normal(0, 9, record_count), 0, 100)
    study_hours = np.clip(0.3 + 6.7 * engagement_tendency + rng.normal(0, 1.2, record_count), 0, 10)
    assignments = np.clip(24 + 73 * engagement_tendency + rng.normal(0, 12, record_count), 0, 100)
    quiz_average = np.clip(25 + 69 * engagement_tendency + rng.normal(0, 13, record_count), 0, 100)
    previous_gpa = np.clip(1.0 + 2.7 * engagement_tendency + rng.normal(0, 0.45, record_count), 0, 4)
    late_submissions = np.clip(
        np.rint(9 - 8 * engagement_tendency + rng.normal(0, 2, record_count)), 0, 15
    ).astype(int)
    participation = np.clip(0.5 + 8.5 * engagement_tendency + rng.normal(0, 1.7, record_count), 0, 10)
    lms_logins = np.clip(
        np.rint(3 + 39 * engagement_tendency + rng.normal(0, 7, record_count)), 0, 60
    ).astype(int)

    normalized_score = (
        0.20 * attendance / 100
        + 0.10 * study_hours / 10
        + 0.15 * assignments / 100
        + 0.16 * quiz_average / 100
        + 0.14 * previous_gpa / 4
        + 0.08 * (1 - late_submissions / 15)
        + 0.09 * participation / 10
        + 0.08 * lms_logins / 60
        + rng.normal(0, 0.025, record_count)
    )
    engagement_level = np.select(
        [normalized_score < 0.40, normalized_score < 0.64],
        ["Low", "Medium"],
        default="High",
    )

    return pd.DataFrame(
        {
            "attendance_percentage": np.round(attendance, 1),
            "study_hours_per_day": np.round(study_hours, 1),
            "assignment_completion": np.round(assignments, 1),
            "quiz_average": np.round(quiz_average, 1),
            "previous_gpa": np.round(previous_gpa, 2),
            "late_submissions": late_submissions,
            "class_participation": np.round(participation, 1),
            "lms_logins": lms_logins,
            "engagement_level": engagement_level,
        }
    )


def main():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    dataset = generate_dataset()
    dataset.to_csv(OUTPUT_PATH, index=False)
    print(f"Generated {len(dataset)} records at {OUTPUT_PATH}")
    print(dataset["engagement_level"].value_counts().reindex(["Low", "Medium", "High"], fill_value=0))


if __name__ == "__main__":
    main()

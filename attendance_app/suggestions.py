"""Generate supportive, rule-based learning suggestions from monthly indicators."""


def get_learning_suggestions(record):
    """Return practical encouragement based on the latest monthly record."""
    suggestions = []
    if record.attendance_percentage < 75:
        suggestions.append(
            "Building a regular attendance routine can help you stay connected with each lesson."
        )
    if record.quiz_average < 50:
        suggestions.append(
            "Try revising the topics that felt hardest and ask your teacher about anything unclear."
        )
    if record.late_submissions > 2:
        suggestions.append(
            "A small weekly plan may make it easier to submit assignments on time."
        )
    if record.lms_logins < 10:
        suggestions.append(
            "Checking the learning portal regularly can help you keep up with class resources and updates."
        )
    if not suggestions:
        suggestions.append(
            "Your current learning habits are building a good foundation. Keep up the steady effort."
        )
    return suggestions

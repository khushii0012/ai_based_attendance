"""Private, local study guidance based on one student's subject record."""


def answer_study_question(question, *, subject_name, record, engagement, suggestions):
    """Build a supportive response without contacting an external AI service."""
    normalized_question = question.casefold()

    if any(word in normalized_question for word in ("quiz", "exam", "test", "score")):
        focus = (
            "Choose one topic that felt difficult, review a worked example, and then try "
            "two practice questions without looking at the solution."
        )
    elif any(word in normalized_question for word in ("attendance", "class", "miss")):
        focus = (
            "Pick a realistic routine for getting to class, prepare what you need the night "
            "before, and review missed notes as soon as you can."
        )
    elif any(word in normalized_question for word in ("assignment", "homework", "submit", "late")):
        focus = (
            "Break the task into small steps, set an early personal deadline, and leave time "
            "to check your work before submitting."
        )
    elif any(word in normalized_question for word in ("login", "lms", "portal", "resource")):
        focus = (
            "Set a regular time to check the course portal for notes, practice materials, "
            "and upcoming class updates."
        )
    else:
        focus = (
            "Write down the part that feels confusing, explain it in your own words, and "
            "work through one simple example before trying a harder one."
        )

    if record is None:
        profile_summary = (
            f"I don't have a monthly record for {subject_name} yet, so I can only offer "
            "general study guidance."
        )
    else:
        profile_summary = (
            f"For your latest {subject_name} record, attendance is "
            f"{record.attendance_percentage:g}%, quiz average is {record.quiz_average:g}%, "
            f"and the engagement category is {engagement or record.predicted_engagement}."
        )

    next_step = suggestions[0] if suggestions else (
        "Keep building a steady routine and notice which study methods help you learn."
    )
    return (
        f"{profile_summary} {focus} A useful next step: {next_step} "
        "This is supportive study guidance, not a judgment about you."
    )

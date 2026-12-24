"""Helpers for identifying users assigned to one platform role."""

STUDENT_ROLE = "Student"
TEACHER_ROLE = "Teacher"


def get_user_role(user):
    """Return a role only when the user has exactly one supported role."""
    if not user.is_authenticated:
        return None

    roles = set(
        user.groups.filter(name__in=[STUDENT_ROLE, TEACHER_ROLE]).values_list("name", flat=True)
    )
    if len(roles) == 1:
        return roles.pop()
    return None

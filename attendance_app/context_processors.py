from .models import Notice, NoticeRead, StudentProfile
from .roles import get_user_role


def user_role(request):
    """Make the current user's role available to the navigation template."""
    role = get_user_role(request.user)
    unread_notice_count = 0
    if role == "Student":
        student_profile = StudentProfile.objects.filter(user=request.user).first()
        if student_profile:
            unread_notice_count = (
                Notice.objects.filter(subject__enrollments__student=student_profile)
                .exclude(student_reads__student=student_profile, student_reads__is_read=True)
                .distinct()
                .count()
            )
    return {
        "user_role": role,
        "unread_notice_count": unread_notice_count,
    }

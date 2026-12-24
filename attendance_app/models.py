from django.conf import settings
from django.core.validators import MaxValueValidator, MinValueValidator
from django.db import models


ENGAGEMENT_CHOICES = [
    ("Low", "Low"),
    ("Medium", "Medium"),
    ("High", "High"),
]


class Subject(models.Model):
    """A subject taught by a teacher account."""

    name = models.CharField(max_length=100)
    code = models.CharField(max_length=20, unique=True)
    teacher = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="taught_subjects",
    )

    class Meta:
        ordering = ["name"]

    def __str__(self):
        return f"{self.code} — {self.name}"


class StudentProfile(models.Model):
    """Student-specific information linked to Django's user account."""

    user = models.OneToOneField(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="student_profile",
    )
    roll_number = models.CharField(max_length=30, unique=True)
    class_name = models.CharField(max_length=50)

    class Meta:
        ordering = ["roll_number"]

    def __str__(self):
        return f"{self.roll_number} — {self.user.get_full_name() or self.user.username}"


class Enrollment(models.Model):
    """Connect a student profile to a subject they attend."""

    student = models.ForeignKey(
        StudentProfile,
        on_delete=models.CASCADE,
        related_name="enrollments",
    )
    subject = models.ForeignKey(
        Subject,
        on_delete=models.CASCADE,
        related_name="enrollments",
    )

    class Meta:
        ordering = ["student__roll_number", "subject__name"]
        constraints = [
            models.UniqueConstraint(
                fields=["student", "subject"],
                name="unique_student_subject_enrollment",
            )
        ]

    def __str__(self):
        return f"{self.student} — {self.subject}"


class MonthlyRecord(models.Model):
    """Monthly academic and behavioral inputs and the saved model's result."""

    student = models.ForeignKey(
        StudentProfile,
        on_delete=models.CASCADE,
        related_name="monthly_records",
    )
    subject = models.ForeignKey(
        Subject,
        on_delete=models.CASCADE,
        related_name="monthly_records",
    )
    month = models.PositiveSmallIntegerField(
        validators=[MinValueValidator(1), MaxValueValidator(12)]
    )
    year = models.PositiveSmallIntegerField(
        validators=[MinValueValidator(2000), MaxValueValidator(2100)]
    )
    attendance_percentage = models.FloatField(
        validators=[MinValueValidator(0), MaxValueValidator(100)]
    )
    study_hours_per_day = models.FloatField(
        validators=[MinValueValidator(0), MaxValueValidator(24)]
    )
    assignment_completion = models.FloatField(
        validators=[MinValueValidator(0), MaxValueValidator(100)]
    )
    quiz_average = models.FloatField(
        validators=[MinValueValidator(0), MaxValueValidator(100)]
    )
    previous_gpa = models.FloatField(
        validators=[MinValueValidator(0), MaxValueValidator(4)]
    )
    late_submissions = models.PositiveSmallIntegerField(
        validators=[MaxValueValidator(30)]
    )
    class_participation = models.FloatField(
        validators=[MinValueValidator(0), MaxValueValidator(10)]
    )
    lms_logins = models.PositiveSmallIntegerField(
        validators=[MaxValueValidator(100)]
    )
    predicted_engagement = models.CharField(
        max_length=10,
        choices=ENGAGEMENT_CHOICES,
    )
    confidence_score = models.FloatField(
        validators=[MinValueValidator(0), MaxValueValidator(1)]
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-year", "-month", "student__roll_number", "subject__name"]
        constraints = [
            models.UniqueConstraint(
                fields=["student", "subject", "month", "year"],
                name="unique_monthly_student_subject_record",
            )
        ]

    def __str__(self):
        return (
            f"{self.student.roll_number} — {self.subject.code} — "
            f"{self.year}-{self.month:02d}"
        )


class Notice(models.Model):
    """A teacher's announcement or assignment for one subject."""

    subject = models.ForeignKey(
        Subject,
        on_delete=models.CASCADE,
        related_name="notices",
    )
    teacher = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="posted_notices",
    )
    title = models.CharField(max_length=200)
    message = models.TextField()
    is_assignment = models.BooleanField(default=False)
    due_date = models.DateField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return self.title


class NoticeRead(models.Model):
    """Track whether a student has read a notice."""

    student = models.ForeignKey(
        StudentProfile,
        on_delete=models.CASCADE,
        related_name="notice_reads",
    )
    notice = models.ForeignKey(
        Notice,
        on_delete=models.CASCADE,
        related_name="student_reads",
    )
    is_read = models.BooleanField(default=False)
    read_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["-read_at"]
        constraints = [
            models.UniqueConstraint(
                fields=["student", "notice"],
                name="unique_notice_read_per_student",
            )
        ]

    def __str__(self):
        return f"{self.student.roll_number} read {self.notice.title}"

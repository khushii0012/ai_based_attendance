"""Create a small, repeatable classroom with model-generated monthly records."""

import random
from datetime import date

from django.contrib.auth import get_user_model
from django.contrib.auth.hashers import make_password
from django.contrib.auth.models import Group
from django.core.management.base import BaseCommand, CommandError
from django.db import transaction

from attendance_app.models import Enrollment, MonthlyRecord, StudentProfile, Subject
from attendance_app.roles import STUDENT_ROLE, TEACHER_ROLE
from attendance_app.services import ModelUnavailableError, predict_engagement_with_confidence

User = get_user_model()

TEACHER_USERNAME = "demo_teacher"
STUDENT_NAMES = [
    ("Aarav", "Sharma"),
    ("Diya", "Patel"),
    ("Kabir", "Mehta"),
    ("Ananya", "Rao"),
    ("Ishaan", "Verma"),
]
SUBJECTS = [
    ("Maths", "MATH101"),
    ("Physics", "PHY101"),
    ("Chemistry", "CHEM101"),
    ("English", "ENG101"),
]


def previous_months(count, today=None):
    """Return the most recent months as (year, month), including this month."""
    today = today or date.today()
    months = []
    year, month = today.year, today.month
    for _ in range(count):
        months.append((year, month))
        month -= 1
        if month == 0:
            year -= 1
            month = 12
    return list(reversed(months))


def bounded(value, minimum, maximum, digits=1):
    return round(max(minimum, min(maximum, value)), digits)


class Command(BaseCommand):
    help = "Seed one teacher, five students, four subjects, and three months of predictions."

    def add_arguments(self, parser):
        parser.add_argument(
            "--seed",
            type=int,
            default=42,
            help="Random seed for repeatable demo record values (default: 42).",
        )

    @transaction.atomic
    def handle(self, *args, **options):
        teacher_group, _ = Group.objects.get_or_create(name=TEACHER_ROLE)
        student_group, _ = Group.objects.get_or_create(name=STUDENT_ROLE)

        teacher = self.get_seed_user(
            TEACHER_USERNAME,
            first_name="Demo",
            last_name="Teacher",
            email="demo.teacher@example.com",
        )
        teacher.groups.remove(student_group)
        teacher.groups.add(teacher_group)

        students = []
        for index, (first_name, last_name) in enumerate(STUDENT_NAMES, start=1):
            user = self.get_seed_user(
                f"demo_student_{index:02d}",
                first_name=first_name,
                last_name=last_name,
                email=f"demo.student{index:02d}@example.com",
            )
            user.groups.remove(teacher_group)
            user.groups.add(student_group)
            profile, _ = StudentProfile.objects.get_or_create(
                user=user,
                defaults={
                    "roll_number": f"DEMO{index:03d}",
                    "class_name": "MCA-1",
                },
            )
            students.append(profile)

        subjects = []
        for name, code in SUBJECTS:
            subject, _ = Subject.objects.update_or_create(
                code=code,
                defaults={"name": name, "teacher": teacher},
            )
            subjects.append(subject)

        for student in students:
            for subject in subjects:
                Enrollment.objects.get_or_create(student=student, subject=subject)

        rng = random.Random(options["seed"])
        periods = previous_months(3)
        try:
            for student in students:
                student_engagement = rng.uniform(0.23, 0.82)
                for subject_index, subject in enumerate(subjects):
                    subject_adjustment = (subject_index - 1.5) * 0.025
                    for month_offset, (year, month) in enumerate(periods):
                        trend = month_offset * rng.uniform(-0.012, 0.025)
                        level = max(
                            0.12,
                            min(0.92, student_engagement + subject_adjustment + trend),
                        )
                        profile = {
                            "attendance_percentage": bounded(
                                48 + 48 * level + rng.gauss(0, 7), 0, 100
                            ),
                            "study_hours_per_day": bounded(
                                0.3 + 6.7 * level + rng.gauss(0, 0.9), 0, 10
                            ),
                            "assignment_completion": bounded(
                                24 + 73 * level + rng.gauss(0, 9), 0, 100
                            ),
                            "quiz_average": bounded(
                                25 + 69 * level + rng.gauss(0, 10), 0, 100
                            ),
                            "previous_gpa": bounded(
                                1 + 2.7 * level + rng.gauss(0, 0.3), 0, 4, digits=2
                            ),
                            "late_submissions": int(
                                bounded(9 - 8 * level + rng.gauss(0, 1.5), 0, 15, digits=0)
                            ),
                            "class_participation": bounded(
                                0.5 + 8.5 * level + rng.gauss(0, 1.2), 0, 10
                            ),
                            "lms_logins": int(
                                bounded(3 + 39 * level + rng.gauss(0, 5), 0, 60, digits=0)
                            ),
                        }
                        label, confidence = predict_engagement_with_confidence(profile)
                        MonthlyRecord.objects.update_or_create(
                            student=student,
                            subject=subject,
                            month=month,
                            year=year,
                            defaults={
                                **profile,
                                "predicted_engagement": label,
                                "confidence_score": round(confidence, 4),
                            },
                        )
        except ModelUnavailableError as exc:
            raise CommandError(
                "The saved predictor is required to seed predicted engagement records. "
                "Ensure ml_model/predictor.pkl exists; this command does not retrain it."
            ) from exc

        self.stdout.write(
            self.style.SUCCESS(
                "Demo data is ready: 1 teacher, 5 students, 4 subjects, "
                f"{Enrollment.objects.filter(student__in=students, subject__in=subjects).count()} "
                f"enrollments, and {MonthlyRecord.objects.filter(student__in=students, subject__in=subjects).count()} "
                "monthly records."
            )
        )
        self.stdout.write(
            "Seeded accounts have unusable passwords. Set account passwords in Django admin "
            "if you need to sign in as a demo user."
        )

    @staticmethod
    def get_seed_user(username, *, first_name, last_name, email):
        user, created = User.objects.get_or_create(
            username=username,
            defaults={
                "first_name": first_name,
                "last_name": last_name,
                "email": email,
                "password": make_password(None),
            },
        )
        if created:
            return user

        changed = False
        for field, value in (
            ("first_name", first_name),
            ("last_name", last_name),
            ("email", email),
        ):
            if getattr(user, field) != value:
                setattr(user, field, value)
                changed = True
        if changed:
            user.save(update_fields=["first_name", "last_name", "email"])
        return user

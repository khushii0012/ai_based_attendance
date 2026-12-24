import json
import logging
from datetime import date, timedelta
from functools import wraps

import pandas as pd
from django.contrib import messages
from django.contrib.auth import login
from django.contrib.auth.decorators import login_required
from django.contrib.auth.models import Group
from django.contrib.auth.views import LoginView
from django.db import IntegrityError, transaction
from django.db.models import Exists, OuterRef
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.utils import timezone

from ml_model.predict_utils import (
    ModelUnavailableError as PredictorUnavailableError,
    predict_engagement_with_probabilities,
)

from .forms import (
    MonthlyRecordForm,
    NoticeForm,
    StudentEngagementForm,
    StudentLoginForm,
    StudentRegistrationForm,
    StudyQuestionForm,
)
from .models import Enrollment, MonthlyRecord, Notice, NoticeRead, StudentProfile
from .roles import STUDENT_ROLE, TEACHER_ROLE, get_user_role
from .services import ModelUnavailableError, get_model_bundle, make_explanation, predict_engagement
from .suggestions import get_learning_suggestions
from .study_assistant import answer_study_question

logger = logging.getLogger(__name__)
LABEL_ORDER = ["Low", "Medium", "High"]
LABEL_DESCRIPTIONS = {
    "Low": "The profile shows several opportunities to build consistent study and participation habits.",
    "Medium": "The profile reflects a developing level of engagement with a mix of positive habits and areas to strengthen.",
    "High": "The profile shows strong, consistent academic and learning-platform engagement signals.",
}


class RoleBasedLoginView(LoginView):
    """Use Django's login flow, then send users directly to their role dashboard."""

    template_name = "registration/login.html"
    authentication_form = StudentLoginForm
    redirect_authenticated_user = True

    def get_success_url(self):
        role = get_user_role(self.request.user)
        if role == STUDENT_ROLE:
            return reverse("attendance_app:student_dashboard")
        if role == TEACHER_ROLE:
            return reverse("attendance_app:teacher_dashboard")
        return reverse("attendance_app:role_redirect")


def role_required(required_role):
    """Require authentication and exactly the requested Student or Teacher role."""
    def decorator(view_function):
        @login_required
        @wraps(view_function)
        def wrapped_view(request, *args, **kwargs):
            if get_user_role(request.user) != required_role:
                return render(request, "registration/forbidden.html", status=403)
            return view_function(request, *args, **kwargs)

        return wrapped_view

    return decorator


def role_redirect(request):
    """Send a logged-in user to their own dashboard."""
    if not request.user.is_authenticated:
        return redirect("attendance_app:login")

    role = get_user_role(request.user)
    if role == STUDENT_ROLE:
        return redirect("attendance_app:student_dashboard")
    if role == TEACHER_ROLE:
        return redirect("attendance_app:teacher_dashboard")
    return render(request, "registration/forbidden.html", status=403)


def register_student(request):
    """Allow public registration for students only."""
    if request.user.is_authenticated:
        return redirect("attendance_app:role_redirect")

    form = StudentRegistrationForm(request.POST or None)
    if request.method == "POST" and form.is_valid():
        with transaction.atomic():
            student = form.save()
            student.groups.add(Group.objects.get(name=STUDENT_ROLE))
        login(request, student)
        messages.success(request, "Your student account has been created.")
        return redirect("attendance_app:student_dashboard")

    return render(request, "registration/register.html", {"form": form})


@role_required(STUDENT_ROLE)
def student_dashboard(request):
    student_profile = StudentProfile.objects.filter(user=request.user).first()
    subject_cards = []
    model_unavailable = False

    if student_profile:
        enrollments = Enrollment.objects.filter(student=student_profile).select_related(
            "subject", "subject__teacher"
        )
        latest_records = {}
        records = (
            MonthlyRecord.objects.filter(student=student_profile)
            .order_by("subject_id", "-year", "-month", "-created_at")
            .select_related("subject")
        )
        for record in records:
            latest_records.setdefault(record.subject_id, record)

        for enrollment in enrollments:
            latest_record = latest_records.get(enrollment.subject_id)
            prediction = None
            probabilities = []
            if latest_record and not model_unavailable:
                try:
                    label, class_probabilities = predict_engagement_with_probabilities(
                        monthly_record_features(latest_record)
                    )
                    prediction = label
                    probabilities = [
                        {"label": name, "percentage": round(value * 100, 1)}
                        for name, value in class_probabilities.items()
                    ]
                except PredictorUnavailableError:
                    logger.exception("Unable to load model for student subject dashboard.")
                    messages.error(
                        request,
                        "Engagement predictions are temporarily unavailable because the saved model could not be loaded.",
                    )
                    model_unavailable = True
            subject_cards.append(
                {
                    "subject": enrollment.subject,
                    "record": latest_record,
                    "prediction": prediction,
                    "probabilities": probabilities,
                }
            )

        notices = get_student_notices(student_profile)

    return render(
        request,
        "student_dashboard.html",
        {
            "subject_cards": subject_cards,
            "student_profile": student_profile,
            "model_unavailable": model_unavailable,
            "notices": notices if student_profile else [],
        },
    )


@role_required(STUDENT_ROLE)
def student_subject_detail(request, subject_id):
    student_profile = get_object_or_404(StudentProfile, user=request.user)
    enrollment = get_object_or_404(
        Enrollment.objects.select_related("subject", "subject__teacher"),
        student=student_profile,
        subject_id=subject_id,
    )
    records = list(
        MonthlyRecord.objects.filter(student=student_profile, subject=enrollment.subject)
        .order_by("year", "month", "created_at")
    )
    latest_record = records[-1] if records else None
    chart_records = {}
    for record in records:
        chart_records[(record.year, record.month)] = record
    chart_records = sorted(chart_records.values(), key=lambda record: (record.year, record.month))
    chart_data = {
        "labels": [f"{record.year}-{record.month:02d}" for record in chart_records],
        "engagement_scores": [
            {"Low": 1, "Medium": 2, "High": 3}.get(record.predicted_engagement)
            for record in chart_records
        ],
        "quiz_averages": [record.quiz_average for record in chart_records],
    }
    trend = None
    if latest_record:
        previous_year, previous_month = latest_record.year, latest_record.month - 1
        if previous_month == 0:
            previous_year -= 1
            previous_month = 12
        previous_record = next(
            (
                record for record in reversed(records[:-1])
                if (record.year, record.month) == (previous_year, previous_month)
            ),
            None,
        )
        if previous_record:
            score_for = {"Low": 1, "Medium": 2, "High": 3}
            current_score = score_for.get(latest_record.predicted_engagement)
            previous_score = score_for.get(previous_record.predicted_engagement)
            if current_score is not None and previous_score is not None:
                trend = (
                    "Improved"
                    if current_score > previous_score
                    else "Declined"
                    if current_score < previous_score
                    else "Stable"
                )
    notices = get_student_notices(student_profile, subject=enrollment.subject)
    suggestions = get_learning_suggestions(latest_record) if latest_record else []
    probabilities = []
    prediction = None
    if latest_record:
        try:
            prediction, class_probabilities = predict_engagement_with_probabilities(
                monthly_record_features(latest_record)
            )
            probabilities = [
                {"label": name, "percentage": round(value * 100, 1)}
                for name, value in class_probabilities.items()
            ]
        except PredictorUnavailableError:
            logger.exception("Unable to load model for student subject detail.")
            messages.error(
                request,
                "The saved model could not be loaded, so this subject's current prediction is unavailable.",
            )

    chat_session_key = f"study_chat_{request.user.pk}_{enrollment.subject_id}"
    chat_history = request.session.get(chat_session_key, [])
    chat_form = StudyQuestionForm()
    if request.method == "POST":
        chat_form = StudyQuestionForm(request.POST)
        if chat_form.is_valid():
            answer = answer_study_question(
                chat_form.cleaned_data["question"],
                subject_name=enrollment.subject.name,
                record=latest_record,
                engagement=prediction,
                suggestions=suggestions,
            )
            chat_history = (chat_history + [
                {
                    "question": chat_form.cleaned_data["question"],
                    "answer": answer,
                }
            ])[-10:]
            request.session[chat_session_key] = chat_history
            return redirect(
                "attendance_app:student_subject_detail",
                subject_id=enrollment.subject_id,
            )

    return render(
        request,
        "student_subject_detail.html",
        {
            "subject": enrollment.subject,
            "latest_record": latest_record,
            "prediction": prediction,
            "probabilities": probabilities,
            "notices": notices,
            "chart_data": chart_data,
            "trend": trend,
            "suggestions": suggestions,
            "chat_form": chat_form,
            "chat_history": chat_history,
        },
    )


def get_student_notices(student_profile, subject=None):
    """Return only notices for the student's enrollments with read and due flags."""
    read_by_student = NoticeRead.objects.filter(
        notice_id=OuterRef("pk"),
        student=student_profile,
        is_read=True,
    )
    notices = (
        Notice.objects.filter(subject__enrollments__student=student_profile)
        .annotate(is_read=Exists(read_by_student))
        .select_related("subject", "teacher")
        .order_by("-created_at")
        .distinct()
    )
    if subject is not None:
        notices = notices.filter(subject=subject)

    today = timezone.localdate()
    due_soon_end = today + timedelta(days=7)
    for notice in notices:
        notice.due_soon = (
            notice.is_assignment
            and notice.due_date is not None
            and today <= notice.due_date <= due_soon_end
        )
    return notices


@role_required(STUDENT_ROLE)
def mark_notice_read(request, notice_id):
    if request.method != "POST":
        return redirect("attendance_app:student_dashboard")

    student_profile = get_object_or_404(StudentProfile, user=request.user)
    notice = get_object_or_404(
        Notice.objects.filter(subject__enrollments__student=student_profile).distinct(),
        pk=notice_id,
    )
    NoticeRead.objects.get_or_create(
        student=student_profile,
        notice=notice,
        defaults={"is_read": True, "read_at": timezone.now()},
    )
    return redirect(
        "attendance_app:student_subject_detail",
        subject_id=notice.subject_id,
    )


def monthly_record_features(record):
    """Map a saved monthly record to the feature names expected by the model."""
    return {
        "attendance_percentage": record.attendance_percentage,
        "study_hours_per_day": record.study_hours_per_day,
        "assignment_completion": record.assignment_completion,
        "quiz_average": record.quiz_average,
        "previous_gpa": record.previous_gpa,
        "late_submissions": record.late_submissions,
        "class_participation": record.class_participation,
        "lms_logins": record.lms_logins,
    }


@role_required(TEACHER_ROLE)
def teacher_dashboard(request):
    subjects = request.user.taught_subjects.prefetch_related(
        "enrollments__student__user"
    ).order_by("name")
    dashboard_subjects = []
    for subject in subjects:
        enrollments = list(subject.enrollments.select_related("student__user"))
        students = []
        distribution = {"Low": 0, "Medium": 0, "High": 0}
        for enrollment in enrollments:
            latest_record = (
                MonthlyRecord.objects.filter(
                    student=enrollment.student,
                    subject=subject,
                )
                .order_by("-year", "-month", "-created_at")
                .first()
            )
            if latest_record:
                distribution[latest_record.predicted_engagement] += 1
            students.append(
                {
                    "profile": enrollment.student,
                    "latest_record": latest_record,
                }
            )

        dashboard_subjects.append(
            {
                "subject": subject,
                "students": students,
                "needs_attention": [
                    student for student in students
                    if student["latest_record"]
                    and student["latest_record"].predicted_engagement == "Low"
                ],
                "distribution": distribution,
                "notices": subject.notices.all()[:5],
            }
        )

    return render(
        request,
        "teacher_dashboard.html",
        {
            "dashboard_subjects": dashboard_subjects,
            "chart_data": [
                {
                    "subject_id": item["subject"].id,
                    "distribution": item["distribution"],
                }
                for item in dashboard_subjects
            ],
        },
    )


@role_required(TEACHER_ROLE)
def teacher_notice_create(request, subject_id):
    subject = get_object_or_404(
        request.user.taught_subjects,
        pk=subject_id,
    )
    form = NoticeForm(
        request.POST or None,
        teacher=request.user,
        initial={"subject": subject},
    )
    if request.method == "POST":
        if form.is_valid():
            if form.cleaned_data["subject"] != subject:
                form.add_error("subject", "Choose the subject shown on this page.")
            else:
                notice = form.save(commit=False)
                notice.teacher = request.user
                notice.save()
                messages.success(request, "Notice published for this subject.")
                return redirect("attendance_app:teacher_dashboard")

    return render(
        request,
        "teacher_notice_form.html",
        {"form": form, "subject": subject},
    )


def get_teacher_enrollment(request, subject_id, student_id):
    """Look up a student only within one of the current teacher's subjects."""
    return get_object_or_404(
        Enrollment.objects.select_related("student__user", "subject"),
        subject_id=subject_id,
        student_id=student_id,
        subject__teacher=request.user,
    )


@role_required(TEACHER_ROLE)
def teacher_record_create(request, subject_id, student_id):
    enrollment = get_teacher_enrollment(request, subject_id, student_id)
    today = date.today()
    initial = {"month": today.month, "year": today.year}
    form = MonthlyRecordForm(request.POST or None, initial=initial)

    if request.method == "POST" and form.is_valid():
        record = form.save(commit=False)
        record.student = enrollment.student
        record.subject = enrollment.subject
        if not set_model_result(form, record):
            return render(
                request,
                "teacher_record_form.html",
                {"form": form, "enrollment": enrollment, "is_edit": False},
            )

        try:
            with transaction.atomic():
                record.save()
        except IntegrityError:
            form.add_error(
                None,
                "A monthly record for this student, subject, and month already exists. Edit the existing record instead.",
            )
            return render(
                request,
                "teacher_record_form.html",
                {"form": form, "enrollment": enrollment, "is_edit": False},
            )

        messages.success(request, "Monthly record saved and engagement prediction updated.")
        return redirect("attendance_app:teacher_dashboard")

    return render(
        request,
        "teacher_record_form.html",
        {"form": form, "enrollment": enrollment, "is_edit": False},
    )


@role_required(TEACHER_ROLE)
def teacher_record_edit(request, record_id):
    record = get_object_or_404(
        MonthlyRecord.objects.select_related("student__user", "subject"),
        pk=record_id,
        subject__teacher=request.user,
    )
    enrollment = get_teacher_enrollment(
        request, record.subject_id, record.student_id
    )
    form = MonthlyRecordForm(request.POST or None, instance=record)

    if request.method == "POST" and form.is_valid():
        updated_record = form.save(commit=False)
        if not set_model_result(form, updated_record):
            return render(
                request,
                "teacher_record_form.html",
                {"form": form, "enrollment": enrollment, "is_edit": True},
            )
        try:
            with transaction.atomic():
                updated_record.save()
        except IntegrityError:
            form.add_error(
                None,
                "A monthly record for this student, subject, and month already exists.",
            )
            return render(
                request,
                "teacher_record_form.html",
                {"form": form, "enrollment": enrollment, "is_edit": True},
            )
        messages.success(request, "Monthly record updated and engagement prediction recalculated.")
        return redirect("attendance_app:teacher_dashboard")

    return render(
        request,
        "teacher_record_form.html",
        {"form": form, "enrollment": enrollment, "is_edit": True},
    )


def set_model_result(form, record):
    """Set prediction fields from the validated features before saving."""
    try:
        label, probabilities = predict_engagement_with_probabilities(
            form.cleaned_data
        )
    except PredictorUnavailableError:
        logger.exception("Unable to load model while saving a teacher monthly record.")
        form.add_error(
            None,
            "The saved engagement model is unavailable. The monthly record was not saved.",
        )
        return False

    record.predicted_engagement = label
    record.confidence_score = max(probabilities.values())
    return True


def dashboard_context(form):
    """Load current dataset and model metrics for the dashboard cards."""
    from django.conf import settings

    dataset_path = settings.BASE_DIR / "dataset" / "student_data.csv"
    metrics_path = settings.BASE_DIR / "ml_model" / "model_metrics.json"
    try:
        dataset = pd.read_csv(dataset_path)
        get_model_bundle()
        with metrics_path.open(encoding="utf-8") as metrics_file:
            metrics = json.load(metrics_file)
    except (OSError, ValueError, ModelUnavailableError) as exc:
        logger.exception("Unable to load attendance dashboard data.")
        return {
            "form": form,
            "dashboard_error": str(exc),
            "total_students": 0,
            "distribution": [],
            "accuracy": None,
        }

    counts = dataset["engagement_level"].value_counts()
    total = int(len(dataset))
    distribution = [
        {
            "label": label,
            "count": int(counts.get(label, 0)),
            "percentage": round((int(counts.get(label, 0)) / total * 100), 1),
        }
        for label in LABEL_ORDER
    ]
    return {
        "form": form,
        "total_students": total,
        "distribution": distribution,
        "accuracy": round(metrics["accuracy"] * 100, 1),
    }


def dashboard(request):
    if request.method == "POST":
        form = StudentEngagementForm(request.POST)
        if form.is_valid():
            try:
                result = predict_engagement(form.cleaned_data)
            except ModelUnavailableError:
                logger.exception("Prediction failed because the trained model is unavailable.")
                messages.error(request, "The trained model could not be loaded. Please train it using the README instructions.")
                return render(request, "dashboard.html", dashboard_context(form))
            request.session["latest_prediction"] = {
                "label": result,
                "description": LABEL_DESCRIPTIONS[result],
                "explanation": make_explanation(form.cleaned_data),
                "student_data": form.cleaned_data,
            }
            return redirect("attendance_app:prediction")
    else:
        form = StudentEngagementForm()

    return render(request, "dashboard.html", dashboard_context(form))


def prediction(request):
    result = request.session.get("latest_prediction")
    if result is None:
        messages.info(request, "Enter a student profile to view a prediction.")
        return redirect("attendance_app:dashboard")
    return render(request, "prediction.html", {"result": result})

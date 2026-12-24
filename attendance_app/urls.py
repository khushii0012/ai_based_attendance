from django.contrib.auth import views as auth_views
from django.urls import path

from . import views

app_name = "attendance_app"

urlpatterns = [
    path("", views.dashboard, name="dashboard"),
    path("prediction/", views.prediction, name="prediction"),
    path(
        "accounts/login/",
        views.RoleBasedLoginView.as_view(),
        name="login",
    ),
    path(
        "accounts/logout/",
        auth_views.LogoutView.as_view(next_page="attendance_app:login"),
        name="logout",
    ),
    path("accounts/register/", views.register_student, name="register"),
    path("accounts/redirect/", views.role_redirect, name="role_redirect"),
    path("student/dashboard/", views.student_dashboard, name="student_dashboard"),
    path(
        "student/subjects/<int:subject_id>/",
        views.student_subject_detail,
        name="student_subject_detail",
    ),
    path("teacher/dashboard/", views.teacher_dashboard, name="teacher_dashboard"),
    path(
        "teacher/subjects/<int:subject_id>/notices/new/",
        views.teacher_notice_create,
        name="teacher_notice_create",
    ),
    path(
        "teacher/subjects/<int:subject_id>/students/<int:student_id>/records/new/",
        views.teacher_record_create,
        name="teacher_record_create",
    ),
    path(
        "teacher/records/<int:record_id>/edit/",
        views.teacher_record_edit,
        name="teacher_record_edit",
    ),
    path(
        "student/notices/<int:notice_id>/read/",
        views.mark_notice_read,
        name="mark_notice_read",
    ),
]

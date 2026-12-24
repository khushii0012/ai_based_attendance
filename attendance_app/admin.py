from django.contrib import admin

from .models import Enrollment, MonthlyRecord, Notice, NoticeRead, StudentProfile, Subject


@admin.register(Subject)
class SubjectAdmin(admin.ModelAdmin):
    list_display = ("name", "code", "teacher")
    search_fields = ("name", "code", "teacher__username")
    list_filter = ("teacher",)


@admin.register(StudentProfile)
class StudentProfileAdmin(admin.ModelAdmin):
    list_display = ("roll_number", "user", "class_name")
    search_fields = ("roll_number", "user__username", "user__first_name", "user__last_name")
    list_filter = ("class_name",)


@admin.register(Enrollment)
class EnrollmentAdmin(admin.ModelAdmin):
    list_display = ("student", "subject")
    search_fields = ("student__roll_number", "subject__name", "subject__code")
    list_filter = ("subject",)


@admin.register(MonthlyRecord)
class MonthlyRecordAdmin(admin.ModelAdmin):
    list_display = (
        "student",
        "subject",
        "month",
        "year",
        "predicted_engagement",
        "confidence_score",
    )
    search_fields = ("student__roll_number", "subject__name", "subject__code")
    list_filter = ("year", "month", "subject", "predicted_engagement")
    readonly_fields = ("created_at",)


@admin.register(Notice)
class NoticeAdmin(admin.ModelAdmin):
    list_display = ("title", "subject", "teacher", "is_assignment", "due_date", "created_at")
    search_fields = ("title", "message", "subject__name", "teacher__username")
    list_filter = ("is_assignment", "subject", "created_at")
    readonly_fields = ("created_at",)


@admin.register(NoticeRead)
class NoticeReadAdmin(admin.ModelAdmin):
    list_display = ("student", "notice", "is_read", "read_at")
    search_fields = ("student__roll_number", "notice__title")
    list_filter = ("is_read", "read_at")
    readonly_fields = ("read_at",)

from datetime import timedelta
from types import SimpleNamespace

import pandas as pd
from django.contrib.auth import get_user_model
from django.contrib.auth.models import Group
from django.core.management import call_command
from django.test import TestCase
from django.urls import reverse
from django.utils import timezone

from attendance_app.models import (
    Enrollment,
    MonthlyRecord,
    Notice,
    NoticeRead,
    StudentProfile,
    Subject,
)
from attendance_app.forms import MonthlyRecordForm
from attendance_app.forms import StudyQuestionForm
from attendance_app.study_assistant import answer_study_question
from ml_model.generate_dataset import generate_dataset
from ml_model.predict_utils import predict_engagement_with_probabilities
from attendance_app.suggestions import get_learning_suggestions


User = get_user_model()


class RoleAuthenticationTests(TestCase):
    def setUp(self):
        self.student_group = Group.objects.get(name="Student")
        self.teacher_group = Group.objects.get(name="Teacher")

    def create_role_user(self, username, group):
        user = User.objects.create_user(username=username, password="SafePassword123!")
        user.groups.add(group)
        return user

    def test_registration_creates_a_student_and_redirects_to_dashboard(self):
        response = self.client.post(
            reverse("attendance_app:register"),
            {
                "username": "newstudent",
                "first_name": "New",
                "last_name": "Student",
                "email": "student@example.com",
                "password1": "SafePassword123!",
                "password2": "SafePassword123!",
                "role": "Teacher",
            },
        )

        self.assertRedirects(response, reverse("attendance_app:student_dashboard"))
        user = User.objects.get(username="newstudent")
        self.assertTrue(user.groups.filter(name="Student").exists())
        self.assertFalse(user.groups.filter(name="Teacher").exists())

    def test_login_redirects_each_role_to_its_dashboard(self):
        self.create_role_user("student", self.student_group)
        self.create_role_user("teacher", self.teacher_group)

        student_response = self.client.post(
            reverse("attendance_app:login"),
            {"username": "student", "password": "SafePassword123!"},
        )
        self.assertRedirects(student_response, reverse("attendance_app:student_dashboard"))

        self.client.logout()
        teacher_response = self.client.post(
            reverse("attendance_app:login"),
            {"username": "teacher", "password": "SafePassword123!"},
        )
        self.assertRedirects(teacher_response, reverse("attendance_app:teacher_dashboard"))

    def test_dashboards_require_the_matching_role(self):
        student_dashboard = reverse("attendance_app:student_dashboard")
        teacher_dashboard = reverse("attendance_app:teacher_dashboard")

        self.assertRedirects(
            self.client.get(student_dashboard),
            f"{reverse('attendance_app:login')}?next={student_dashboard}",
        )
        self.create_role_user("student", self.student_group)
        self.client.login(username="student", password="SafePassword123!")
        self.assertEqual(self.client.get(student_dashboard).status_code, 200)
        self.assertEqual(self.client.get(teacher_dashboard).status_code, 403)

        self.client.logout()
        self.create_role_user("teacher", self.teacher_group)
        self.client.login(username="teacher", password="SafePassword123!")
        self.assertEqual(self.client.get(teacher_dashboard).status_code, 200)
        self.assertEqual(self.client.get(student_dashboard).status_code, 403)

    def test_logout_uses_post_and_returns_to_login(self):
        self.create_role_user("student", self.student_group)
        self.client.login(username="student", password="SafePassword123!")

        response = self.client.post(reverse("attendance_app:logout"))

        self.assertRedirects(response, reverse("attendance_app:login"))
        self.assertNotIn("_auth_user_id", self.client.session)


class DemoDataCommandTests(TestCase):
    def test_seed_command_creates_expected_demo_data_and_is_repeatable(self):
        call_command("seed_demo_data", seed=21, verbosity=0)

        self.assertEqual(Subject.objects.count(), 4)
        self.assertEqual(
            set(Subject.objects.values_list("name", flat=True)),
            {"Maths", "Physics", "Chemistry", "English"},
        )
        self.assertEqual(StudentProfile.objects.count(), 5)
        self.assertEqual(Enrollment.objects.count(), 20)
        self.assertEqual(MonthlyRecord.objects.count(), 60)
        self.assertEqual(Notice.objects.count(), 0)
        self.assertTrue(all(
            0 <= score <= 1
            for score in MonthlyRecord.objects.values_list("confidence_score", flat=True)
        ))

        call_command("seed_demo_data", seed=21, verbosity=0)
        self.assertEqual(Subject.objects.count(), 4)
        self.assertEqual(StudentProfile.objects.count(), 5)
        self.assertEqual(Enrollment.objects.count(), 20)
        self.assertEqual(MonthlyRecord.objects.count(), 60)


class StudentPortalTests(TestCase):
    def setUp(self):
        self.student_group = Group.objects.get(name="Student")
        self.student = User.objects.create_user(
            username="portal_student",
            password="SafePassword123!",
            first_name="Portal",
        )
        self.student.groups.add(self.student_group)
        self.profile = StudentProfile.objects.create(
            user=self.student,
            roll_number="PORTAL001",
            class_name="MCA-1",
        )
        self.teacher = User.objects.create_user(
            username="portal_teacher",
            password="SafePassword123!",
        )
        self.subject = Subject.objects.create(
            name="Portal Maths",
            code="PORTAL-MATH",
            teacher=self.teacher,
        )
        Enrollment.objects.create(student=self.profile, subject=self.subject)
        self.record_data = {
            "attendance_percentage": 88.0,
            "study_hours_per_day": 5.0,
            "assignment_completion": 82.0,
            "quiz_average": 76.0,
            "previous_gpa": 3.2,
            "late_submissions": 2,
            "class_participation": 7.0,
            "lms_logins": 30,
            "predicted_engagement": "Medium",
            "confidence_score": 0.75,
        }
        MonthlyRecord.objects.create(
            student=self.profile,
            subject=self.subject,
            month=1,
            year=2025,
            **self.record_data,
        )
        self.latest_record = MonthlyRecord.objects.create(
            student=self.profile,
            subject=self.subject,
            month=2,
            year=2025,
            **{**self.record_data, "attendance_percentage": 93.0, "quiz_average": 91.0},
        )
        self.client.force_login(self.student)

    def test_student_dashboard_shows_only_enrolled_subjects_and_latest_prediction(self):
        response = self.client.get(reverse("attendance_app:student_dashboard"))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, self.subject.name)
        self.assertEqual(len(response.context["subject_cards"]), 1)
        self.assertEqual(response.context["subject_cards"][0]["record"], self.latest_record)
        self.assertIn(
            response.context["subject_cards"][0]["prediction"],
            {"Low", "Medium", "High"},
        )
        self.assertEqual(len(response.context["subject_cards"][0]["probabilities"]), 3)

    def test_subject_detail_shows_latest_indicators_and_probabilities(self):
        response = self.client.get(
            reverse(
                "attendance_app:student_subject_detail",
                args=[self.subject.id],
            )
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["latest_record"], self.latest_record)
        self.assertContains(response, "93.0%")
        self.assertContains(response, "91.0%")
        self.assertContains(response, "Late submissions")
        self.assertContains(response, "Class participation")
        self.assertContains(response, "LMS logins")
        probabilities = response.context["probabilities"]
        self.assertEqual({item["label"] for item in probabilities}, {"Low", "Medium", "High"})
        self.assertAlmostEqual(sum(item["percentage"] for item in probabilities), 100.0, delta=0.2)
        self.assertEqual(response.context["trend"], "Stable")
        self.assertEqual(
            response.context["chart_data"],
            {
                "labels": ["2025-01", "2025-02"],
                "engagement_scores": [2, 2],
                "quiz_averages": [76.0, 91.0],
            },
        )
        self.assertContains(response, "Your engagement level is stable compared to the previous month.")
        self.assertContains(response, "Learning suggestions")

    def test_subject_detail_reports_improved_and_declined_monthly_trends(self):
        self.latest_record.predicted_engagement = "High"
        self.latest_record.save(update_fields=["predicted_engagement"])
        improved_response = self.client.get(
            reverse("attendance_app:student_subject_detail", args=[self.subject.id])
        )
        self.assertEqual(improved_response.context["trend"], "Improved")
        self.assertContains(improved_response, "Your engagement level improved compared to the previous month.")

        self.latest_record.predicted_engagement = "Low"
        self.latest_record.save(update_fields=["predicted_engagement"])
        declined_response = self.client.get(
            reverse("attendance_app:student_subject_detail", args=[self.subject.id])
        )
        self.assertEqual(declined_response.context["trend"], "Declined")
        self.assertContains(declined_response, "Your engagement level declined compared to the previous month.")

    def test_subject_detail_requires_consecutive_months_for_comparison(self):
        self.latest_record.month = 3
        self.latest_record.save(update_fields=["month"])

        response = self.client.get(
            reverse("attendance_app:student_subject_detail", args=[self.subject.id])
        )

        self.assertIsNone(response.context["trend"])
        self.assertContains(response, "A month-to-month comparison will appear")

    def test_suggestion_engine_returns_supportive_advice_for_each_rule(self):
        record = SimpleNamespace(
            attendance_percentage=70,
            quiz_average=45,
            late_submissions=3,
            lms_logins=9,
        )

        suggestions = get_learning_suggestions(record)

        self.assertEqual(len(suggestions), 4)
        self.assertTrue(any("attendance routine" in suggestion for suggestion in suggestions))
        self.assertTrue(any("revising" in suggestion or "revising" in suggestion.lower() for suggestion in suggestions))
        self.assertTrue(any("on time" in suggestion for suggestion in suggestions))
        self.assertTrue(any("learning portal regularly" in suggestion for suggestion in suggestions))

    def test_suggestion_engine_encourages_positive_habits_when_no_rules_match(self):
        record = SimpleNamespace(
            attendance_percentage=90,
            quiz_average=75,
            late_submissions=1,
            lms_logins=15,
        )

        suggestions = get_learning_suggestions(record)

        self.assertEqual(len(suggestions), 1)
        self.assertIn("Keep up the steady effort", suggestions[0])

    def test_helper_returns_label_and_probability_for_each_class(self):
        features = {
            key: value
            for key, value in self.record_data.items()
            if key not in {"predicted_engagement", "confidence_score"}
        }

        label, probabilities = predict_engagement_with_probabilities(features)

        self.assertIn(label, {"Low", "Medium", "High"})
        self.assertEqual(set(probabilities), {"Low", "Medium", "High"})
        self.assertAlmostEqual(sum(probabilities.values()), 1.0, places=5)

    def test_student_cannot_open_another_students_subject(self):
        other_student = User.objects.create_user(
            username="other_student",
            password="SafePassword123!",
        )
        other_student.groups.add(self.student_group)
        other_profile = StudentProfile.objects.create(
            user=other_student,
            roll_number="PORTAL002",
            class_name="MCA-1",
        )
        other_subject = Subject.objects.create(
            name="Private Physics",
            code="PRIVATE-PHY",
            teacher=self.teacher,
        )
        Enrollment.objects.create(student=other_profile, subject=other_subject)
        MonthlyRecord.objects.create(
            student=other_profile,
            subject=other_subject,
            month=2,
            year=2025,
            **self.record_data,
        )

        response = self.client.get(
            reverse("attendance_app:student_subject_detail", args=[other_subject.id])
        )

        self.assertEqual(response.status_code, 404)

    def test_student_sees_newest_enrolled_subject_notices_and_unread_count(self):
        older_notice = Notice.objects.create(
            subject=self.subject,
            teacher=self.teacher,
            title="Older update",
            message="Older course update.",
        )
        older_notice.created_at = timezone.now() - timedelta(days=2)
        older_notice.save(update_fields=["created_at"])
        newest_notice = Notice.objects.create(
            subject=self.subject,
            teacher=self.teacher,
            title="Quiz assignment",
            message="Complete the quiz.",
            is_assignment=True,
            due_date=timezone.localdate() + timedelta(days=3),
        )
        other_student = User.objects.create_user(username="notices_other_student")
        other_profile = StudentProfile.objects.create(
            user=other_student,
            roll_number="NOTICE002",
            class_name="MCA-1",
        )
        other_subject = Subject.objects.create(
            name="Unrelated course",
            code="UNRELATED",
            teacher=self.teacher,
        )
        Enrollment.objects.create(student=other_profile, subject=other_subject)
        Notice.objects.create(
            subject=other_subject,
            teacher=self.teacher,
            title="Private course update",
            message="Only for the other student.",
        )

        response = self.client.get(reverse("attendance_app:student_dashboard"))

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["unread_notice_count"], 2)
        self.assertEqual(
            [notice.id for notice in response.context["notices"]],
            [newest_notice.id, older_notice.id],
        )
        self.assertContains(response, "Due soon")
        self.assertNotContains(response, "Private course update")

    def test_student_can_mark_only_an_enrolled_subject_notice_as_read(self):
        notice = Notice.objects.create(
            subject=self.subject,
            teacher=self.teacher,
            title="Read me",
            message="Notice for this class.",
        )

        response = self.client.post(
            reverse("attendance_app:mark_notice_read", args=[notice.id])
        )

        self.assertRedirects(
            response,
            reverse("attendance_app:student_subject_detail", args=[self.subject.id]),
        )
        self.assertTrue(
            NoticeRead.objects.filter(student=self.profile, notice=notice, is_read=True).exists()
        )
        dashboard_response = self.client.get(reverse("attendance_app:student_dashboard"))
        self.assertEqual(dashboard_response.context["unread_notice_count"], 0)

    def test_student_cannot_mark_another_students_notice_read(self):
        other_student = User.objects.create_user(username="read_other_student")
        other_profile = StudentProfile.objects.create(
            user=other_student,
            roll_number="READ002",
            class_name="MCA-1",
        )
        other_subject = Subject.objects.create(
            name="Other notice subject",
            code="READ-OTHER",
            teacher=self.teacher,
        )
        Enrollment.objects.create(student=other_profile, subject=other_subject)
        notice = Notice.objects.create(
            subject=other_subject,
            teacher=self.teacher,
            title="Private notice",
            message="Not for this student.",
        )

        response = self.client.post(
            reverse("attendance_app:mark_notice_read", args=[notice.id])
        )

        self.assertEqual(response.status_code, 404)
        self.assertFalse(NoticeRead.objects.filter(notice=notice).exists())


class TeacherPortalTests(TestCase):
    def setUp(self):
        self.teacher_group = Group.objects.get(name="Teacher")
        self.teacher = User.objects.create_user(
            username="class_teacher",
            password="SafePassword123!",
            first_name="Class",
        )
        self.teacher.groups.add(self.teacher_group)
        self.other_teacher = User.objects.create_user(
            username="other_teacher",
            password="SafePassword123!",
        )
        self.student_group = Group.objects.get(name="Student")
        self.student = User.objects.create_user(
            username="class_student",
            password="SafePassword123!",
            first_name="Class Student",
        )
        self.student.groups.add(self.student_group)
        self.profile = StudentProfile.objects.create(
            user=self.student,
            roll_number="CLASS001",
            class_name="MCA-1",
        )
        self.subject = Subject.objects.create(
            name="Teacher Maths",
            code="T-MATH",
            teacher=self.teacher,
        )
        self.other_subject = Subject.objects.create(
            name="Other Physics",
            code="O-PHY",
            teacher=self.other_teacher,
        )
        Enrollment.objects.create(student=self.profile, subject=self.subject)
        Enrollment.objects.create(student=self.profile, subject=self.other_subject)
        self.record_data = {
            "attendance_percentage": 66.0,
            "study_hours_per_day": 2.5,
            "assignment_completion": 54.0,
            "quiz_average": 49.0,
            "previous_gpa": 2.2,
            "late_submissions": 6,
            "class_participation": 3.5,
            "lms_logins": 12,
            "predicted_engagement": "Low",
            "confidence_score": 0.8,
        }
        self.record = MonthlyRecord.objects.create(
            student=self.profile,
            subject=self.subject,
            month=1,
            year=2025,
            **self.record_data,
        )
        self.client.force_login(self.teacher)

    def test_teacher_dashboard_shows_only_owned_subjects_and_low_engagement(self):
        response = self.client.get(reverse("attendance_app:teacher_dashboard"))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, self.subject.name)
        self.assertNotContains(response, self.other_subject.name)
        self.assertContains(response, "Needs Attention")
        self.assertContains(response, "chart.umd.min.js")
        self.assertContains(response, f"engagement-chart-{self.subject.id}")
        self.assertEqual(len(response.context["dashboard_subjects"]), 1)
        subject_data = response.context["dashboard_subjects"][0]
        self.assertEqual(subject_data["needs_attention"][0]["profile"], self.profile)
        self.assertEqual(subject_data["distribution"], {"Low": 1, "Medium": 0, "High": 0})
        self.assertEqual(response.context["chart_data"][0]["distribution"], subject_data["distribution"])

    def test_teacher_can_add_monthly_record_and_prediction_is_saved(self):
        response = self.client.post(
            reverse(
                "attendance_app:teacher_record_create",
                args=[self.subject.id, self.profile.id],
            ),
            {
                "month": "2",
                "year": "2025",
                "attendance_percentage": "94",
                "study_hours_per_day": "6",
                "assignment_completion": "90",
                "quiz_average": "86",
                "previous_gpa": "3.6",
                "late_submissions": "0",
                "class_participation": "8",
                "lms_logins": "42",
            },
        )

        self.assertRedirects(response, reverse("attendance_app:teacher_dashboard"))
        record = MonthlyRecord.objects.get(student=self.profile, subject=self.subject, month=2, year=2025)
        self.assertIn(record.predicted_engagement, {"Low", "Medium", "High"})
        self.assertGreaterEqual(record.confidence_score, 0)
        self.assertLessEqual(record.confidence_score, 1)

    def test_teacher_can_edit_record_and_recalculate_prediction(self):
        response = self.client.post(
            reverse("attendance_app:teacher_record_edit", args=[self.record.id]),
            {
                "month": "1",
                "year": "2025",
                "attendance_percentage": "98",
                "study_hours_per_day": "8",
                "assignment_completion": "98",
                "quiz_average": "96",
                "previous_gpa": "3.9",
                "late_submissions": "0",
                "class_participation": "9",
                "lms_logins": "55",
            },
        )

        self.assertRedirects(response, reverse("attendance_app:teacher_dashboard"))
        self.record.refresh_from_db()
        self.assertEqual(self.record.attendance_percentage, 98)
        self.assertIn(self.record.predicted_engagement, {"Low", "Medium", "High"})
        self.assertGreaterEqual(self.record.confidence_score, 0)

    def test_teacher_cannot_manage_unassigned_subject_records(self):
        create_url = reverse(
            "attendance_app:teacher_record_create",
            args=[self.other_subject.id, self.profile.id],
        )
        other_record = MonthlyRecord.objects.create(
            student=self.profile,
            subject=self.other_subject,
            month=2,
            year=2025,
            **self.record_data,
        )

        self.assertEqual(self.client.get(create_url).status_code, 404)
        self.assertEqual(
            self.client.get(
                reverse("attendance_app:teacher_record_edit", args=[other_record.id])
            ).status_code,
            404,
        )

    def test_invalid_monthly_values_are_rejected(self):
        response = self.client.post(
            reverse(
                "attendance_app:teacher_record_create",
                args=[self.subject.id, self.profile.id],
            ),
            {
                "month": "2",
                "year": "2025",
                "attendance_percentage": "120",
                "study_hours_per_day": "6",
                "assignment_completion": "90",
                "quiz_average": "86",
                "previous_gpa": "3.6",
                "late_submissions": "0",
                "class_participation": "8",
                "lms_logins": "42",
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn("attendance_percentage", response.context["form"].errors)
        self.assertEqual(MonthlyRecord.objects.count(), 1)
        self.assertIn("attendance_percentage", MonthlyRecordForm().fields)

    def test_teacher_can_post_notice_for_owned_subject(self):
        response = self.client.post(
            reverse("attendance_app:teacher_notice_create", args=[self.subject.id]),
            {
                "subject": self.subject.id,
                "title": "Project assignment",
                "message": "Submit the project report.",
                "is_assignment": "on",
                "due_date": (timezone.localdate() + timedelta(days=5)).isoformat(),
            },
        )

        self.assertRedirects(response, reverse("attendance_app:teacher_dashboard"))
        notice = Notice.objects.get(title="Project assignment")
        self.assertEqual(notice.teacher, self.teacher)
        self.assertEqual(notice.subject, self.subject)
        self.assertTrue(notice.is_assignment)

    def test_teacher_cannot_post_to_another_teachers_subject(self):
        response = self.client.get(
            reverse("attendance_app:teacher_notice_create", args=[self.other_subject.id])
        )
        self.assertEqual(response.status_code, 404)

    def test_assignment_requires_due_date(self):
        response = self.client.post(
            reverse("attendance_app:teacher_notice_create", args=[self.subject.id]),
            {
                "subject": self.subject.id,
                "title": "Assignment without date",
                "message": "Please complete.",
                "is_assignment": "on",
                "due_date": "",
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn("due_date", response.context["form"].errors)
        self.assertFalse(Notice.objects.filter(title="Assignment without date").exists())


class DatasetGenerationTests(TestCase):
    def test_dataset_has_reproducible_behavior_based_labels(self):
        first = generate_dataset()
        second = generate_dataset()

        self.assertEqual(len(first), 1_000)
        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(set(first["engagement_level"]), {"Low", "Medium", "High"})
        low_attendance = first.loc[first["engagement_level"] == "Low", "attendance_percentage"].mean()
        high_attendance = first.loc[first["engagement_level"] == "High", "attendance_percentage"].mean()
        self.assertGreater(high_attendance, low_attendance)


class DashboardTests(TestCase):
    def test_dashboard_shows_dataset_metrics_and_form(self):
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Students in dataset")
        self.assertContains(response, "Predict engagement")
        self.assertEqual(response.context["total_students"], 1_000)
        self.assertIsNotNone(response.context["accuracy"])

    def test_valid_profile_returns_a_prediction(self):
        response = self.client.post(
            "/",
            {
                "attendance_percentage": "96",
                "study_hours_per_day": "7.5",
                "assignment_completion": "95",
                "quiz_average": "92",
                "previous_gpa": "3.8",
                "late_submissions": "0",
                "class_participation": "9",
                "lms_logins": "48",
            },
            follow=True,
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Predicted engagement")
        self.assertIn(response.context["result"]["label"], {"Low", "Medium", "High"})

    def test_out_of_range_input_is_rejected(self):
        response = self.client.post(
            "/",
            {
                "attendance_percentage": "120",
                "study_hours_per_day": "7",
                "assignment_completion": "90",
                "quiz_average": "80",
                "previous_gpa": "3",
                "late_submissions": "1",
                "class_participation": "7",
                "lms_logins": "20",
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Ensure this value is less than or equal to 100.")


class StudyAssistantTests(TestCase):
    def setUp(self):
        self.student_group = Group.objects.get(name="Student")
        self.student = User.objects.create_user(
            username="assistant_student",
            password="SafePassword123!",
        )
        self.student.groups.add(self.student_group)
        self.profile = StudentProfile.objects.create(
            user=self.student,
            roll_number="ASSIST001",
            class_name="MCA-1",
        )
        self.teacher = User.objects.create_user(
            username="assistant_teacher",
            password="SafePassword123!",
        )
        self.subject = Subject.objects.create(
            name="Assistant Physics",
            code="ASSIST-PHY",
            teacher=self.teacher,
        )
        Enrollment.objects.create(student=self.profile, subject=self.subject)
        self.record = MonthlyRecord.objects.create(
            student=self.profile,
            subject=self.subject,
            month=1,
            year=2025,
            attendance_percentage=70,
            study_hours_per_day=3,
            assignment_completion=65,
            quiz_average=45,
            previous_gpa=2.5,
            late_submissions=3,
            class_participation=4,
            lms_logins=8,
            predicted_engagement="Low",
            confidence_score=0.8,
        )
        self.client.force_login(self.student)

    def test_assistant_answers_using_only_local_subject_context(self):
        response = self.client.post(
            reverse("attendance_app:student_subject_detail", args=[self.subject.id]),
            {"question": "How can I prepare for my next quiz?"},
        )

        self.assertRedirects(
            response,
            reverse("attendance_app:student_subject_detail", args=[self.subject.id]),
        )
        history = self.client.session[f"study_chat_{self.student.id}_{self.subject.id}"]
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["question"], "How can I prepare for my next quiz?")
        self.assertIn("your latest Assistant Physics record", history[0]["answer"])
        self.assertIn("attendance is 70%", history[0]["answer"])
        self.assertIn("quiz average is 45%", history[0]["answer"])
        self.assertIn("practice questions", history[0]["answer"])
        self.assertIn("not a judgment about you", history[0]["answer"])

    def test_assistant_rejects_empty_and_overlong_questions(self):
        empty_form = StudyQuestionForm(data={"question": "  "})
        long_form = StudyQuestionForm(data={"question": "x" * 501})

        self.assertFalse(empty_form.is_valid())
        self.assertFalse(long_form.is_valid())
        self.assertIn("question", empty_form.errors)
        self.assertIn("question", long_form.errors)

    def test_assistant_gives_general_guidance_without_a_record(self):
        answer = answer_study_question(
            "How do I understand a new topic?",
            subject_name="Physics",
            record=None,
            engagement=None,
            suggestions=[],
        )

        self.assertIn("don't have a monthly record", answer)
        self.assertIn("simple example", answer)
        self.assertIn("not a judgment about you", answer)

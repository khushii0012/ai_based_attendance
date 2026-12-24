from django import forms
from django.contrib.auth import get_user_model
from django.contrib.auth.forms import AuthenticationForm, UserCreationForm

from .models import MonthlyRecord, Notice


User = get_user_model()


class StudentLoginForm(AuthenticationForm):
    """Add Bootstrap classes to Django's built-in login fields."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for field in self.fields.values():
            field.widget.attrs["class"] = "form-control"


class StudentEngagementForm(forms.Form):
    """Validate the numeric student profile before sending it to the model."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for field in self.fields.values():
            field.widget.attrs.setdefault("class", "form-control")

    attendance_percentage = forms.FloatField(
        label="Attendance percentage",
        min_value=0,
        max_value=100,
        help_text="Enter a value from 0 to 100.",
        widget=forms.NumberInput(attrs={"min": "0", "max": "100", "step": "0.1"}),
    )
    study_hours_per_day = forms.FloatField(
        label="Study hours per day",
        min_value=0,
        max_value=24,
        help_text="Average focused study time each day.",
        widget=forms.NumberInput(attrs={"min": "0", "max": "24", "step": "0.1"}),
    )
    assignment_completion = forms.FloatField(
        label="Assignment completion (%)",
        min_value=0,
        max_value=100,
        help_text="Percentage of assignments completed.",
        widget=forms.NumberInput(attrs={"min": "0", "max": "100", "step": "0.1"}),
    )
    quiz_average = forms.FloatField(
        label="Quiz average (%)",
        min_value=0,
        max_value=100,
        widget=forms.NumberInput(attrs={"min": "0", "max": "100", "step": "0.1"}),
    )
    previous_gpa = forms.FloatField(
        label="Previous GPA",
        min_value=0,
        max_value=4,
        help_text="Use a 0.0 to 4.0 GPA scale.",
        widget=forms.NumberInput(attrs={"min": "0", "max": "4", "step": "0.01"}),
    )
    late_submissions = forms.IntegerField(
        label="Late submissions",
        min_value=0,
        max_value=30,
        widget=forms.NumberInput(attrs={"min": "0", "max": "30", "step": "1"}),
    )
    class_participation = forms.FloatField(
        label="Class participation (0-10)",
        min_value=0,
        max_value=10,
        widget=forms.NumberInput(attrs={"min": "0", "max": "10", "step": "0.1"}),
    )
    lms_logins = forms.IntegerField(
        label="LMS logins per month",
        min_value=0,
        max_value=100,
        widget=forms.NumberInput(attrs={"min": "0", "max": "100", "step": "1"}),
    )


class StudentRegistrationForm(UserCreationForm):
    """Create a student account; role membership is assigned by the view."""

    first_name = forms.CharField(max_length=150, required=True)
    last_name = forms.CharField(max_length=150, required=True)
    email = forms.EmailField(required=True)

    class Meta(UserCreationForm.Meta):
        model = User
        fields = ("username", "first_name", "last_name", "email")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for field in self.fields.values():
            field.widget.attrs.setdefault("class", "form-control")


class MonthlyRecordForm(forms.ModelForm):
    """Validate monthly academic indicators entered by a teacher."""

    class Meta:
        model = MonthlyRecord
        fields = [
            "month",
            "year",
            "attendance_percentage",
            "study_hours_per_day",
            "assignment_completion",
            "quiz_average",
            "previous_gpa",
            "late_submissions",
            "class_participation",
            "lms_logins",
        ]
        widgets = {
            "month": forms.NumberInput(attrs={"min": "1", "max": "12", "step": "1"}),
            "year": forms.NumberInput(attrs={"min": "2000", "max": "2100", "step": "1"}),
            "attendance_percentage": forms.NumberInput(attrs={"min": "0", "max": "100", "step": "0.1"}),
            "study_hours_per_day": forms.NumberInput(attrs={"min": "0", "max": "24", "step": "0.1"}),
            "assignment_completion": forms.NumberInput(attrs={"min": "0", "max": "100", "step": "0.1"}),
            "quiz_average": forms.NumberInput(attrs={"min": "0", "max": "100", "step": "0.1"}),
            "previous_gpa": forms.NumberInput(attrs={"min": "0", "max": "4", "step": "0.01"}),
            "late_submissions": forms.NumberInput(attrs={"min": "0", "max": "30", "step": "1"}),
            "class_participation": forms.NumberInput(attrs={"min": "0", "max": "10", "step": "0.1"}),
            "lms_logins": forms.NumberInput(attrs={"min": "0", "max": "100", "step": "1"}),
        }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for field in self.fields.values():
            field.widget.attrs["class"] = "form-control"
        self.fields["month"].help_text = "Calendar month (1–12)."
        self.fields["year"].help_text = "Year for this monthly record."


class NoticeForm(forms.ModelForm):
    """Create a notice only for a subject assigned to the current teacher."""

    class Meta:
        model = Notice
        fields = ["subject", "title", "message", "is_assignment", "due_date"]
        widgets = {
            "message": forms.Textarea(attrs={"rows": 5}),
            "due_date": forms.DateInput(attrs={"type": "date"}),
        }

    def __init__(self, *args, teacher, **kwargs):
        super().__init__(*args, **kwargs)
        self.fields["subject"].queryset = teacher.taught_subjects.order_by("name")
        for field in self.fields.values():
            field.widget.attrs["class"] = "form-control"
        self.fields["is_assignment"].widget.attrs["class"] = "form-check-input"

    def clean(self):
        cleaned_data = super().clean()
        if cleaned_data.get("is_assignment") and not cleaned_data.get("due_date"):
            self.add_error("due_date", "Enter a due date for an assignment.")
        return cleaned_data


class StudyQuestionForm(forms.Form):
    """Validate a student's short study question before local processing."""

    question = forms.CharField(
        max_length=500,
        strip=True,
        widget=forms.Textarea(
            attrs={
                "rows": 3,
                "placeholder": "What would you like help studying?",
            }
        ),
        error_messages={
            "required": "Enter a study question.",
            "max_length": "Keep your question under 500 characters.",
        },
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fields["question"].widget.attrs["class"] = "form-control"

# AI-Based Student Attendance & Engagement Predictor

A beginner-friendly Django dashboard that predicts **Low**, **Medium**, or **High** student engagement using a Random Forest trained on 1,000 reproducible synthetic records. This is an academic demonstration, not a real student evaluation system.

## Architecture

- Django's built-in authentication provides login/logout; public registration creates Student accounts only. The `Student` and `Teacher` groups are created by the app migration, and administrators manage teacher accounts through Django admin.
- Role-protected dashboards live at `/student/dashboard/` and `/teacher/dashboard/`. Login routes each user to the dashboard for their assigned role.
- The student portal lists only the signed-in student's enrolled subjects and shows the latest monthly prediction. Subject details are restricted to that student's enrollments; model output is produced by `ml_model/predict_utils.py` using the existing saved artifact.
- Student subject pages chart monthly engagement levels (Low = 1, Medium = 2, High = 3) alongside quiz averages, report month-over-month engagement changes when consecutive months exist, and show supportive rule-based suggestions from `attendance_app/suggestions.py`. Low LMS activity is defined as fewer than 10 logins in the month.
- The subject-page study assistant uses local rules and only the signed-in student's subject record. Student questions and academic data are not sent to Anthropic or another external AI service. No Anthropic package or API key is required.
- The teacher portal lists only subjects assigned to the signed-in teacher, with latest student engagement, a Low-engagement follow-up list, and a Chart.js distribution. Teachers can add or edit validated monthly records; each saved record gets a fresh prediction from the existing model.
- `ml_model/generate_dataset.py` creates the deterministic synthetic CSV and its behavior-based labels.
- `ml_model/train_model.py` preprocesses the data, performs a stratified 80:20 split, trains/evaluates the Random Forest, and writes the model and metrics.
- `attendance_app/forms.py` validates all eight user-entered values; `services.py` loads the saved model and returns a prediction.
- `attendance_app/views.py` supplies dataset/model statistics and handles the dashboard and prediction pages.
- Django templates and `attendance_app/static/css/style.css` render the responsive dashboard and a CSS-based distribution chart.

The synthetic target is derived from a weighted engagement score based on attendance, study time, assignment completion, quiz results, GPA, submission timing, participation, and LMS activity. It is not a randomly assigned label.

## Requirements

- Python 3.10 or newer
- pip

## Install and run (Windows PowerShell)

From the project directory:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python ml_model\generate_dataset.py
python ml_model\train_model.py
python manage.py migrate
python manage.py runserver
```

Open <http://127.0.0.1:8000/> in a browser. On systems where `py` is not available, use the installed Python executable to create the virtual environment.

After migrations, create an administrator with `python manage.py createsuperuser`. Log in at `/admin/`, create a User account for each teacher, and assign that account to the **Teacher** group. Do not assign users to both role groups. Students can register at `/accounts/register/`; they are assigned the **Student** group automatically.

To create the sample classroom data, run `python manage.py seed_demo_data`. This creates demo accounts with unusable passwords, one teacher, five student profiles, four subjects, enrollments, and 60 monthly records scored by the existing `ml_model/predictor.pkl`. Run it again safely to refresh those seeded records. Use Django admin to set demo account passwords when you want to log in as a seeded user.

Teachers can review assigned classes at `/teacher/dashboard/`. Use **Add record** for an enrolled student without a monthly record, or **Edit record** to update the student's latest record. The saved engagement category and confidence are calculated from the saved model when the form is submitted. The teacher dashboard uses Chart.js from its CDN, so the charts require an internet connection.

Student subject progress charts also use Chart.js from its CDN and require an internet connection. If monthly records are missing for the immediately previous calendar month, the progress page explains that a month-to-month comparison is not yet available.

The dataset, trained model, and evaluation metrics are generated locally. Re-run `generate_dataset.py` followed by `train_model.py` after changing the data-generation logic. The model artifact must be retrained when the feature schema changes.

## Model evaluation

Training prints accuracy, weighted precision, weighted recall, weighted F1-score, and a confusion matrix. Detailed metrics are saved in `ml_model/model_metrics.json`; the saved classifier is `ml_model/predictor.pkl`. Test metrics are calculated on the held-out 20% split.

## Input ranges

| Feature | Accepted range |
|---|---:|
| Attendance percentage | 0–100 |
| Study hours per day | 0–24 |
| Assignment completion | 0–100 |
| Quiz average | 0–100 |
| Previous GPA | 0–4 |
| Late submissions | 0–30 |
| Class participation | 0–10 |
| LMS logins per month | 0–100 |

## Limitations

The model learns patterns from generated data and should not be used to make consequential decisions about real learners. Its accuracy describes a synthetic test split and is not evidence of real-world performance. Use real, consented, appropriately governed data and validate fairness before any real deployment.

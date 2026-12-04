from pathlib import Path
from datetime import datetime
import json

import joblib
import pandas as pd
from flask import Flask, request, render_template


# ---------- File paths and model ----------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_employment_model.pkl"
DATA_PATH = BASE_DIR / "Employment_India_Dataset_cleaned.csv"
METRICS_PATH = BASE_DIR / "model_metrics.json"

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}\n"
        "Place best_employment_model.pkl beside app.py."
    )

model = joblib.load(MODEL_PATH)
app = Flask(__name__)


# ---------- All page HTML is inside this file ----------
PAGE = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{{ title }}</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
  <style>
    body { font-family: Arial, sans-serif; margin: 0; background: #f3f6fb; color: #172033; }
    nav { background: #183b66; padding: 16px 8%; }
    nav a { color: white; text-decoration: none; margin-right: 22px; }
    main { max-width: 1000px; margin: 32px auto; padding: 0 18px; }
    .card { background: white; padding: 24px; margin-bottom: 20px; border-radius: 10px; }
    input, select, button { display: block; width: 100%; padding: 11px; margin: 8px 0 16px; box-sizing: border-box; }
    button { background: #1967d2; color: white; border: 0; border-radius: 5px; cursor: pointer; }
    .result { font-size: 1.2rem; font-weight: bold; color: #176b3a; }
    .error { color: #b00020; }
    table { border-collapse: collapse; width: 100%; }
    th, td { padding: 10px; border-bottom: 1px solid #ddd; text-align: left; }
    canvas { max-height: 360px; margin-bottom: 25px; }
  </style>
</head>
<body>
  <nav>
    <a href="/">Home</a>
    <a href="/predict">Employment Prediction</a>
    <a href="/insights">Workforce Insights</a>
    <a href="/about">About</a>
  </nav>

  <main>
    {% if page == "home" %}
      <div class="card">
        <h1>Employment Status Prediction</h1>
        <p>This project uses machine learning to predict whether an individual is employed or unemployed.</p>
        <h2>Problem statement</h2>
        <p>Employment status may be associated with factors such as education, experience, industry, and location.</p>
        <p><a href="/predict">Open the prediction form</a></p>
      </div>

    {% elif page == "predict" %}
      <div class="card">
        <h1>Employment Prediction</h1>
        <form method="post">
          <label>Age group</label>
          <input name="age_group" placeholder="Example: 25-34" required>

          <label>Education</label>
          <input name="education" placeholder="Example: Graduate" required>

          <label>Industry</label>
          <input name="industry" placeholder="Example: IT" required>

          <label>Location</label>
          <input name="location" placeholder="Example: Kerala" required>

          <label>AI risk</label>
          <input name="ai_risk" placeholder="Enter a category used in your dataset" required>

          <label>Years of experience</label>
          <input type="number" name="experience" min="0" step="0.1" required>

          <label>Monthly salary (INR)</label>
          <input type="number" name="salary" min="0" step="0.01" required>

          <button type="submit">Predict</button>
        </form>

        {% if error %}<p class="error">{{ error }}</p>{% endif %}
        {% if prediction %}
          <p class="result">Prediction: {{ prediction }}</p>
          {% if confidence is not none %}
            <p>Model confidence: {{ confidence }}%</p>
          {% endif %}
        {% endif %}
      </div>

    {% elif page == "insights" %}
      <div class="card">
        <h1>Workforce Insights</h1>
        {% if charts.status_labels %}
          <h2>Employment status distribution</h2>
          <canvas id="statusChart"></canvas>
        {% endif %}

        {% if charts.industry_labels %}
          <h2>Records by industry</h2>
          <canvas id="industryChart"></canvas>
        {% endif %}

        {% if charts.salary_labels %}
          <h2>Average salary by employment status</h2>
          <canvas id="salaryChart"></canvas>
        {% endif %}

        {% if not charts.status_labels %}
          <p>Place the cleaned dataset beside app.py to display workforce charts.</p>
        {% endif %}
      </div>

      <div class="card">
        <h2>Model performance</h2>
        {% if metrics %}
          <table>
            <tr>
              {% for key in metrics[0].keys() %}<th>{{ key }}</th>{% endfor %}
            </tr>
            {% for row in metrics %}
              <tr>{% for value in row.values() %}<td>{{ value }}</td>{% endfor %}</tr>
            {% endfor %}
          </table>
        {% else %}
          <p>Add model_metrics.json beside app.py to display accuracy, precision, recall, F1-score, and ROC-AUC.</p>
        {% endif %}
      </div>

      <script>
        const charts = {{ charts | tojson }};

        if (charts.status_labels.length) {
          new Chart(document.getElementById("statusChart"), {
            type: "bar",
            data: {
              labels: charts.status_labels,
              datasets: [{ label: "Number of records", data: charts.status_values }]
            }
          });
        }

        if (charts.industry_labels.length) {
          new Chart(document.getElementById("industryChart"), {
            type: "bar",
            data: {
              labels: charts.industry_labels,
              datasets: [{ label: "Records by industry", data: charts.industry_values }]
            }
          });
        }

        if (charts.salary_labels.length) {
          new Chart(document.getElementById("salaryChart"), {
            type: "bar",
            data: {
              labels: charts.salary_labels,
              datasets: [{ label: "Mean monthly salary (INR)", data: charts.salary_values }]
            }
          });
        }
      </script>

    {% elif page == "about" %}
      <div class="card">
        <h1>About this project</h1>
        <p><strong>Objective:</strong> demonstrate machine-learning prediction of employment status.</p>
        <p><strong>Dataset:</strong> cleaned Employment India dataset.</p>
        <p><strong>Models compared:</strong> Logistic Regression, Random Forest, and Gradient Boosting.</p>
        <p><strong>Evaluation:</strong> accuracy, precision, recall, F1-score, ROC-AUC, and confusion matrix.</p>
        <p>This is an educational prediction, not a definitive assessment of a person's employment prospects.</p>
      </div>
    {% endif %}
  </main>
</body>
</html>
"""


def show_page(page, title, **values):
    templates = {
        "home": "home.html",
        "predict": "predict.html",
        "insights": "insights.html",
        "about": "about.html",
    }
    return render_template(templates[page], title=title, **values)


def get_charts():
    charts = {
        "status_labels": [],
        "status_values": [],
        "industry_labels": [],
        "industry_values": [],
        "salary_labels": [],
        "salary_values": [],
    }

    if not DATA_PATH.exists():
        return charts

    data = pd.read_csv(DATA_PATH)

    if "Status" not in data.columns:
        return charts

    data["Status"] = data["Status"].astype(str).str.strip().str.title()
    status_counts = data["Status"].value_counts()
    charts["status_labels"] = status_counts.index.tolist()
    charts["status_values"] = status_counts.values.tolist()

    if "Industry" in data.columns:
        industry_counts = (
            data["Industry"].fillna("Unknown").value_counts().head(8)
        )
        charts["industry_labels"] = industry_counts.index.tolist()
        charts["industry_values"] = industry_counts.values.tolist()

    if {"Status", "Monthly Salary (INR)"}.issubset(data.columns):
        data["Monthly Salary (INR)"] = pd.to_numeric(
            data["Monthly Salary (INR)"], errors="coerce"
        )
        salary_means = (
            data.dropna(subset=["Monthly Salary (INR)"])
            .groupby("Status")["Monthly Salary (INR)"]
            .mean()
            .round(0)
        )
        charts["salary_labels"] = salary_means.index.tolist()
        charts["salary_values"] = salary_means.values.tolist()

    return charts


def get_metrics():
    if not METRICS_PATH.exists():
        return []

    with METRICS_PATH.open(encoding="utf-8") as file:
        data = json.load(file)

    # Accept either a list of model metric dictionaries or one dictionary.
    if isinstance(data, dict):
        return [data]
    return data


@app.route("/")
def home():
    return show_page("home", "Home | Employment Predictor")


@app.route("/predict", methods=["GET", "POST"])
def predict():
    prediction = None
    confidence = None
    error = None

    if request.method == "POST":
        try:
            experience = float(request.form["experience"])
            salary = float(request.form["salary"])
            now = datetime.now()

            if experience <= 5:
                experience_band = "0-5"
            elif experience <= 10:
                experience_band = "6-10"
            elif experience <= 20:
                experience_band = "11-20"
            else:
                experience_band = "21+"

            # Include columns used by the training code. Select the exact
            # expected columns from the saved model when available.
            feature_values = {
                "Age Group": request.form["age_group"],
                "Education": request.form["education"],
                "Industry": request.form["industry"],
                "Location": request.form["location"],
                "AI Risk": request.form["ai_risk"],
                "Years of Experience": experience,
                "Monthly Salary (INR)": salary,
                "Recorded Year": now.year,
                "Recorded Month": now.month,
                "Recorded Quarter": (now.month - 1) // 3 + 1,
                "Experience Band": experience_band,
                "Salary per Experience": salary / (experience + 1),
            }

            expected_features = getattr(model, "feature_names_in_", None)
            if expected_features is not None:
                input_data = pd.DataFrame(
                    [{name: feature_values[name] for name in expected_features}]
                )
            else:
                input_data = pd.DataFrame([feature_values])

            predicted_class = model.predict(input_data)[0]

            if str(predicted_class).strip().lower() in ("1", "employed", "true"):
                prediction = "Employed"
            else:
                prediction = "Unemployed"

            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(input_data)[0]
                classes = list(model.classes_) 
                class_index = classes.index(predicted_class)
                confidence = round(float(probabilities[class_index]) * 100, 2)

        except Exception as exc:
            error = (
                "Prediction could not be made. Check that the input categories "
                "and model features match the training data. "
                f"Details: {exc}"
            )

    return show_page(
        "predict",
        "Predict | Employment Predictor",
        prediction=prediction,
        confidence=confidence,
        error=error,
    )


@app.route("/insights")
def insights():
    return show_page(
        "insights",
        "Insights | Employment Predictor",
        charts=get_charts(),
        metrics=get_metrics(),
    )


@app.route("/about")
def about():
    return show_page("about", "About | Employment Predictor")


if __name__ == "__main__":
    app.run(debug=True)
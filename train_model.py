from pathlib import Path
import json

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Employment_India_Dataset_cleaned.csv"
MODEL_PATH = BASE_DIR / "best_employment_model.pkl"
METRICS_PATH = BASE_DIR / "model_metrics.json"

TARGET = "Status"
FEATURES = [
    "Age Group",
    "Education",
    "Industry",
    "Location",
    "AI Risk",
    "Years of Experience",
    "Monthly Salary (INR)",
]

data = pd.read_csv(DATA_PATH)
data[TARGET] = data[TARGET].astype("string").str.strip().str.upper()
data = data[data[TARGET].isin(["EMPLOYED", "UNEMPLOYED"])].copy()
data[TARGET] = data[TARGET].map({"EMPLOYED": 1, "UNEMPLOYED": 0})

X = data[FEATURES]
y = data[TARGET].astype(int)

categorical = [name for name in FEATURES if name not in ("Years of Experience", "Monthly Salary (INR)")]
numeric = ["Years of Experience", "Monthly Salary (INR)"]

preprocessor = ColumnTransformer([
    ("categorical", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ]), categorical),
    ("numeric", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ]), numeric),
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(n_estimators=300, random_state=42, class_weight="balanced")),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
model.fit(X_train, y_train)

predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]
metrics = {
    "Model": "Random Forest",
    "Accuracy": round(accuracy_score(y_test, predictions), 4),
    "Precision": round(precision_score(y_test, predictions, zero_division=0), 4),
    "Recall": round(recall_score(y_test, predictions, zero_division=0), 4),
    "F1-score": round(f1_score(y_test, predictions, zero_division=0), 4),
    "ROC-AUC": round(roc_auc_score(y_test, probabilities), 4),
}

joblib.dump(model, MODEL_PATH)
METRICS_PATH.write_text(json.dumps([metrics], indent=2), encoding="utf-8")
print(json.dumps(metrics, indent=2))

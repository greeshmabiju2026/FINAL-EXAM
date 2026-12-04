# Employment Status Prediction - Flask Application

A four-page Flask application that predicts whether an individual is employed or unemployed using a Random Forest model.

## Pages

- Home: project overview and problem statement
- Employment Prediction: user input form and prediction confidence
- Workforce Insights: dataset charts and model performance metrics
- About: dataset, models, objective, and project disclaimer

## Run locally

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000`.

## Files

- `app.py`: Flask routes and web interface
- `best_employment_model.pkl`: trained prediction model
- `Employment_India_Dataset_cleaned.csv`: dataset used for charts and training
- `model_metrics.json`: model evaluation metrics
- `train_model.py`: script used to retrain the model
- `requirements.txt`: Python dependencies

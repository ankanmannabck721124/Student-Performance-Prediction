# Student Performance Prediction

A Python machine-learning demo that estimates a student's final score from study
habits, attendance, previous exam results, and learning support. It includes a
Streamlit interface, batch CSV predictions, model comparison, and a reproducible
synthetic dataset generator.

> The included data is synthetic and for demonstration only. It is not suitable
> for real educational decisions. Predictions can be inaccurate and should not
> be used to grade, rank, or limit students.

## Features

- Generates example data locally; no external dataset or API is required.
- Compares Ridge Regression, Random Forest, and Gradient Boosting using a held-out
  test set, selecting the model with the lowest mean absolute error.
- Reports MAE, RMSE, and R².
- Predicts one student at a time or accepts a CSV for batch predictions.
- Uses a preprocessing pipeline with scaled numeric inputs and one-hot encoded
  categories.
- Saves individual predictions to MySQL through a PHP REST API and displays
  recent saved predictions in the app.

## Setup (Windows PowerShell)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Train the model

Generate the example dataset and train the candidate models:

```powershell
python train_model.py
```

This writes `data/student_performance.csv`, `models/best_model.joblib`, and
`models/metrics.json`. To change the generated row count:

```powershell
python train_model.py --rows 2000 --seed 10
```

To train from your own CSV, include the feature columns listed below and a
`final_score` column:

```powershell
python train_model.py --data path\to\your_data.csv
```

The app trains on the demo data automatically if no saved model exists.

## PHP and MySQL database

Install and start Docker Desktop, then start the PHP API and MySQL database from
the project folder:

```powershell
docker compose up --build -d
```

The database schema is created automatically. The PHP API is available at
`http://localhost:8000`; check its database connection with:

```powershell
curl.exe http://localhost:8000/health
```

Start Streamlit in another terminal:

```powershell
streamlit run app.py
```

Individual predictions are saved automatically when you click **Predict final
score**. Click **Load recent predictions** to view the history. The API URL can
be overridden with the `STUDENT_API_URL` environment variable. Local development
database passwords can be overridden with `MYSQL_PASSWORD` and
`MYSQL_ROOT_PASSWORD`; change the defaults before using this setup outside a
local development machine.

To stop the API and database, run `docker compose down`. To also permanently
remove the local MySQL data volume, run `docker compose down --volumes`.

## Run the app

```powershell
streamlit run app.py
```

## Run tests

```powershell
python -m pytest
```

## CSV columns

| Column | Type | Expected values |
|---|---|---|
| `hours_studied` | Number | 0–12 hours per day |
| `attendance_percentage` | Number | 60–100 |
| `previous_score` | Number | 35–100 |
| `sleep_hours` | Number | 3.5–10 hours |
| `tutoring_sessions` | Integer | 0–8 sessions per month |
| `parental_education` | Category | `high_school`, `college`, `bachelor`, `graduate` |
| `learning_resources` | Category | `low`, `medium`, `high` |
| `extracurricular_activities` | Category | `no`, `yes` |
| `final_score` | Number | 0–100; training data only |

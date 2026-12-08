"""Data generation, model training, and prediction helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = [
    "hours_studied",
    "attendance_percentage",
    "previous_score",
    "sleep_hours",
    "tutoring_sessions",
]
CATEGORICAL_FEATURES = [
    "parental_education",
    "learning_resources",
    "extracurricular_activities",
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "final_score"

PARENTAL_EDUCATION_LEVELS = ["high_school", "college", "bachelor", "graduate"]
LEARNING_RESOURCE_LEVELS = ["low", "medium", "high"]
EXTRACURRICULAR_LEVELS = ["no", "yes"]


def generate_student_data(rows: int = 1200, random_state: int = 42) -> pd.DataFrame:
    """Create reproducible example records for a self-contained demo."""
    if rows < 20:
        raise ValueError("rows must be at least 20 to train and evaluate a model.")

    rng = np.random.default_rng(random_state)
    hours_studied = rng.uniform(0, 12, rows)
    attendance = rng.uniform(60, 100, rows)
    previous_score = rng.uniform(35, 100, rows)
    sleep_hours = np.clip(rng.normal(7, 1.15, rows), 3.5, 10)
    tutoring_sessions = rng.integers(0, 9, rows)
    parental_education = rng.choice(
        PARENTAL_EDUCATION_LEVELS, rows, p=[0.35, 0.2, 0.3, 0.15]
    )
    learning_resources = rng.choice(
        LEARNING_RESOURCE_LEVELS, rows, p=[0.2, 0.5, 0.3]
    )
    extracurricular = rng.choice(EXTRACURRICULAR_LEVELS, rows, p=[0.55, 0.45])

    education_effect = {
        "high_school": 0.0,
        "college": 1.0,
        "bachelor": 2.0,
        "graduate": 2.5,
    }
    resource_effect = {"low": 0.0, "medium": 1.5, "high": 3.0}
    activity_effect = {"no": 0.0, "yes": 1.0}
    noise = rng.normal(0, 5, rows)

    final_score = (
        47
        + previous_score * 0.23
        + (attendance - 75) * 0.28
        + hours_studied * 1.7
        + tutoring_sessions * 0.8
        + (sleep_hours - 7) * 1.0
        + pd.Series(parental_education).map(education_effect).to_numpy()
        + pd.Series(learning_resources).map(resource_effect).to_numpy()
        + pd.Series(extracurricular).map(activity_effect).to_numpy()
        + noise
    )

    return pd.DataFrame(
        {
            "hours_studied": np.round(hours_studied, 1),
            "attendance_percentage": np.round(attendance, 1),
            "previous_score": np.round(previous_score, 1),
            "sleep_hours": np.round(sleep_hours, 1),
            "tutoring_sessions": tutoring_sessions,
            "parental_education": parental_education,
            "learning_resources": learning_resources,
            "extracurricular_activities": extracurricular,
            TARGET_COLUMN: np.round(np.clip(final_score, 0, 100), 1),
        }
    )


def validate_training_data(data: pd.DataFrame) -> None:
    """Raise a useful error when a training CSV is missing required columns."""
    missing = [column for column in FEATURE_COLUMNS + [TARGET_COLUMN] if column not in data]
    if missing:
        raise ValueError(f"Training data is missing required columns: {', '.join(missing)}")
    if data.empty:
        raise ValueError("Training data must contain at least one row.")
    if data[FEATURE_COLUMNS + [TARGET_COLUMN]].isnull().any().any():
        raise ValueError("Training data contains missing values in required columns.")


def _make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def train_model(
    data: pd.DataFrame,
    output_dir: str | Path,
    random_state: int = 42,
) -> dict[str, Any]:
    """Compare regressors, save the best pipeline and return evaluation metrics."""
    validate_training_data(data)
    if len(data) < 20:
        raise ValueError("Training data must contain at least 20 rows.")

    features = data[FEATURE_COLUMNS]
    target = data[TARGET_COLUMN]
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=random_state
    )

    candidates: dict[str, Any] = {
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=180,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=2,
            random_state=random_state,
        ),
    }
    results: dict[str, dict[str, float]] = {}
    fitted_models: dict[str, Pipeline] = {}

    for name, estimator in candidates.items():
        pipeline = Pipeline(
            steps=[("preprocessor", _make_preprocessor()), ("model", estimator)]
        )
        pipeline.fit(x_train, y_train)
        predictions = pipeline.predict(x_test)
        results[name] = {
            "mae": float(mean_absolute_error(y_test, predictions)),
            "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
            "r2": float(r2_score(y_test, predictions)),
        }
        fitted_models[name] = pipeline

    best_model_name = min(results, key=lambda name: results[name]["mae"])
    report: dict[str, Any] = {
        "best_model": best_model_name,
        "metrics": results[best_model_name],
        "model_comparison": results,
        "training_rows": int(len(data)),
        "test_rows": int(len(y_test)),
    }

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted_models[best_model_name], destination / "best_model.joblib")
    with (destination / "metrics.json").open("w", encoding="utf-8") as metrics_file:
        json.dump(report, metrics_file, indent=2)
    return report


def load_model(model_path: str | Path) -> Pipeline:
    """Load a previously trained scikit-learn pipeline."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Trained model not found: {path}")
    model = joblib.load(path)
    if not isinstance(model, Pipeline):
        raise TypeError(f"Expected a scikit-learn Pipeline in {path}.")
    return model


def predict_scores(model: Pipeline, students: pd.DataFrame) -> np.ndarray:
    """Predict final scores for a data frame of student features."""
    missing = [column for column in FEATURE_COLUMNS if column not in students]
    if missing:
        raise ValueError(f"Student data is missing required columns: {', '.join(missing)}")
    if students.empty:
        raise ValueError("Provide at least one student to predict.")
    predictions = model.predict(students[FEATURE_COLUMNS])
    return np.clip(predictions, 0, 100)

"""Streamlit interface for student score predictions."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from database_client import DatabaseAPIError, fetch_predictions, save_prediction
from student_performance import (
    FEATURE_COLUMNS,
    PARENTAL_EDUCATION_LEVELS,
    EXTRACURRICULAR_LEVELS,
    LEARNING_RESOURCE_LEVELS,
    generate_student_data,
    load_model,
    predict_scores,
    train_model,
)

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best_model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"

st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓")
st.title("🎓 Student Performance Predictor")
st.write(
    "Estimate a student's final score from study habits, attendance, and learning "
    "support. Predictions are estimates, not official grades."
)


@st.cache_resource
def get_model():
    if not MODEL_PATH.exists():
        data = generate_student_data()
        train_model(data, MODEL_PATH.parent)
    return load_model(MODEL_PATH)


@st.cache_data
def get_metrics() -> dict:
    if not METRICS_PATH.exists():
        get_model()
    with METRICS_PATH.open(encoding="utf-8") as metrics_file:
        return json.load(metrics_file)


try:
    model = get_model()
    metrics = get_metrics()
except (FileNotFoundError, ValueError, TypeError, OSError) as exc:
    st.error(f"Could not load or train the prediction model: {exc}")
    st.stop()

with st.sidebar:
    st.header("Student details")
    hours_studied = st.slider("Study hours per day", 0.0, 12.0, 5.0, 0.5)
    attendance = st.slider("Attendance (%)", 60, 100, 85)
    previous_score = st.slider("Previous exam score", 35, 100, 70)
    sleep_hours = st.slider("Sleep per night (hours)", 3.5, 10.0, 7.0, 0.5)
    tutoring_sessions = st.slider("Tutoring sessions per month", 0, 8, 2)
    parental_education = st.selectbox("Parent/guardian education", PARENTAL_EDUCATION_LEVELS)
    learning_resources = st.selectbox("Learning resources", LEARNING_RESOURCE_LEVELS)
    extracurricular = st.selectbox(
        "Extracurricular activities", EXTRACURRICULAR_LEVELS
    )

student = pd.DataFrame(
    [
        {
            "hours_studied": hours_studied,
            "attendance_percentage": attendance,
            "previous_score": previous_score,
            "sleep_hours": sleep_hours,
            "tutoring_sessions": tutoring_sessions,
            "parental_education": parental_education,
            "learning_resources": learning_resources,
            "extracurricular_activities": extracurricular,
        }
    ],
    columns=FEATURE_COLUMNS,
)

if st.button("Predict final score", type="primary"):
    score = float(predict_scores(model, student)[0])
    st.metric("Predicted final score", f"{score:.1f} / 100")
    try:
        saved = save_prediction(student.iloc[0].to_dict(), score, metrics["best_model"])
        st.success(f"Prediction saved to the database (record #{saved['id']}).")
    except DatabaseAPIError as exc:
        st.error(f"The prediction was calculated but could not be saved: {exc}")
    if score >= 80:
        st.success("The model predicts a strong result.")
    elif score >= 60:
        st.info("The model predicts a developing result. Consistent study may help.")
    else:
        st.warning("The model predicts that additional learning support may help.")

st.subheader("Saved prediction history")
if st.button("Load recent predictions"):
    try:
        predictions = fetch_predictions()
        if predictions:
            st.dataframe(pd.DataFrame(predictions), use_container_width=True)
        else:
            st.info("There are no saved predictions yet.")
    except DatabaseAPIError as exc:
        st.error(f"Could not load prediction history: {exc}")

st.divider()
st.subheader("Model performance")
st.caption(
    f"Best model: {metrics['best_model']} | "
    f"Evaluated on {metrics['test_rows']} held-out records"
)
metric_columns = st.columns(3)
metric_columns[0].metric("Mean absolute error", f"{metrics['metrics']['mae']:.2f}")
metric_columns[1].metric("Root mean squared error", f"{metrics['metrics']['rmse']:.2f}")
metric_columns[2].metric("R² score", f"{metrics['metrics']['r2']:.3f}")

with st.expander("Compare candidate models"):
    comparison = pd.DataFrame(metrics["model_comparison"]).T
    st.dataframe(comparison.style.format("{:.3f}"), use_container_width=True)

st.subheader("Batch predictions")
uploaded_file = st.file_uploader(
    "Upload a CSV with the same feature columns as a single-student prediction.",
    type=["csv"],
)
if uploaded_file is not None:
    try:
        batch = pd.read_csv(uploaded_file)
        missing_columns = [column for column in FEATURE_COLUMNS if column not in batch]
        if missing_columns:
            st.error(f"CSV is missing columns: {', '.join(missing_columns)}")
        else:
            results = batch.copy()
            results["predicted_final_score"] = predict_scores(model, batch).round(1)
            st.dataframe(results, use_container_width=True)
            st.download_button(
                "Download predictions",
                results.to_csv(index=False).encode("utf-8"),
                file_name="student_predictions.csv",
                mime="text/csv",
            )
    except (ValueError, pd.errors.ParserError) as exc:
        st.error(f"Could not process the uploaded CSV: {exc}")

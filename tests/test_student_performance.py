import numpy as np
import pandas as pd
import pytest

from student_performance import (
    FEATURE_COLUMNS,
    generate_student_data,
    load_model,
    predict_scores,
    train_model,
)


def test_generated_data_is_reproducible_and_has_expected_columns():
    first = generate_student_data(rows=40, random_state=7)
    second = generate_student_data(rows=40, random_state=7)

    pd.testing.assert_frame_equal(first, second)
    assert first.columns.tolist() == FEATURE_COLUMNS + ["final_score"]
    assert first["final_score"].between(0, 100).all()


def test_generation_rejects_too_few_rows():
    with pytest.raises(ValueError, match="at least 20"):
        generate_student_data(rows=10)


def test_training_saves_model_and_predictions_are_bounded(tmp_path):
    data = generate_student_data(rows=100, random_state=3)
    report = train_model(data, tmp_path, random_state=3)
    model = load_model(tmp_path / "best_model.joblib")
    predictions = predict_scores(model, data[FEATURE_COLUMNS].head(5))

    assert report["training_rows"] == 100
    assert report["test_rows"] == 20
    assert set(report["model_comparison"]) == {
        "Ridge Regression",
        "Random Forest",
        "Gradient Boosting",
    }
    assert len(predictions) == 5
    assert np.all((predictions >= 0) & (predictions <= 100))
    assert (tmp_path / "metrics.json").is_file()


def test_prediction_rejects_missing_features():
    data = generate_student_data(rows=40)

    with pytest.raises(ValueError, match="missing required columns"):
        predict_scores(object(), data[["hours_studied"]])


def test_training_rejects_missing_columns(tmp_path):
    with pytest.raises(ValueError, match="missing required columns"):
        train_model(pd.DataFrame({"hours_studied": [1]}), tmp_path)

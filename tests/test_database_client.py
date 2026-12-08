import pytest
import requests

import database_client
from database_client import DatabaseAPIError, fetch_predictions, save_prediction


class FakeResponse:
    def __init__(self, body):
        self.body = body

    def raise_for_status(self):
        return None

    def json(self):
        return self.body


def test_save_prediction_posts_student_and_model(monkeypatch):
    captured = {}

    def fake_request(method, url, **kwargs):
        captured.update(method=method, url=url, **kwargs)
        return FakeResponse({"id": 12, "predicted_score": 81.5, "model_name": "Ridge"})

    monkeypatch.setattr(database_client.requests, "request", fake_request)
    result = save_prediction({"hours_studied": 5}, 81.5, "Ridge")

    assert result["id"] == 12
    assert captured["method"] == "POST"
    assert captured["url"] == "http://127.0.0.1:8000/predictions"
    assert captured["json"]["student"] == {"hours_studied": 5}
    assert captured["json"]["model_name"] == "Ridge"


def test_fetch_predictions_requests_history(monkeypatch):
    captured = {}

    def fake_request(method, url, **kwargs):
        captured.update(method=method, url=url, **kwargs)
        return FakeResponse({"predictions": [{"id": 1}]})

    monkeypatch.setattr(database_client.requests, "request", fake_request)

    assert fetch_predictions(limit=10) == [{"id": 1}]
    assert captured["method"] == "GET"
    assert captured["params"] == {"limit": 10}


def test_fetch_predictions_rejects_invalid_limit():
    with pytest.raises(ValueError, match="between 1 and 200"):
        fetch_predictions(limit=201)


def test_database_request_reports_unavailable_api(monkeypatch):
    def unavailable(*args, **kwargs):
        raise requests.ConnectionError("connection refused")

    monkeypatch.setattr(database_client.requests, "request", unavailable)

    with pytest.raises(DatabaseAPIError, match="Start it with"):
        fetch_predictions()

"""HTTP client for the project's PHP/MySQL prediction API."""

from __future__ import annotations

import os
from typing import Any

import requests


class DatabaseAPIError(RuntimeError):
    """Raised when the prediction API cannot complete a request."""


def _request(method: str, path: str, **kwargs: Any) -> Any:
    base_url = os.environ.get("STUDENT_API_URL", "http://127.0.0.1:8000").rstrip("/")
    try:
        response = requests.request(
            method,
            f"{base_url}{path}",
            timeout=5,
            **kwargs,
        )
        response.raise_for_status()
        return response.json()
    except requests.RequestException as exc:
        raise DatabaseAPIError(
            f"Student database API is unavailable at {base_url}. "
            "Start it with `docker compose up --build -d` and try again."
        ) from exc
    except ValueError as exc:
        raise DatabaseAPIError("The student database API returned invalid JSON.") from exc


def save_prediction(
    student_features: dict[str, Any],
    predicted_score: float,
    model_name: str,
) -> dict[str, Any]:
    """Persist a single prediction and its input features."""
    result = _request(
        "POST",
        "/predictions",
        json={
            "student": student_features,
            "final_score": predicted_score,
            "model_name": model_name,
        },
    )
    if not isinstance(result, dict) or "id" not in result:
        raise DatabaseAPIError("The student database API returned an invalid save response.")
    return result


def fetch_predictions(limit: int = 50) -> list[dict[str, Any]]:
    """Retrieve the newest saved predictions."""
    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 200:
        raise ValueError("limit must be an integer between 1 and 200.")

    result = _request("GET", "/predictions", params={"limit": limit})
    if not isinstance(result, dict) or not isinstance(result.get("predictions"), list):
        raise DatabaseAPIError("The student database API returned an invalid history response.")
    return result["predictions"]

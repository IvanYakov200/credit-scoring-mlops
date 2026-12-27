from unittest.mock import Mock

import numpy as np
import pytest

from fastapi.testclient import TestClient

from api.app import app
from src.schema import FEATURES


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    
    
def test_ready(client):
    response = client.get("/ready")

    assert response.status_code == 200
    assert response.json()["status"] == "ready"
    assert response.json()["model_loaded"] is True
    
    
def test_model_info(client):
    response = client.get("/model/info")

    assert response.status_code == 200

    data = response.json()

    assert data["model_name"] == "credit_scoring_nn"
    assert data["model_version"] == "1.0.0"
    assert data["model_format"] == "ONNX"

    assert data["feature_count"] == 23
    assert data["features"] == list(FEATURES)

    assert data["threshold"] == 0.5
    assert data["model_sha256"] == "a" * 64

    assert data["providers"] == [
        "CPUExecutionProvider"
    ]
    

@pytest.mark.parametrize(
    "probability, expected_class",
    [
        (0.25, 0),
        (0.50, 1),
        (0.75, 1),
    ]
)
def test_predict(
    client,
    mock_session,
    sample_clients,
    probability,
    expected_class
):
    mock_session.run.return_value = [
        np.array([[probability]], dtype=np.float32)
    ]

    response = client.post(
        "/predict",
        json=sample_clients[0]
    )

    assert response.status_code == 200

    data = response.json()

    assert data["default_probability"] == pytest.approx(
        probability
    )

    assert data["predicted_class"] == expected_class

    assert data["threshold"] == 0.5
    
    
def test_predict_batch(
    client,
    mock_session,
    sample_clients
):
    mock_session.run.return_value = [
        np.array(
            [[0.25], [0.75], [0.50]],
            dtype=np.float32
        )
    ]

    response = client.post(
        "/predict/batch",
        json={"clients": sample_clients}
    )

    assert response.status_code == 200

    predictions = response.json()

    assert len(predictions) == 3

    assert [
        item["predicted_class"]
        for item in predictions
    ] == [0, 1, 1]

    mock_session.run.assert_called_once()

    model_input = mock_session.run.call_args.args[1]["features"]

    assert model_input.shape == (3, 23)
    assert model_input.dtype == np.float32
    

def test_invalid_age(
    client,
    mock_session,
    sample_clients
):
    payload = sample_clients[0].copy()

    payload["AGE"] = -10

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 422

    mock_session.run.assert_not_called()
    
def test_missing_feature(client, sample_clients):
    payload = sample_clients[0].copy()

    del payload["LIMIT_BAL"]

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 422
    
def test_empty_batch(client):
    response = client.post(
        "/predict/batch",
        json={"clients": []}
    )

    assert response.status_code == 422
    
def test_batch_too_large(client, sample_clients):
    payload = {
        "clients": [sample_clients[0]] * 257
    }

    response = client.post(
        "/predict/batch",
        json=payload
    )

    assert response.status_code == 422
    
def test_model_unavailable(
    monkeypatch,
    sample_clients
):
    monkeypatch.setattr(
        "api.app.load_model",
        Mock(
            side_effect=FileNotFoundError(
                "Model not found"
            )
        )
    )

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200

        assert client.get("/ready").status_code == 503

        assert client.get("/model/info").status_code == 503

        response = client.post(
            "/predict",
            json=sample_clients[0]
        )

        assert response.status_code == 503

        response = client.post(
            "/predict/batch",
            json={"clients": sample_clients}
        )

        assert response.status_code == 503
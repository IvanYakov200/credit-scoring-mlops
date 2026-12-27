import hashlib

import pytest

from fastapi.testclient import TestClient

from api.app import app
from src.schema import (
    ONNX_MODEL_PATH,
    MODEL_VERSION_PATH,
)


@pytest.mark.artifacts
def test_real_model_predictions(sample_clients):

    with TestClient(app) as client:

        ready = client.get("/ready")

        assert ready.status_code == 200

        info = client.get("/model/info").json()

        expected_version = MODEL_VERSION_PATH.read_text(
            encoding="utf-8"
        ).strip()

        expected_sha256 = hashlib.sha256(
            ONNX_MODEL_PATH.read_bytes()
        ).hexdigest()

        assert info["model_version"] == expected_version

        assert info["model_sha256"] == expected_sha256

        batch_response = client.post(
            "/predict/batch",
            json={"clients": sample_clients}
        )

        assert batch_response.status_code == 200

        batch_results = batch_response.json()

        assert len(batch_results) == len(sample_clients)

        for sample, batch in zip(
            sample_clients,
            batch_results,
            strict=True
        ):
            response = client.post(
                "/predict",
                json=sample
            )

            assert response.status_code == 200

            single = response.json()

            assert 0 <= single["default_probability"] <= 1

            assert single["default_probability"] == pytest.approx(
                batch["default_probability"],
                abs=1e-5,
                rel=0
            )

            assert (
                single["predicted_class"]
                == batch["predicted_class"]
            )
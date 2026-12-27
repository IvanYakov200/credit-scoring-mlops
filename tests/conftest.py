import json

from unittest.mock import Mock

import pytest

from fastapi.testclient import TestClient

from api.app import app
from src.schema import ROOT


@pytest.fixture
def sample_clients():
    path = ROOT / "examples" / "batch_clients.json"

    with open(path, encoding="utf-8") as file:
        payload = json.load(file)

    return payload["clients"]


@pytest.fixture
def mock_session(monkeypatch):
    session = Mock()

    session.get_providers.return_value = [
        "CPUExecutionProvider"
    ]

    session.get_modelmeta.return_value.custom_metadata_map = {
        "model_name": "credit_scoring_nn",
        "model_version": "1.0.0"
    }

    monkeypatch.setattr(
        "api.app.load_model",
        lambda: (session, "a" * 64)
    )

    return session


@pytest.fixture
def client(mock_session):
    with TestClient(app) as test_client:
        yield test_client
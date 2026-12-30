"""Проверки без запуска Uvicorn, файла ONNX и исходного датасета."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import requests
from streamlit.testing.v1 import AppTest

from frontend import api_client
from frontend.batch import as_csv, score_file
from frontend.clients import read_clients
from src.schema import FEATURES, TARGET

APP = Path(__file__).resolve().parents[1] / "app.py"
CLIENT = json.loads((APP.parents[1] / "examples/client.json").read_text(encoding="utf-8"))
PREDICTION = {"default_probability": 0.6, "predicted_class": 1, "threshold": 0.5}
INFO = {
    "model_name": "demo",
    "model_version": "1.0",
    "model_sha256": "a" * 64,
    "model_format": "ONNX",
    "providers": ["CPUExecutionProvider"],
    "api_version": "0.2.0",
    "threshold": 0.5,
    "features": FEATURES,
}


class CsvTests(unittest.TestCase):
    def test_bom_semicolon_shuffled_features_and_negative_bill(self):
        client = {**CLIENT, "BILL_AMT1": -100}
        csv = pd.DataFrame([client])[FEATURES[::-1]].to_csv(index=False, sep=";")
        frame = read_clients(csv.encode("utf-8-sig"))
        self.assertEqual(list(frame), FEATURES)
        self.assertEqual(frame.to_dict("records"), [client])

    def test_invalid_columns(self):
        for raw in [
            b"",
            b"AGE,AGE\n1,2",
            b"ID,AGE\n1,2",
            b"\xff",
            as_csv(pd.DataFrame([{**CLIENT, "OTHER": 123}])),
        ]:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                read_clients(raw)

    def test_reports_line_and_column_of_invalid_value(self):
        for field, value in [("AGE", 0), ("PAY_0", 9), ("PAY_AMT1", -1), ("SEX", "1.5")]:
            raw = as_csv(pd.DataFrame([CLIENT, {**CLIENT, field: value}]))
            with (
                self.subTest(field=field),
                self.assertRaisesRegex(ValueError, f"Строка 3, {field}"),
            ):
                read_clients(raw)

    @patch("frontend.batch.st.progress")
    @patch("frontend.api_client._request")
    def test_file_bigger_than_api_limit(self, request, progress):
        raw = as_csv(
            pd.DataFrame([dict(CLIENT, ID=i, AGE=i + 1, **{TARGET: 0}) for i in range(257)])
        )
        request.side_effect = [[PREDICTION] * 256, [PREDICTION]]
        report = score_file(read_clients(raw))
        calls = request.call_args_list
        self.assertEqual([call.args[0] for call in calls], ["/predict/batch"] * 2)
        chunks = [call.args[1]["clients"] for call in calls]
        self.assertEqual(list(map(len, chunks)), [256, 1])
        self.assertTrue(all(list(row) == FEATURES for chunk in chunks for row in chunk))
        self.assertEqual(chunks[-1][0]["AGE"], 257)
        self.assertNotIn(TARGET, report)
        self.assertEqual(report["ID"].tolist(), list(range(257)))
        self.assertEqual(report["default_probability"].tolist(), [0.6] * 257)
        progress.return_value.empty.assert_called_once()


class ApiTests(unittest.TestCase):
    @patch("frontend.api_client._request", return_value=[])
    def test_incomplete_response(self, request):
        with self.assertRaises(api_client.ApiError):
            list(api_client.predict_batches([CLIENT]))

    @patch("frontend.api_client._request", return_value={**INFO, "features": FEATURES[::-1]})
    def test_changed_schema(self, request):
        with self.assertRaises(api_client.ApiError):
            api_client.model_info()

    @patch("frontend.api_client.requests.request")
    def test_timeout_and_unavailable_model(self, request):
        request.return_value.status_code = 503
        with self.assertRaisesRegex(api_client.ApiError, "не готова"):
            api_client.model_info()
        request.side_effect = requests.Timeout()
        with self.assertRaisesRegex(api_client.ApiError, "ожидания"):
            api_client.predict(CLIENT)

    @patch("frontend.api_client.requests.request")
    def test_validation_error_in_second_batch(self, request):
        request.return_value.status_code = 422
        request.return_value.json.return_value = {
            "detail": [{"loc": ["body", "clients", 0, "AGE"]}]
        }
        with self.assertRaisesRegex(api_client.ApiError, "257.*AGE"):
            api_client._request("/predict/batch", {"clients": [CLIENT]}, offset=256)


class AppTests(unittest.TestCase):
    @patch("frontend.api_client.model_info", return_value=INFO)
    @patch("frontend.api_client.predict", return_value=PREDICTION)
    def test_edit_hides_previous_result_until_submit(self, predict, info):
        page = AppTest.from_file(str(APP)).run()
        self.assertFalse(page.exception)
        predict.assert_called_once_with(CLIENT)
        page.number_input(key="age_0").set_value(60).run()
        self.assertTrue(any("Ожидает расчёта" in e.body for e in page.get("html")))
        predict.assert_called_once()
        page.button(key="calculate").click().run()
        predict.assert_called_with({**CLIENT, "AGE": 60})
        page.button(key="reset").click().run()
        predict.assert_called_with(CLIENT)
        self.assertFalse(page.exception)

    @patch("frontend.api_client.model_info", side_effect=api_client.ApiError("Сервис недоступен"))
    @patch("frontend.api_client.predict")
    def test_offline(self, predict, info):
        page = AppTest.from_file(str(APP)).run()
        self.assertFalse(page.exception)
        self.assertTrue(page.button(key="calculate").disabled)
        self.assertIn("Сервис недоступен", page.warning[0].value)
        predict.assert_not_called()

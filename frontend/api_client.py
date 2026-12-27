"""Единственное место, где интерфейс обращается к FastAPI."""

import os
from collections.abc import Iterator

import requests

from src.schema import FEATURES

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
BATCH_SIZE = 256


class ApiError(Exception):
    """Сообщение для пользователя без содержимого клиентской анкеты."""


def _request(path: str, payload: dict | None = None, offset: int = 0):
    try:
        response = requests.request(
            "GET" if payload is None else "POST",
            API_URL + path,
            json=payload,
            timeout=(3, 15),
        )
        if response.status_code == 503:
            raise ApiError("API доступен, но модель ещё не готова. Обновите состояние.")
        if response.status_code == 422:
            error = response.json()
            details = error.get("detail") if isinstance(error, dict) else None
            first = details[0] if isinstance(details, list) and details else None
            loc = first.get("loc") if isinstance(first, dict) else None
            if not isinstance(loc, list):
                loc = []
            field = loc[-1] if loc else "данные"
            index = next((v for v in loc if isinstance(v, int)), None)
            prefix = f"Клиент № {offset + index + 1}. " if index is not None else ""
            raise ApiError(f"{prefix}Проверьте поле {field}.")
        if not response.ok:
            raise ApiError(f"API вернул ошибку HTTP {response.status_code}. Попробуйте ещё раз.")
        return response.json()
    except requests.exceptions.Timeout as exc:
        raise ApiError("Время ожидания API истекло. Повторите запрос.") from exc
    except requests.exceptions.JSONDecodeError as exc:
        raise ApiError("Ответ сервера не соответствует формату JSON.") from exc
    except requests.exceptions.RequestException as exc:
        raise ApiError("Нет соединения с API. Проверьте запуск FastAPI и адрес API_URL.") from exc


def check_service(path: str, expected: str) -> bool:
    data = _request(path)
    return isinstance(data, dict) and data.get("status") == expected


def model_info() -> dict:
    info = _request("/model/info")
    expected = {
        "api_version",
        "model_name",
        "model_version",
        "providers",
        "model_sha256",
        "model_format",
        "threshold",
        "features",
    }
    if not isinstance(info, dict) or not expected.issubset(info) or info["features"] != FEATURES:
        raise ApiError("Схема модели на сервере отличается от схемы интерфейса.")
    if not (
        isinstance(info["threshold"], (int, float))
        and 0 <= info["threshold"] <= 1
        and isinstance(info["providers"], list)
        and all(isinstance(p, str) for p in info["providers"])
    ):
        raise ApiError("Некорректное описание модели в ответе API.")
    return info


def _checked(result: dict) -> dict:
    try:
        valid = (
            0 <= result["default_probability"] <= 1
            and 0 <= result["threshold"] <= 1
            and result["predicted_class"] in (0, 1)
        )
    except (TypeError, KeyError):
        valid = False
    if not valid:
        raise ApiError("API вернул некорректный результат расчёта.")
    return {k: result[k] for k in ("default_probability", "predicted_class", "threshold")}


def predict(client: dict) -> dict:
    return _checked(_request("/predict", client))


def predict_batches(clients: list[dict]) -> Iterator[list[dict]]:
    for start in range(0, len(clients), BATCH_SIZE):
        chunk = clients[start : start + BATCH_SIZE]
        results = _request("/predict/batch", {"clients": chunk}, offset=start)
        if not isinstance(results, list) or len(results) != len(chunk):
            raise ApiError("Число предсказаний отличается от числа клиентов в запросе.")
        yield [_checked(result) for result in results]

"""Входные данные интерфейса. Код обучения и веса модели здесь не нужны."""

import csv
from io import StringIO

import pandas as pd

from src.schema import FEATURES, PAYMENTS, STATUS, TARGET

MONTHS = ("Сентябрь", "Август", "Июль", "Июнь", "Май", "Апрель")
SEX = {1: "Мужской", 2: "Женский"}
EDUCATION = {
    0: "Нет данных · 0",
    1: "Магистратура и выше",
    2: "Университет",
    3: "Средняя школа",
    4: "Другое",
    5: "Нет данных · 5",
    6: "Нет данных · 6",
}
MARRIAGE = {0: "Нет данных", 1: "В браке", 2: "Не в браке", 3: "Другое"}
PAY_STATUS = {
    -2: "Нет операций",
    -1: "В срок",
    0: "Без просрочки",
    **{i: f"Задержка {i} мес." for i in range(1, 9)},
}

# Границы повторяют ограничения ClientFeatures в API.
BOUNDS = {
    "LIMIT_BAL": (1, None),
    "AGE": (1, None),
    "SEX": (1, 2),
    "EDUCATION": (0, 6),
    "MARRIAGE": (0, 3),
    **{k: (-2, 8) for k in STATUS},
    **{k: (0, None) for k in PAYMENTS},
}


def read_clients(raw: bytes) -> pd.DataFrame:
    """Проверяем весь файл до первого POST. ID остаётся только в интерфейсе."""
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("Сохраните файл в кодировке UTF-8.") from exc

    header = text.partition("\n")[0]
    reader = csv.reader(
        StringIO(text, newline=""), delimiter=";" if ";" in header else ",", strict=True
    )
    try:
        fields = [name.strip() for name in next(reader, [])]
        if not fields:
            raise ValueError("CSV пуст. Скачайте пример с заголовками.")
        if len(set(fields)) != len(fields):
            raise ValueError("В заголовке повторяются имена столбцов.")
        missing = [k for k in FEATURES if k not in fields]
        extra = set(fields).difference(FEATURES, ["ID", TARGET])
        if missing:
            raise ValueError("Отсутствуют столбцы " + ", ".join(missing))
        if extra:
            raise ValueError("Лишние столбцы " + ", ".join(sorted(extra)))

        rows = []
        for values in reader:
            if not values:
                continue
            line = reader.line_num
            if len(values) != len(fields):
                raise ValueError(f"Строка {line}. Ожидается {len(fields)} столбцов.")
            row = {}
            for name, value in zip(fields, values, strict=True):
                if name == TARGET:
                    continue
                try:
                    if "_" in value:
                        raise ValueError
                    number = int(value.strip())
                except ValueError as exc:
                    raise ValueError(f"Строка {line}, {name}. Укажите целое число.") from exc
                if not -(2**63) <= number < 2**63:
                    raise ValueError(f"Строка {line}, {name}. Слишком большое число.")
                if name in BOUNDS:
                    low, high = BOUNDS[name]
                    if number < low or (high is not None and number > high):
                        rule = f"от {low} до {high}" if high is not None else f"от {low}"
                        raise ValueError(f"Строка {line}, {name}. Допустимы значения {rule}.")
                row[name] = number
            rows.append(row)
    except csv.Error as exc:
        raise ValueError(f"Проверьте разделители и кавычки в строке {reader.line_num}.") from exc

    if not rows:
        raise ValueError("После заголовка нужна хотя бы одна строка данных.")
    columns = (["ID"] if "ID" in fields else []) + FEATURES
    return pd.DataFrame(rows, columns=columns)

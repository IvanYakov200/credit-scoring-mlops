"""Проверка CSV, расчёт по частям и выгрузка в исходном порядке."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from frontend import api_client
from frontend.charts import percent
from frontend.clients import read_clients
from src.schema import FEATURES

SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "batch_clients.json"


def as_csv(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False).encode("utf-8-sig")


def score_file(frame: pd.DataFrame) -> pd.DataFrame:
    progress = st.progress(0, text="Отправляем данные в модель…")
    predictions = []
    try:
        # В запрос не попадают ID и целевая переменная исходного датасета.
        clients = frame[FEATURES].to_dict("records")
        for chunk in api_client.predict_batches(clients):
            predictions.extend(chunk)
            progress.progress(
                len(predictions) / len(frame), text=f"Обработано {len(predictions)} из {len(frame)}"
            )
        return pd.concat([frame, pd.DataFrame(predictions)], axis=1)
    finally:
        progress.empty()


def show_results(report: pd.DataFrame):
    count, positives, average = st.columns(3)
    count.metric("Клиентов", str(len(report)))
    positives.metric("Класс 1", str(report["predicted_class"].sum()))
    average.metric("Средняя вероятность", percent(report["default_probability"].mean()))

    columns = ["default_probability", "predicted_class", "threshold"]
    if "ID" in report:
        columns.insert(0, "ID")
    preview = report[columns].copy()
    if "ID" not in report:
        preview.insert(0, "№", range(1, len(report) + 1))
    st.dataframe(
        preview,
        hide_index=True,
        width="stretch",
        height="auto",
        column_config={
            "default_probability": st.column_config.ProgressColumn(
                "Вероятность дефолта",
                min_value=0,
                max_value=1,
                format="percent",
            ),
            "predicted_class": "Класс",
            "threshold": st.column_config.NumberColumn("Порог", format="percent"),
        },
    )
    st.download_button(
        "Скачать результаты",
        as_csv(report),
        "predictions.csv",
        mime="text/csv",
        icon=":material/download:",
        on_click="ignore",
        type="primary",
    )


def render(info: dict | None):
    with st.container(key="batch", border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.html('<div class="section-title">Пакетный расчёт</div>')
            sample = json.loads(SAMPLE.read_text(encoding="utf-8"))
            st.download_button(
                "Скачать пример CSV",
                as_csv(pd.DataFrame(sample["clients"])[FEATURES]),
                "clients.csv",
                mime="text/csv",
                icon=":material/download:",
                on_click="ignore",
            )
        st.write(
            "По одному клиенту на строку. Нужны все 23 признака. "
            "Столбец ID можно оставить, а столбец с фактом дефолта будет пропущен."
        )
        upload = st.file_uploader(
            "Файл клиентов в CSV",
            type=["csv"],
            max_upload_size=10,
            key="upload",
            label_visibility="collapsed",
        )
        st.caption("CSV до 10 МБ в кодировке UTF-8. Разделитель — запятая или точка с запятой.")
        if not upload:
            st.session_state.pop("batch_result", None)
            return
        key = (upload.file_id, info and info["model_sha256"], info and info["threshold"])
        saved = st.session_state.get("batch_result")
        if saved and saved[0] != key:
            st.session_state.pop("batch_result")
            saved = None
        try:
            frame = read_clients(upload.getvalue())
        except ValueError as exc:
            st.error(str(exc))
            return

        with st.expander(f"Проверено строк — {len(frame)}", expanded=not saved):
            st.dataframe(frame.head(5), hide_index=True, width="stretch")
        if st.button(
            "Рассчитать для всех", icon=":material/play_arrow:", type="primary", disabled=not info
        ):
            st.session_state.pop("batch_result", None)
            try:
                saved = (key, score_file(frame))
                st.session_state.batch_result = saved
            except api_client.ApiError as exc:
                st.error(str(exc))
                return
        if saved:
            show_results(saved[1])

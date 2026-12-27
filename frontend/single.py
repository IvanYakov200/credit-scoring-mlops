"""Анкета клиента и результат последнего расчёта в текущей сессии."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from frontend import api_client
from frontend.charts import gauge, history_chart
from frontend.clients import EDUCATION, MARRIAGE, MONTHS, PAY_STATUS, SEX
from src.schema import BILLS, FEATURES, PAYMENTS, STATUS

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
DEMO = json.loads((EXAMPLES / "client.json").read_text(encoding="utf-8"))


def reset():
    # Новые ключи сбрасывают в том числе правки в таблице.
    st.session_state.revision += 1
    st.session_state.pop("last_prediction", None)


def profile(revision: int) -> dict:
    def choice(label, field, options):
        return st.selectbox(
            label,
            list(options),
            index=list(options).index(DEMO[field]),
            format_func=options.get,
            key=f"{field}_{revision}",
        )

    limit, age, sex = st.columns([1.3, 0.9, 1.1])
    with limit:
        credit_limit = st.number_input(
            "Лимит, NT$",
            min_value=1,
            value=DEMO["LIMIT_BAL"],
            step=10000,
            key=f"limit_{revision}",
        )
    with age:
        years = st.number_input(
            "Возраст",
            min_value=1,
            value=DEMO["AGE"],
            step=1,
            key=f"age_{revision}",
        )
    with sex:
        gender = choice("Пол", "SEX", SEX)
    education, marriage = st.columns(2)
    with education:
        study = choice("Образование", "EDUCATION", EDUCATION)
    with marriage:
        family = choice("Семейное положение", "MARRIAGE", MARRIAGE)

    return {
        "LIMIT_BAL": credit_limit,
        "SEX": gender,
        "EDUCATION": study,
        "MARRIAGE": family,
        "AGE": years,
    }


def history(revision: int) -> dict | None:
    st.html(
        '<div class="history-heading">История платежей</div>'
        '<div class="scroll-hint">Прокрути таблицу вправо, чтобы изменить суммы.</div>'
    )
    data = pd.DataFrame(
        {
            "Месяц": MONTHS,
            "Статус": [DEMO[k] for k in STATUS],
            "Счёт, NT$": [DEMO[k] for k in BILLS],
            "Платёж, NT$": [DEMO[k] for k in PAYMENTS],
        }
    )
    edited = st.data_editor(
        data,
        key=f"history_{revision}",
        hide_index=True,
        width="stretch",
        disabled=["Месяц"],
        row_height=36,
        column_config={
            "Месяц": st.column_config.TextColumn(width=105),
            "Статус": st.column_config.SelectboxColumn(
                options=list(PAY_STATUS),
                format_func=PAY_STATUS.get,
                required=True,
                width=160,
            ),
            "Счёт, NT$": st.column_config.NumberColumn(
                format="localized",
                step=1,
                required=True,
            ),
            "Платёж, NT$": st.column_config.NumberColumn(
                format="localized",
                step=1,
                min_value=0,
                required=True,
            ),
        },
    )
    if edited.isna().any().any():
        st.warning("Заполните все ячейки истории платежей.")
        return None

    fields = {}
    for column, keys in [("Статус", STATUS), ("Счёт, NT$", BILLS), ("Платёж, NT$", PAYMENTS)]:
        fields.update(zip(keys, map(int, edited[column]), strict=True))
    return fields


def render(info: dict | None):
    st.session_state.setdefault("revision", 0)
    revision = st.session_state.revision
    form, result = st.columns([1.65, 1], gap="medium")
    with form, st.container(key="profile", border=True):
        with st.container(horizontal=True, vertical_alignment="center", wrap=False):
            st.html('<div class="section-title">Данные клиента</div>')
            st.button(
                "Сбросить",
                icon=":material/restart_alt:",
                type="tertiary",
                on_click=reset,
                key="reset",
                help="Вернуть данные из примера",
            )
        person = profile(revision)
        records = history(revision)
        calculate = st.button(
            "Рассчитать вероятность",
            icon=":material/calculate:",
            key="calculate",
            type="primary",
            width="stretch",
            disabled=not info or not records,
        )

    with result:
        if not records:
            return
        client = {**person, **records}
        if info:
            version = (info["model_sha256"], info["threshold"])
            last = st.session_state.get("last_prediction")
            # При первом открытии показываем ответ API для примера.
            if calculate or (last is None and client == DEMO):
                try:
                    prediction = api_client.predict({k: client[k] for k in FEATURES})
                    last = (version, client, prediction)
                except api_client.ApiError as exc:
                    last = None
                    st.error(str(exc))
                st.session_state.last_prediction = last
            matches = last and last[:2] == (version, client)
            st.html(gauge(last[2] if matches else None, info["threshold"]))
        else:
            st.info("Расчёт станет доступен после подключения модели.")
        st.html(history_chart(client))

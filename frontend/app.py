"""Веб-интерфейс сервиса кредитного скоринга."""

from html import escape
from pathlib import Path

import streamlit as st

from frontend import api_client, batch, single
from frontend.charts import svg_image

LOGO = """<svg width="42" height="42" viewBox="0 0 42 42" aria-hidden="true">
  <rect width="42" height="42" rx="12" fill="#255BE0"/>
  <rect x="10" y="23" width="5.6" height="9" rx="1.6" fill="#9FC3FF"/>
  <rect x="18.2" y="17" width="5.6" height="15" rx="1.6" fill="#C5DCFF"/>
  <rect x="26.4" y="10" width="5.6" height="22" rx="1.6" fill="white"/>
</svg>"""


def header(info: dict | None):
    if info:
        version = escape(str(info["model_version"]))
        badge = f'<div class="state">Модель v{version}</div>'
    else:
        badge = '<div class="state offline">Нет модели</div>'
    with st.container(horizontal=True, vertical_alignment="center", wrap=False, key="topbar"):
        st.html(f"""
            <div class="top">
              {svg_image(LOGO, "", 42)}
              <h1>Кредитный скоринг</h1>
              {badge}
            </div>
        """)
        st.button("", icon=":material/refresh:", key="refresh", help="Обновить состояние API")


def model_details(info: dict | None):
    with st.container(key="model", border=True):
        st.html('<div class="section-title">Сведения о модели</div>')
        if info:
            name, version, threshold = st.columns(3)
            name.metric("Модель", info["model_name"])
            version.metric("Версия модели", info["model_version"])
            threshold.metric("Порог класса 1", f"{info['threshold']:.0%}")
            st.write(f"**Формат**  ·  {info['model_format']}  ·  {', '.join(info['providers'])}")
            st.caption("Контрольная сумма файла модели · SHA-256")
            st.code(info["model_sha256"], language=None)
            with st.expander(f"Входные признаки · {len(info['features'])}"):
                st.code(", ".join(info["features"]), language=None, wrap_lines=True)
        st.divider()
        st.html('<div class="section-title">Состояние сервиса</div>')
        if info:
            st.write(f"FastAPI  ·  версия API {info['api_version']}")
        if st.button("Проверить сервис", icon=":material/monitor_heart:"):
            for path, state in [("/health", "ok"), ("/ready", "ready")]:
                try:
                    if api_client.check_service(path, state):
                        st.success(f"{path}  ·  {state}")
                    else:
                        st.warning(f"{path}  ·  Неожиданный ответ API")
                except api_client.ApiError as exc:
                    st.error(f"{path}  ·  {exc}")


def main():
    st.set_page_config(
        page_title="Кредитный скоринг", page_icon=":material/analytics:", layout="wide"
    )
    st.html(Path(__file__).with_name("style.css"))
    try:
        info = api_client.model_info()
        header(info)
    except api_client.ApiError as exc:
        info = None
        header(info)
        st.warning(str(exc))

    client_tab, batch_tab, model_tab = st.tabs(
        [
            ":material/person: Один клиент",
            ":material/table_view: Пакетный расчёт",
            ":material/info: О модели",
        ]
    )
    with client_tab:
        single.render(info)
    with batch_tab:
        batch.render(info)
    with model_tab:
        model_details(info)
    st.html('<div class="footnote">Учебный проект · Данные UCI Credit Card</div>')


if __name__ == "__main__":
    main()

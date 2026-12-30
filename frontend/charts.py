"""Небольшие SVG-графики. Для графиков используем проверенные числовые данные."""

from base64 import b64encode
from math import ceil, cos, log10, pi, sin

from frontend.clients import MONTHS
from src.schema import BILLS, PAYMENTS


def svg_image(svg: str, alt: str, width: int | None = None) -> str:
    """Streamlit поддерживает SVG как картинку внутри st.html."""
    svg = svg.replace(
        "<svg ", '<svg xmlns="http://www.w3.org/2000/svg" font-family="Arial, sans-serif" ', 1
    )
    data = b64encode(svg.encode("utf-8")).decode("ascii")
    size = f' width="{width}" height="{width}"' if width else ""
    return f'<img src="data:image/svg+xml;base64,{data}" alt="{alt}"{size}>'


def percent(value: float) -> str:
    return f"{100 * value:.1f}".replace(".", ",") + "%"


def _point(t: float, radius: int) -> tuple[float, float]:
    return 160 - radius * cos(pi * t), 144 - radius * sin(pi * t)


def gauge(result: dict | None, threshold: float) -> str:
    """Длина дуги показывает вероятность, белая отметка задаёт порог."""
    value = result["default_probability"] if result else 0
    positive = result and result["predicted_class"] == 1
    color = "#ffb979" if positive else "#57e4c5"
    number = percent(value) if result else "—"
    status = "Порог достигнут" if positive else "Ниже порога"
    label = f"Класс {result['predicted_class']} · {status}" if result else "Ожидает расчёта"
    ticks = []
    for i in range(41):
        x1, y1 = _point(i / 40, 100 if i % 5 == 0 else 105)
        x2, y2 = _point(i / 40, 109)
        ticks.append(f'<path d="M{x1:.2f} {y1:.2f} L{x2:.2f} {y2:.2f}"/>')
    x, y = _point(value, 124)
    a, b = _point(threshold, 111)
    c, d = _point(threshold, 139)
    arc = "M36 144 A124 124 0 0 1 284 144"
    marker = ""
    if result:
        marker = f"""
        <path d="{arc}" stroke="{color}" stroke-width="14" fill="none"
              stroke-dasharray="{pi * 124 * value} 500" stroke-linecap="round"/>
        <circle cx="{x}" cy="{y}" r="8" fill="#172c49" stroke="{color}" stroke-width="4"/>
        <circle cx="{x}" cy="{y}" r="3.7" fill="white"/>"""
    svg = f"""
      <svg viewBox="0 0 320 180" role="img" aria-label="Вероятность дефолта {number}">
        <path d="{arc}" stroke="#39506d" stroke-width="14" stroke-linecap="round" fill="none"/>
        <g stroke="#8296ac" stroke-width="1">{"".join(ticks)}</g>
        <path d="M{a} {b} L{c} {d}" stroke="#fff" stroke-width="2.5"/>
        {marker}
        <g font-size="12" text-anchor="middle" fill="#ccdaea">
          <text x="36" y="171">0%</text>
          <text x="284" y="171">100%</text>
        </g>
        <text x="160" y="135" fill="white" text-anchor="middle" font-weight="650"
              font-size="46" letter-spacing="-2">{number}</text>
      </svg>"""
    return f"""
    <section class="risk">
      <div class="risk-title">Вероятность дефолта</div>
      <div class="period">Прогноз на следующий месяц</div>
      {svg_image(svg, f"Вероятность дефолта {number}")}
      <div class="outcome" style="color:{color}">{label}</div>
      <div class="threshold"><span>Порог модели</span><strong>{threshold:.0%}</strong></div>
    </section>
    """


def history_chart(client: dict) -> str:
    """Группируем суммы по месяцам от старого к новому, учитывая отрицательный счёт."""
    history = list(zip(MONTHS, BILLS, PAYMENTS, strict=True))[::-1]
    amounts = [client[k] for k in (*BILLS, *PAYMENTS)]
    low, high = min(0, *amounts), max(1, *amounts)
    scale = 10 ** max(0, ceil(log10(high - low)) - 1)
    high = ceil(high / scale) * scale
    low = -ceil(-low / scale) * scale

    def ypos(value):
        return 121 - (value - low) / (high - low) * 109

    lines = []
    for tick in (high, (high + low) / 2, low):
        y = ypos(tick)
        tick_label = f"{tick / 1000:g}к" if abs(tick) >= 1000 else f"{tick:g}"
        lines.append(
            f'<text x="39" y="{y + 4}" text-anchor="end">{tick_label}</text>'
            f'<path d="M47 {y} H356" stroke="#e1e7f0" stroke-dasharray="3 3"/>'
        )
    lines.append(f'<path d="M47 {ypos(0)} H356" stroke="#cdd7e3"/>')
    for i, (month, bill, pay) in enumerate(history):
        x = 72 + 52 * i
        lines.append(f'<text x="{x}" y="143" text-anchor="middle">{month[:3]}</text>')
        for key, offset, color in [(bill, -14, "#396beb"), (pay, 1, "#19b79a")]:
            value = client[key]
            height = abs(ypos(0) - ypos(value))
            y = min(ypos(0), ypos(value))
            lines.append(
                f'<rect x="{x + offset}" y="{y}" width="13" height="{height}" '
                f'rx="2.5" fill="{color}"><title>{month} · {value} NT$</title></rect>'
            )
    svg = f"""
      <svg viewBox="0 0 360 152" role="img" aria-label="Счета и платежи за шесть месяцев">
        <g font-size="12" fill="#61728b">{"".join(lines)}</g>
      </svg>"""
    return f"""
    <section class="chart">
      <div class="chart-title">Динамика за полгода</div>
      <div class="legend"><span>Счета</span><span>Платежи</span><small>NT$</small></div>
      {svg_image(svg, "Счета и платежи за шесть месяцев")}
    </section>"""

"""Riyad Bank Virtual IR Assistant - Streamlit UI."""
from pathlib import Path
from html import escape
import io
import re
import time

import altair as alt
import pandas as pd
import streamlit as st

from src import agents, llm

APP_DIR = Path(__file__).parent
DATA_PATH = APP_DIR / "data" / "financials.csv"

st.set_page_config(
    page_title="Riyad Bank IR Assistant",
    page_icon="bank",
    layout="wide",
)


@st.cache_data
def _load_financials() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df["display_value"] = df.apply(
        lambda row: row["value"] / 1_000_000 if row["unit"] == "SAR_000" else row["value"],
        axis=1,
    )
    df["display_unit"] = df["unit"].replace({"SAR_000": "SAR billions", "percent": "%"})
    return df


def _financial_row(df: pd.DataFrame, metric: str, period: str):
    row = df[(df["metric"] == metric) & (df["period"] == period)]
    if row.empty:
        return None
    return row.iloc[0]


def _format_metric(row) -> str:
    if row is None:
        return "-"
    if row["unit"] == "SAR_000":
        return f"SAR {row['value'] / 1_000_000:.2f}bn"
    if row["unit"] == "percent":
        return f"{row['value']:.2f}%"
    if row["unit"] == "SAR":
        return f"SAR {row['value']:.2f}"
    return f"{row['value']:,.0f}"


def _display_value(row) -> float:
    if row is None:
        return 0.0
    if row["unit"] == "SAR_000":
        return round(row["value"] / 1_000_000, 3)
    return round(row["value"], 3)


def _friendly_metric_name(metric: str) -> str:
    names = {
        "net_income": "Net Income / Profit",
        "net_special_commission_income": "Net Special Commission Income",
        "total_operating_income": "Total Operating Income",
        "impairment_charge_credit_losses": "Impairment Charge",
        "loans_and_advances_net": "Loans and Advances",
        "customer_deposits": "Customer Deposits",
        "total_assets": "Total Assets",
        "roe": "Return on Equity",
        "nim": "Net Interest Margin",
        "npl_ratio": "NPL Ratio",
        "cost_to_income_ratio": "Cost-to-Income Ratio",
        "total_car": "Capital Adequacy Ratio",
    }
    return names.get(metric, metric.replace("_", " ").title())


def _composition_arc(df: pd.DataFrame, title: str, inner_radius: int = 68):
    chart = (
        alt.Chart(df)
        .mark_arc(innerRadius=inner_radius, outerRadius=116, stroke="white", strokeWidth=2)
        .encode(
            theta=alt.Theta("value:Q", stack=True),
            color=alt.Color(
                "segment:N",
                legend=alt.Legend(title=None, orient="right", labelLimit=190),
                scale=alt.Scale(range=["#176B87", "#64CCC5", "#C3EDC0", "#FFD166", "#F4A261"]),
            ),
            tooltip=[
                alt.Tooltip("segment:N", title="Segment"),
                alt.Tooltip("value:Q", title="SAR billions", format=",.2f"),
                alt.Tooltip("citation:N", title="Source"),
            ],
        )
    )
    st.altair_chart(chart.properties(title=title, height=330), use_container_width=True)


def _period_order(period: str) -> int:
    text = str(period)
    year = int(text[-4:]) if text[-4:].isdigit() else 0
    if text.startswith("FY"):
        return year * 10 + 5
    if "Q" in text and text[0].isdigit():
        return year * 10 + int(text[0])
    return year * 10


def _chart_df(chart: dict) -> pd.DataFrame:
    df = pd.DataFrame(chart.get("data", []))
    if df.empty:
        return df
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df["highlight"] = df["period"] == chart.get("highlight")
    df["row_order"] = range(len(df))
    df["period_order"] = df["period"].map(_period_order)
    df = df.sort_values(["period_order", "row_order"])
    return df


def _render_chart(chart: dict):
    df = _chart_df(chart)
    if df.empty:
        return

    title = chart.get("title", "Chart")
    unit = chart.get("unit", "value")
    preferred = st.session_state.get("visual_style", "Auto")
    chart_type = chart.get("type", "bar")
    if preferred != "Auto":
        chart_type = preferred.lower()

    st.markdown(f"**{title}**")
    if chart_type in {"donut", "pie"}:
        base = alt.Chart(df).encode(
            theta=alt.Theta("value:Q", stack=True),
            color=alt.Color(
                "period:N",
                legend=alt.Legend(title=None, orient="right", labelLimit=190),
                scale=alt.Scale(range=["#176B87", "#64CCC5", "#C3EDC0", "#FFD166", "#A7C7E7", "#F4A261", "#8D99AE"]),
            ),
            tooltip=[
                alt.Tooltip("period:N", title="Segment"),
                alt.Tooltip("value:Q", title=unit),
            ],
        )
        inner = 62 if chart_type == "donut" else 0
        pie = base.mark_arc(innerRadius=inner, outerRadius=112, stroke="white", strokeWidth=2)
        st.altair_chart(pie.properties(height=320), use_container_width=True)
        return

    color = alt.condition(
        alt.datum.highlight,
        alt.value("#176B87"),
        alt.value("#64CCC5"),
    )
    tooltip = [
        alt.Tooltip("period:N", title="Period"),
        alt.Tooltip("value:Q", title=unit, format=",.2f"),
        alt.Tooltip("citation:N", title="Citation"),
    ]

    if chart_type == "line":
        line = (
            alt.Chart(df)
            .mark_line(point=True, strokeWidth=3, color="#176B87")
            .encode(
                x=alt.X("period:N", title=None, sort=list(df["period"])),
                y=alt.Y("value:Q", title=unit),
                tooltip=tooltip,
            )
        )
        st.altair_chart(line.properties(height=285), use_container_width=True)
    else:
        bars = (
            alt.Chart(df)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("period:N", title=None, sort=list(df["period"])),
                y=alt.Y("value:Q", title=unit),
                color=color,
                tooltip=tooltip,
            )
        )
        text = bars.mark_text(dy=-8, color="#1f2937").encode(text=alt.Text("value:Q", format=",.2f"))
        st.altair_chart((bars + text).properties(height=285), use_container_width=True)


def _render_kpi_card(col, label: str, row, accent: str):
    value = _format_metric(row)
    source = ""
    if row is not None:
        source = f"{row['source_page']} | {row['period']}"
    col.markdown(
        f"""
        <div class="kpi-card" style="border-top-color:{accent};">
            <div class="kpi-label">{escape(label)}</div>
            <div class="kpi-value">{escape(value)}</div>
            <div class="kpi-source">{escape(source)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _collect_charts(details: dict) -> list[dict]:
    charts = []
    if details.get("quant", {}).get("chart"):
        charts.append(details["quant"]["chart"])
    if details.get("qual", {}).get("chart"):
        charts.append(details["qual"]["chart"])
    return charts


def _render_visuals(details: dict):
    charts = _collect_charts(details)
    if not charts or not st.session_state.show_visuals:
        return
    if len(charts) == 1:
        _render_chart(charts[0])
        return
    tabs = st.tabs([chart.get("title", f"Chart {i + 1}") for i, chart in enumerate(charts)])
    for tab, chart in zip(tabs, charts):
        with tab:
            _render_chart(chart)


def _evidence_bullets(text: str, max_items: int = 5) -> list[str]:
    cleaned = re.sub(r"\s+", " ", str(text)).strip()
    if not cleaned:
        return []

    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])|;\s+(?=[A-Z0-9])", cleaned)
    bullets = []
    for part in parts:
        item = part.strip(" -\u2022")
        if len(item) < 24:
            continue
        if len(item) > 260:
            item = item[:257].rstrip() + "..."
        if item not in bullets:
            bullets.append(item)
        if len(bullets) >= max_items:
            break

    if not bullets:
        bullets = [cleaned[:360].rstrip() + ("..." if len(cleaned) > 360 else "")]
    return bullets


def _render_details(details: dict):
    timing = details.get("timing_seconds")
    timing_label = f" | {timing}s" if timing is not None else ""
    category = details.get("category", "unknown").upper()

    with st.expander(f"Agent route: {category}{timing_label}"):
        route_cols = st.columns(3)
        route_cols[0].metric("Router", details.get("routing", {}).get("router", "rule_based"))
        route_cols[1].metric("Decision", category)
        route_cols[2].metric("Latency", f"{timing or 0}s")
        st.json(details.get("routing", {}))

    if "quant" in details:
        with st.expander("Quant tools"):
            mode = details["quant"].get("mode", "fallback_llm_tools")
            st.caption(f"Mode: {mode}")
            for step in details["quant"].get("trace", []):
                st.markdown(f"**Step {step['step']}**")
                st.code(step["agent_output"], language="text")
                if "tool_call" in step:
                    tool_call = step["tool_call"]
                    st.markdown(
                        f"Tool: `{tool_call['tool']}({', '.join(repr(a) for a in tool_call['args'])})`"
                    )
                    st.json(tool_call["result"])
                st.divider()

    if "qual" in details:
        table = details["qual"].get("table")
        if table:
            with st.expander(f"Structured table: {table.get('title', 'Result')}", expanded=False):
                st.dataframe(
                    pd.DataFrame(table.get("rows", []), columns=table.get("columns", [])),
                    use_container_width=True,
                    hide_index=True,
                )

        with st.expander(f"Cited evidence ({len(details['qual'].get('chunks', []))})"):
            mode = details["qual"].get("mode", "extractive_rag")
            st.caption(f"Mode: {mode}")
            for i, chunk in enumerate(details["qual"].get("chunks", []), 1):
                st.markdown(f"**{i}. Relevant passage**")
                for bullet in _evidence_bullets(chunk.get("text", "")):
                    st.markdown(f"- {bullet}")
                score = chunk.get("similarity")
                score_text = f" | score: {score:.3f}" if isinstance(score, (int, float)) else ""
                st.caption(f"Source: {chunk.get('source', 'Unknown source')}, p.{chunk.get('page', '-')}{score_text}")
                st.divider()


def _conversation_turns(messages: list[dict]) -> list[dict]:
    turns = []
    current = None
    for msg in messages:
        if msg.get("role") == "user":
            if current:
                turns.append(current)
            current = {"user": msg, "assistant": None}
            continue

        if msg.get("role") == "assistant":
            if current is None:
                turns.append({"user": None, "assistant": msg})
            else:
                current["assistant"] = msg
                turns.append(current)
                current = None

    if current:
        turns.append(current)
    return turns


def _render_chat_message(msg: dict):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and "details" in msg:
            _render_visuals(msg["details"])
            _render_details(msg["details"])


def _latest_assistant_message() -> dict | None:
    for msg in reversed(st.session_state.messages):
        if msg.get("role") == "assistant" and "details" in msg:
            return msg
    return None


def _brief_sources(details: dict) -> list[str]:
    sources = []

    def add(source: str | None):
        if not source:
            return
        source = str(source).strip().strip("[]")
        if source.lower() in {"qualitative synthesis", "governance table count"}:
            return
        if source and source not in sources:
            sources.append(source)

    for section in ("quant", "qual"):
        for step in details.get(section, {}).get("trace", []):
            result = step.get("tool_call", {}).get("result", {})
            add(result.get("citation"))

    for chart in _collect_charts(details):
        for row in chart.get("data", []):
            add(row.get("citation"))

    qual = details.get("qual", {})
    for chunk in qual.get("chunks", []):
        add(f"Source: {chunk.get('source', 'Unknown source')}, p.{chunk.get('page', '-')}")

    table = qual.get("table", {})
    for row in table.get("rows", []):
        if row:
            add(row[-1])

    return sources


def _brief_markdown(message: dict) -> str:
    details = message.get("details", {})
    route = details.get("routing", {})
    sources = _brief_sources(details)
    source_block = "\n".join(f"- {source}" for source in sources) or "- No cited source captured."
    return "\n\n".join(
        [
            "# Riyad Bank Investor Brief",
            f"## Investor Question\n{details.get('question', 'Latest assistant question')}",
            (
                "## Agent Route\n"
                f"- Decision: {details.get('category', 'unknown')}\n"
                f"- Router: {route.get('router', 'rule_based')}\n"
                f"- Latency: {details.get('timing_seconds', 0)} seconds"
            ),
            f"## Answer\n{message.get('content', '')}",
            f"## Source Pack\n{source_block}",
        ]
    )


LOWER_IS_BETTER = {"npl_ratio", "cost_to_income_ratio", "impairment_charge_credit_losses", "cost_of_credit_risk"}

BRIEF_KPIS = [
    ("net_income", "Net Income / Profit"),
    ("total_operating_income", "Operating Income"),
    ("total_assets", "Total Assets"),
    ("loans_and_advances_net", "Loans"),
    ("customer_deposits", "Deposits"),
    ("roe", "ROE"),
]

BRIEF_MOMENTUM = [
    ("net_income", "Profit"),
    ("total_operating_income", "Operating Income"),
    ("net_special_commission_income", "NSCI"),
    ("total_assets", "Assets"),
    ("loans_and_advances_net", "Loans"),
    ("customer_deposits", "Deposits"),
    ("roe", "ROE"),
    ("nim", "NIM"),
    ("npl_ratio", "NPL Ratio"),
    ("cost_to_income_ratio", "Cost / Income"),
]


def _source_label(row) -> str:
    if row is None:
        return ""
    return f"{row['source_doc']}, {row['source_page']}"


def _annual_metric_rows(metric: str) -> pd.DataFrame:
    rows = financials[(financials["metric"] == metric) & (financials["period"].str.startswith("FY"))].copy()
    rows = rows[rows["period"].isin(["FY2023", "FY2024", "FY2025"])]
    return rows.sort_values("period_order")


def _quarter_metric_rows(metric: str, year: str = "2025") -> pd.DataFrame:
    rows = financials[(financials["metric"] == metric) & (financials["period"].str.endswith(year))].copy()
    rows = rows[rows["period"].str.contains("Q")]
    return rows.sort_values("period_order")


def _trend_delta(metric: str) -> dict | None:
    current = _financial_row(financials, metric, "FY2025")
    previous = _financial_row(financials, metric, "FY2024")
    if current is None or previous is None or previous["value"] == 0:
        return None

    delta = current["value"] - previous["value"]
    delta_pct = delta / previous["value"] * 100
    improved = delta <= 0 if metric in LOWER_IS_BETTER else delta >= 0
    if current["unit"] == "percent":
        delta_label = f"{delta:+.2f} pp"
    else:
        delta_label = f"{delta_pct:+.1f}%"
    return {
        "current": current,
        "previous": previous,
        "delta": delta,
        "delta_pct": delta_pct,
        "delta_label": delta_label,
        "improved": improved,
        "score": -delta_pct if metric in LOWER_IS_BETTER else delta_pct,
    }


def _render_brief_kpi_card(col, metric: str, label: str):
    row = _financial_row(financials, metric, "FY2025")
    trend = _trend_delta(metric)
    status_class = ""
    status_text = "FY2025"
    if trend:
        status_class = "good" if trend["improved"] else "bad"
        status_text = f"{trend['delta_label']} vs FY2024"

    col.markdown(
        f"""
        <div class="brief-card">
            <div class="brief-label">{escape(label)}</div>
            <div class="brief-value">{escape(_format_metric(row))}</div>
            <div class="brief-chip {status_class}">{escape(status_text)}</div>
            <div class="brief-source">{escape(_source_label(row))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _brief_delta_df() -> pd.DataFrame:
    rows = []
    for metric, label in BRIEF_MOMENTUM:
        trend = _trend_delta(metric)
        if not trend:
            continue
        rows.append(
            {
                "metric": metric,
                "metric_label": label,
                "score": round(trend["score"], 1),
                "actual_change": trend["delta_label"],
                "status": "Improved" if trend["improved"] else "Declined",
                "current": _format_metric(trend["current"]),
                "previous": _format_metric(trend["previous"]),
                "source": _source_label(trend["current"]),
            }
        )
    return pd.DataFrame(rows)


def _render_delta_chart():
    df = _brief_delta_df()
    if df.empty:
        return
    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("metric_label:N", title=None, sort=list(df["metric_label"]), axis=alt.Axis(labelAngle=-25)),
            y=alt.Y("score:Q", title="Improvement score vs FY2024"),
            color=alt.Color(
                "status:N",
                legend=alt.Legend(title=None, orient="right"),
                scale=alt.Scale(domain=["Improved", "Declined"], range=["#16a34a", "#dc2626"]),
            ),
            tooltip=[
                alt.Tooltip("metric_label:N", title="Metric"),
                alt.Tooltip("current:N", title="FY2025"),
                alt.Tooltip("previous:N", title="FY2024"),
                alt.Tooltip("actual_change:N", title="Actual change"),
                alt.Tooltip("source:N", title="Source"),
            ],
        )
    )
    labels = bars.mark_text(dy=-8, color="#0f172a").encode(text="actual_change:N")
    rule = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#94a3b8").encode(y="y:Q")
    st.altair_chart((bars + labels + rule).properties(height=315), use_container_width=True)


def _render_quarter_high_low_chart(metric: str, title: str):
    rows = _quarter_metric_rows(metric)
    if rows.empty:
        return
    high = rows["display_value"].max()
    low = rows["display_value"].min()
    chart_df = rows.copy()
    chart_df["status"] = chart_df["display_value"].apply(
        lambda value: "High" if value == high else ("Low" if value == low else "Other")
    )
    chart = (
        alt.Chart(chart_df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("period:N", title=None, sort=list(chart_df["period"])),
            y=alt.Y("display_value:Q", title=chart_df["display_unit"].iloc[0]),
            color=alt.Color(
                "status:N",
                legend=alt.Legend(title=None, orient="right"),
                scale=alt.Scale(domain=["High", "Low", "Other"], range=["#16a34a", "#dc2626", "#94a3b8"]),
            ),
            tooltip=[
                alt.Tooltip("period:N", title="Period"),
                alt.Tooltip("display_value:Q", title=chart_df["display_unit"].iloc[0], format=",.2f"),
                alt.Tooltip("source_doc:N", title="Source"),
                alt.Tooltip("source_page:N", title="Page"),
            ],
        )
    )
    text = chart.mark_text(dy=-8, color="#0f172a").encode(text=alt.Text("display_value:Q", format=",.2f"))
    st.altair_chart((chart + text).properties(title=title, height=285), use_container_width=True)


def _render_brief_trend_chart(metrics: list[tuple[str, str]], title: str, unit_title: str):
    frames = []
    for metric, label in metrics:
        rows = _annual_metric_rows(metric)
        if rows.empty:
            continue
        rows = rows.copy()
        rows["metric_label"] = label
        frames.append(rows)
    if not frames:
        return
    chart_df = pd.concat(frames, ignore_index=True)
    chart = (
        alt.Chart(chart_df)
        .mark_line(point=True, strokeWidth=3)
        .encode(
            x=alt.X("period:N", title=None, sort=sorted(chart_df["period"].unique(), key=_period_order)),
            y=alt.Y("display_value:Q", title=unit_title),
            color=alt.Color("metric_label:N", legend=alt.Legend(title=None, orient="right", labelLimit=180)),
            tooltip=[
                alt.Tooltip("metric_label:N", title="Metric"),
                alt.Tooltip("period:N", title="Period"),
                alt.Tooltip("display_value:Q", title=unit_title, format=",.2f"),
                alt.Tooltip("source_doc:N", title="Source"),
                alt.Tooltip("source_page:N", title="Page"),
            ],
        )
    )
    st.altair_chart(chart.properties(title=title, height=300), use_container_width=True)


def _brief_summary_rows() -> pd.DataFrame:
    rows = []
    for metric, label in BRIEF_MOMENTUM + [("eps", "EPS"), ("total_car", "Capital Adequacy")]:
        row = _financial_row(financials, metric, "FY2025")
        if row is None:
            continue
        trend = _trend_delta(metric)
        rows.append(
            {
                "Metric": label,
                "FY2025": _format_metric(row),
                "FY2024 change": trend["delta_label"] if trend else "n/a",
                "Status": "Improved" if trend and trend["improved"] else ("Declined" if trend else "No prior year"),
                "Source": _source_label(row),
            }
        )
    return pd.DataFrame(rows)


def _hex_to_rgb(hex_color: str) -> tuple[float, float, float]:
    hex_color = hex_color.strip("#")
    return tuple(int(hex_color[i : i + 2], 16) / 255 for i in (0, 2, 4))


def _pdf_escape(text: str) -> str:
    return str(text).replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _pdf_text(commands: list[str], x: float, y: float, text: str, size: int = 9, color: str = "#0f172a", bold: bool = False):
    r, g, b = _hex_to_rgb(color)
    font = "F2" if bold else "F1"
    commands.append(f"BT /{font} {size} Tf {r:.3f} {g:.3f} {b:.3f} rg {x:.2f} {y:.2f} Td ({_pdf_escape(text)}) Tj ET")


def _pdf_rect(commands: list[str], x: float, y: float, w: float, h: float, fill: str, stroke: str | None = None):
    r, g, b = _hex_to_rgb(fill)
    if stroke:
        sr, sg, sb = _hex_to_rgb(stroke)
        commands.append(
            f"q {r:.3f} {g:.3f} {b:.3f} rg {sr:.3f} {sg:.3f} {sb:.3f} RG {x:.2f} {y:.2f} {w:.2f} {h:.2f} re B Q"
        )
    else:
        commands.append(f"q {r:.3f} {g:.3f} {b:.3f} rg {x:.2f} {y:.2f} {w:.2f} {h:.2f} re f Q")


def _pdf_line(commands: list[str], points: list[tuple[float, float]], color: str, width: float = 1.2):
    if len(points) < 2:
        return
    r, g, b = _hex_to_rgb(color)
    path = [f"{points[0][0]:.2f} {points[0][1]:.2f} m"]
    path.extend(f"{x:.2f} {y:.2f} l" for x, y in points[1:])
    commands.append(f"q {r:.3f} {g:.3f} {b:.3f} RG {width:.2f} w {' '.join(path)} S Q")


def _pdf_wrap_text(text: str, width: int) -> list[str]:
    lines = []
    current = ""
    for word in str(text).split():
        candidate = f"{current} {word}".strip()
        if len(candidate) > width and current:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def _pdf_line_chart(commands: list[str], x: float, y: float, w: float, h: float, title: str, series: list[tuple[str, pd.DataFrame, str]]):
    _pdf_rect(commands, x, y, w, h, "#ffffff", "#dbe3ea")
    _pdf_text(commands, x + 8, y + h - 16, title, 10, "#0f172a", True)
    values = [float(value) for _, rows, _ in series for value in rows["display_value"].tolist()]
    if not values:
        return
    max_value = max(values) * 1.12
    min_value = 0
    plot_x, plot_y, plot_w, plot_h = x + 34, y + 28, w - 48, h - 58
    for i in range(4):
        yy = plot_y + plot_h * i / 3
        _pdf_line(commands, [(plot_x, yy), (plot_x + plot_w, yy)], "#e2e8f0", 0.4)

    first_periods = []
    for series_index, (label, rows, color) in enumerate(series):
        if rows.empty:
            continue
        if not first_periods:
            first_periods = rows["period"].tolist()
        points = []
        periods = rows["period"].tolist()
        for index, (_, row) in enumerate(rows.iterrows()):
            px = plot_x + (plot_w * index / max(len(periods) - 1, 1))
            py = plot_y + (float(row["display_value"]) - min_value) / (max_value - min_value) * plot_h
            points.append((px, py))
            _pdf_rect(commands, px - 2, py - 2, 4, 4, color)
        _pdf_line(commands, points, color, 1.6)
        legend_y = y + h - 31 - 10 * series_index
        _pdf_rect(commands, x + w - 82, legend_y - 1, 6, 6, color)
        _pdf_text(commands, x + w - 72, legend_y - 1, label, 7, "#475569")

    for index, period in enumerate(first_periods):
        px = plot_x + (plot_w * index / max(len(first_periods) - 1, 1))
        _pdf_text(commands, px - 10, y + 10, period, 7, "#64748b")


def _pdf_bar_chart(commands: list[str], x: float, y: float, w: float, h: float):
    df = _brief_delta_df()
    if df.empty:
        return
    _pdf_rect(commands, x, y, w, h, "#ffffff", "#dbe3ea")
    _pdf_text(commands, x + 8, y + h - 16, "FY2025 vs FY2024 Improvement Score", 10, "#0f172a", True)
    max_abs = max(abs(float(value)) for value in df["score"].tolist()) or 1
    plot_x, plot_y, plot_w, plot_h = x + 24, y + 30, w - 36, h - 62
    zero_y = plot_y + plot_h / 2
    _pdf_line(commands, [(plot_x, zero_y), (plot_x + plot_w, zero_y)], "#94a3b8", 0.8)
    bar_gap = 5
    bar_w = (plot_w - bar_gap * (len(df) - 1)) / len(df)
    for index, row in df.iterrows():
        score = float(row["score"])
        color = "#16a34a" if row["status"] == "Improved" else "#dc2626"
        bh = abs(score) / max_abs * (plot_h / 2 - 4)
        bx = plot_x + index * (bar_w + bar_gap)
        by = zero_y if score >= 0 else zero_y - bh
        _pdf_rect(commands, bx, by, bar_w, bh, color)
        _pdf_text(commands, bx, y + 13, row["metric_label"][:8], 6, "#475569")


def _financial_brief_pdf_bytes() -> bytes:
    commands = []
    page_w, page_h = 792, 612
    _pdf_rect(commands, 0, 0, page_w, page_h, "#ffffff")
    _pdf_text(commands, 42, 568, "Riyad Bank Investor Brief", 22, "#0f172a", True)
    _pdf_text(commands, 42, 550, "FY2025 one-page financial snapshot | Generated offline from structured financial data", 8, "#475569")

    box_w = 112
    for index, (metric, label) in enumerate(BRIEF_KPIS):
        row = _financial_row(financials, metric, "FY2025")
        trend = _trend_delta(metric)
        x = 42 + index * 120
        color = "#16a34a" if trend and trend["improved"] else "#dc2626" if trend else "#64748b"
        _pdf_rect(commands, x, 488, box_w, 48, "#f8fafc", "#dbe3ea")
        _pdf_rect(commands, x, 488, 5, 48, color)
        _pdf_text(commands, x + 10, 520, label, 7, "#475569", True)
        _pdf_text(commands, x + 10, 505, _format_metric(row), 10, "#0f172a", True)
        _pdf_text(commands, x + 10, 493, trend["delta_label"] + " vs FY2024" if trend else "FY2025", 6, color, True)

    net_income = _financial_row(financials, "net_income", "FY2025")
    assets = _financial_row(financials, "total_assets", "FY2025")
    loans = _financial_row(financials, "loans_and_advances_net", "FY2025")
    deposits = _financial_row(financials, "customer_deposits", "FY2025")
    npl = _financial_row(financials, "npl_ratio", "FY2025")
    car = _financial_row(financials, "total_car", "FY2025")
    _pdf_text(commands, 42, 458, "Executive Summary", 11, "#0f172a", True)
    summary = [
        f"Profitability: FY2025 net income was {_format_metric(net_income)}, supported by operating income growth.",
        f"Scale: total assets reached {_format_metric(assets)}, with loans of {_format_metric(loans)} and deposits of {_format_metric(deposits)}.",
        f"Risk/capital: NPL ratio was {_format_metric(npl)} and total CAR was {_format_metric(car)}.",
    ]
    y = 442
    for bullet in summary:
        for line in _pdf_wrap_text("- " + bullet, 112):
            _pdf_text(commands, 48, y, line, 7.5, "#0f172a")
            y -= 11

    _pdf_line_chart(
        commands,
        42,
        248,
        330,
        150,
        "Income Trends",
        [
            ("Net income", _annual_metric_rows("net_income"), "#16a34a"),
            ("Operating income", _annual_metric_rows("total_operating_income"), "#176B87"),
        ],
    )
    _pdf_line_chart(
        commands,
        420,
        248,
        330,
        150,
        "Balance Sheet Scale",
        [
            ("Assets", _annual_metric_rows("total_assets"), "#176B87"),
            ("Loans", _annual_metric_rows("loans_and_advances_net"), "#16a34a"),
            ("Deposits", _annual_metric_rows("customer_deposits"), "#f59e0b"),
        ],
    )
    _pdf_bar_chart(commands, 42, 72, 708, 138)

    sources = []
    for metric, _ in BRIEF_KPIS + [("npl_ratio", "NPL"), ("total_car", "CAR")]:
        source = _source_label(_financial_row(financials, metric, "FY2025"))
        if source and source not in sources:
            sources.append(source)
    source_line = "Key sources: " + "; ".join(sources[:5])
    for index, line in enumerate(_pdf_wrap_text(source_line, 155)[:2]):
        _pdf_text(commands, 42, 39 - 10 * index, line, 6.5, "#64748b")

    content = "\n".join(commands).encode("latin-1", errors="replace")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 792 612] /Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 6 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
        b"<< /Length " + str(len(content)).encode("ascii") + b" >>\nstream\n" + content + b"\nendstream",
    ]
    output = io.BytesIO()
    output.write(b"%PDF-1.4\n")
    offsets = [0]
    for number, obj in enumerate(objects, start=1):
        offsets.append(output.tell())
        output.write(f"{number} 0 obj\n".encode("ascii"))
        output.write(obj)
        output.write(b"\nendobj\n")
    xref_pos = output.tell()
    output.write(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    output.write(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        output.write(f"{offset:010d} 00000 n \n".encode("ascii"))
    output.write(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return output.getvalue()


def _render_investor_brief():
    st.subheader("FY2025 Investor Brief")
    st.caption("One-page financial snapshot generated from the local structured financial dataset.")

    kpi_cols = st.columns(len(BRIEF_KPIS))
    for col, (metric, label) in zip(kpi_cols, BRIEF_KPIS):
        _render_brief_kpi_card(col, metric, label)

    st.markdown("**Red / Green Momentum Watch**")
    _render_delta_chart()

    high_low_cols = st.columns(2)
    with high_low_cols[0]:
        _render_quarter_high_low_chart("net_income", "2025 Net Income High / Low")
    with high_low_cols[1]:
        _render_quarter_high_low_chart("total_operating_income", "2025 Operating Income High / Low")

    trend_cols = st.columns(2)
    with trend_cols[0]:
        _render_brief_trend_chart(
            [("net_income", "Net Income"), ("total_operating_income", "Operating Income"), ("net_special_commission_income", "NSCI")],
            "Annual Income Trends",
            "SAR billions",
        )
    with trend_cols[1]:
        _render_brief_trend_chart(
            [("total_assets", "Assets"), ("loans_and_advances_net", "Loans"), ("customer_deposits", "Deposits")],
            "Annual Balance Sheet Trends",
            "SAR billions",
        )

    with st.expander("One-page brief source table", expanded=False):
        st.dataframe(_brief_summary_rows(), use_container_width=True, hide_index=True)

    pdf_bytes = _financial_brief_pdf_bytes()
    if pdf_bytes:
        st.download_button(
            "Download one-page PDF",
            data=pdf_bytes,
            file_name="riyad_bank_fy2025_investor_brief.pdf",
            mime="application/pdf",
        )
    else:
        st.warning("PDF export failed. The on-screen brief is still available.")


st.markdown(
    """
    <style>
    .block-container {padding-top: 1.5rem; padding-bottom: 3rem;}
    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #dbe3ea;
        border-radius: 8px;
        padding: 12px 14px;
    }
    [data-testid="stMetric"] * {
        color: #0f172a !important;
    }
    .kpi-card {
        min-height: 118px;
        background: #ffffff;
        border: 1px solid #dbe3ea;
        border-top: 4px solid #176B87;
        border-radius: 8px;
        padding: 14px 15px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.05);
    }
    .kpi-label {
        color: #475569;
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0;
        min-height: 34px;
    }
    .kpi-value {
        color: #0f172a;
        font-size: 1.35rem;
        font-weight: 800;
        margin-top: 6px;
        white-space: nowrap;
    }
    .kpi-source {
        color: #64748b;
        font-size: 0.75rem;
        margin-top: 8px;
    }
    .brief-card {
        min-height: 142px;
        background: #ffffff;
        border: 1px solid #dbe3ea;
        border-radius: 8px;
        padding: 13px 14px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.05);
    }
    .brief-label {
        color: #475569;
        font-size: 0.72rem;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 0;
        min-height: 28px;
    }
    .brief-value {
        color: #0f172a;
        font-size: 1.12rem;
        font-weight: 850;
        margin-top: 7px;
        white-space: nowrap;
    }
    .brief-chip {
        display: inline-block;
        margin-top: 9px;
        padding: 3px 7px;
        border-radius: 999px;
        background: #f1f5f9;
        color: #475569;
        font-size: 0.72rem;
        font-weight: 800;
    }
    .brief-chip.good {
        background: #dcfce7;
        color: #166534;
    }
    .brief-chip.bad {
        background: #fee2e2;
        color: #991b1b;
    }
    .brief-source {
        color: #64748b;
        font-size: 0.66rem;
        margin-top: 8px;
        line-height: 1.2;
    }
    [data-testid="stSidebar"] {
        background: #0f172a;
    }
    [data-testid="stSidebar"] * {
        color: #f8fafc;
    }
    [data-testid="stSidebar"] .stButton button {
        background: #ffffff;
        color: #0f172a !important;
        border: 1px solid #cbd5e1;
    }
    [data-testid="stSidebar"] .stButton button p {
        color: #0f172a !important;
    }
    [data-testid="stSidebar"] [role="radiogroup"] * {
        color: #f8fafc !important;
    }
    .stButton > button {
        border-radius: 6px;
        border: 1px solid #cbd5e1;
        text-align: left;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

financials = _load_financials()
financials["period_order"] = financials["period"].map(_period_order)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None
if "show_visuals" not in st.session_state:
    st.session_state.show_visuals = True
if "visual_style" not in st.session_state:
    st.session_state.visual_style = "Auto"

with st.sidebar:
    st.title("Riyad Bank IR")
    st.session_state.show_visuals = st.toggle("Generate visuals", value=st.session_state.show_visuals)
    st.session_state.visual_style = st.radio(
        "Answer chart style",
        ["Auto", "Bar", "Line", "Donut", "Pie"],
        horizontal=False,
        index=["Auto", "Bar", "Line", "Donut", "Pie"].index(st.session_state.visual_style),
    )
    st.caption("Hosted APIs: off")
    fallback_label = f"local Ollama backup ({llm.MODEL_NAME})" if agents.USE_LLM_FALLBACK else "off"
    st.caption(f"LLM fallback: {fallback_label}")
    if agents.USE_LLM_FALLBACK and st.button("Warm LLM backup", use_container_width=True):
        with st.spinner("Loading local model..."):
            started = time.perf_counter()
            try:
                llm.chat("Reply with READY.", temperature=0.0)
                st.success(f"Ready in {time.perf_counter() - started:.1f}s")
            except Exception as exc:
                st.error(f"LLM warmup failed: {exc}")

    st.divider()
    st.subheader("Sample questions")
    samples = [
        "What was Riyad Bank's net income in Q3 2025?",
        "What was the year-over-year change in net special commission income from Q2 2024 to Q2 2025?",
        "Which quarter in 2025 had the highest total operating income, and what was the figure?",
        "What did management identify as the key drivers of loan growth in 2025?",
        "How does Riyad Bank describe its digital transformation strategy in the 2025 annual report?",
        "What were the main risks and challenges highlighted in the 2025 annual report?",
        "How did Riyad Bank's net income change in Q4 2025 compared to Q4 2024, and what did management attribute the change to?",
        "What was the trend in impairment charges across 2025, and how did management explain it?",
        "What is Riyad Bank's projected net income for 2027?",
        "What is the CEO's total compensation broken down by base salary, bonus, and stock awards?",
    ]
    for i, sample in enumerate(samples):
        if st.button(sample, key=f"sample_{i}", use_container_width=True):
            st.session_state.pending_question = sample

    st.divider()
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

st.title("Riyad Bank Virtual Investor Relations Assistant")

kpi_cols = st.columns(5)
kpis = [
    ("FY2025 Net Income / Profit", _financial_row(financials, "net_income", "FY2025")),
    ("FY2025 Total Assets", _financial_row(financials, "total_assets", "FY2025")),
    ("FY2025 Loans", _financial_row(financials, "loans_and_advances_net", "FY2025")),
    ("FY2025 Deposits", _financial_row(financials, "customer_deposits", "FY2025")),
    ("FY2025 ROE", _financial_row(financials, "roe", "FY2025")),
]
accents = ["#176B87", "#64CCC5", "#88D66C", "#FFD166", "#8D99AE"]
for col, (label, row), accent in zip(kpi_cols, kpis, accents):
    _render_kpi_card(col, label, row, accent)

chat_tab, dashboard_tab, brief_tab = st.tabs(["Assistant", "Financial Dashboard", "Investor Brief"])

with chat_tab:
    with st.form("assistant_question_form", clear_on_submit=True):
        question_col, ask_col = st.columns([8, 1])
        with question_col:
            typed_question = st.text_input(
                "Ask about Riyad Bank's financials",
                placeholder="Ask about profit, Q2/Q3 trends, audit committee members, risks, strategy...",
                label_visibility="collapsed",
            )
        with ask_col:
            submitted = st.form_submit_button("Ask")
    typed_prompt = typed_question.strip() if submitted and typed_question.strip() else None
    chat_area = st.container()

with dashboard_tab:
    left, right = st.columns([1, 2])
    with left:
        metric_options = sorted(financials["metric"].unique(), key=_friendly_metric_name)
        selected_metric = st.selectbox(
            "Metric",
            metric_options,
            index=metric_options.index("net_income"),
            format_func=_friendly_metric_name,
        )
        scope = st.radio("Period scope", ["Annual", "Quarterly", "All"], horizontal=True)
        dashboard_chart = st.radio("Chart type", ["Bar", "Line", "Donut", "Pie"], horizontal=True)
    metric_df = financials[financials["metric"] == selected_metric].copy()
    if scope == "Annual":
        metric_df = metric_df[metric_df["period"].str.startswith("FY")]
    elif scope == "Quarterly":
        metric_df = metric_df[metric_df["period"].str.contains("Q")]
    metric_df = metric_df.sort_values("period_order")

    with right:
        if not metric_df.empty:
            tooltip = [
                alt.Tooltip("period:N", title="Period"),
                alt.Tooltip("display_value:Q", title=metric_df["display_unit"].iloc[0], format=",.2f"),
                alt.Tooltip("source_doc:N", title="Source"),
                alt.Tooltip("source_page:N", title="Page"),
            ]
            if dashboard_chart in {"Donut", "Pie"}:
                inner = 64 if dashboard_chart == "Donut" else 0
                chart = (
                    alt.Chart(metric_df)
                    .mark_arc(innerRadius=inner, outerRadius=120, stroke="white", strokeWidth=2)
                    .encode(
                        theta=alt.Theta("display_value:Q", stack=True),
                        color=alt.Color(
                            "period:N",
                            legend=alt.Legend(title=None, orient="right", labelLimit=190),
                            scale=alt.Scale(range=["#176B87", "#64CCC5", "#C3EDC0", "#FFD166", "#A7C7E7", "#F4A261"]),
                        ),
                        tooltip=tooltip,
                    )
                )
            elif dashboard_chart == "Line":
                chart = (
                    alt.Chart(metric_df)
                    .mark_line(point=True, strokeWidth=3, color="#176B87")
                    .encode(
                        x=alt.X("period:N", title=None, sort=list(metric_df["period"])),
                        y=alt.Y("display_value:Q", title=metric_df["display_unit"].iloc[0]),
                        tooltip=tooltip,
                    )
                )
            else:
                chart = (
                    alt.Chart(metric_df)
                    .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color="#176B87")
                    .encode(
                        x=alt.X("period:N", title=None, sort=list(metric_df["period"])),
                        y=alt.Y("display_value:Q", title=metric_df["display_unit"].iloc[0]),
                        tooltip=tooltip,
                    )
                )
            st.altair_chart(chart.properties(height=330), use_container_width=True)

    chart_cols = st.columns(2)
    annual = financials[financials["period"].str.startswith("FY")].copy()
    annual_focus = annual[annual["metric"].isin(["net_income", "total_operating_income", "net_special_commission_income"])].copy()
    annual_focus["metric_label"] = annual_focus["metric"].str.replace("_", " ").str.title()
    grouped = (
        alt.Chart(annual_focus)
        .mark_line(point=True, strokeWidth=3)
        .encode(
            x=alt.X("period:N", title=None, sort=sorted(annual_focus["period"].unique(), key=_period_order)),
            y=alt.Y("display_value:Q", title="SAR billions"),
            color=alt.Color("metric_label:N", legend=alt.Legend(title=None)),
            tooltip=["metric_label:N", "period:N", alt.Tooltip("display_value:Q", format=",.2f")],
        )
    )
    chart_cols[0].altair_chart(grouped.properties(title="Annual Income Trends", height=300), use_container_width=True)

    balance = annual[annual["metric"].isin(["total_assets", "loans_and_advances_net", "customer_deposits"])].copy()
    balance["metric_label"] = balance["metric"].str.replace("_", " ").str.title()
    balance_chart = (
        alt.Chart(balance)
        .mark_bar()
        .encode(
            x=alt.X("period:N", title=None, sort=sorted(balance["period"].unique(), key=_period_order)),
            y=alt.Y("display_value:Q", title="SAR billions"),
            color=alt.Color("metric_label:N", legend=alt.Legend(title=None)),
            xOffset="metric_label:N",
            tooltip=["metric_label:N", "period:N", alt.Tooltip("display_value:Q", format=",.2f")],
        )
    )
    chart_cols[1].altair_chart(balance_chart.properties(title="Balance Sheet Scale", height=300), use_container_width=True)

    st.subheader("FY2025 Composition Snapshots")
    comp_cols = st.columns(2)
    total_income = _financial_row(financials, "total_operating_income", "FY2025")
    nsci = _financial_row(financials, "net_special_commission_income", "FY2025")
    fee = _financial_row(financials, "fee_and_commission_income_net", "FY2025")
    other_income = max(_display_value(total_income) - _display_value(nsci) - _display_value(fee), 0)
    income_mix = pd.DataFrame(
        [
            {
                "segment": "Net special commission income",
                "value": _display_value(nsci),
                "citation": f"{nsci['source_doc']}, {nsci['source_page']}",
            },
            {
                "segment": "Fee and commission income",
                "value": _display_value(fee),
                "citation": f"{fee['source_doc']}, {fee['source_page']}",
            },
            {
                "segment": "Other operating income",
                "value": other_income,
                "citation": "Derived from total operating income less shown components",
            },
        ]
    )

    assets = _financial_row(financials, "total_assets", "FY2025")
    loans = _financial_row(financials, "loans_and_advances_net", "FY2025")
    other_assets = max(_display_value(assets) - _display_value(loans), 0)
    asset_mix = pd.DataFrame(
        [
            {
                "segment": "Loans and advances",
                "value": _display_value(loans),
                "citation": f"{loans['source_doc']}, {loans['source_page']}",
            },
            {
                "segment": "Other assets",
                "value": other_assets,
                "citation": "Derived from total assets less loans and advances",
            },
        ]
    )
    with comp_cols[0]:
        _composition_arc(income_mix, "Operating Income Mix")
    with comp_cols[1]:
        _composition_arc(asset_mix, "Asset Mix")

    with st.expander("Structured financial data"):
        st.dataframe(financials, use_container_width=True, hide_index=True)

with brief_tab:
    brief_area = st.container()

prompt = st.session_state.pending_question or typed_prompt
if st.session_state.pending_question:
    st.session_state.pending_question = None

with chat_area:
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.spinner("Routing and answering..."):
            try:
                result = agents.answer_question(prompt)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": result["answer"],
                        "details": result,
                    }
                )
            except Exception as exc:
                err = f"Error: {exc}"
                st.session_state.messages.append({"role": "assistant", "content": err})

    turns = list(reversed(_conversation_turns(st.session_state.messages)))
    for index, turn in enumerate(turns):
        if turn.get("user"):
            _render_chat_message(turn["user"])
        if turn.get("assistant"):
            _render_chat_message(turn["assistant"])
        if index < len(turns) - 1:
            st.divider()

with brief_area:
    _render_investor_brief()

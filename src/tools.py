"""Tools available to the Quant Agent.

Two tools:
  - query_financials(metric, period): looks up a number in financials.csv
  - calculate(expression): evaluates a math expression safely

Each tool returns a dict with the answer and citation so attribution is
preserved all the way to the final response.
"""
import ast
import csv
import operator as op
from pathlib import Path

DATA_PATH = Path(__file__).parent.parent / "data" / "financials.csv"


def _load_rows() -> list[dict]:
    with DATA_PATH.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["value"] = float(row["value"])
    return rows


_ROWS = _load_rows()


def _normalize_period(period: str) -> str:
    """Accept 'Q3 2025', '3Q2025', 'Q3-2025' etc. and return '3Q2025'."""
    p = period.upper().replace("-", "").replace(" ", "").replace("FY", "FY")
    if p.startswith("Q") and len(p) >= 6:
        p = p[1] + "Q" + p[2:]
    if p and p[0].isdigit() and "Q" in p:
        return p
    return p


def query_financials(metric: str, period: str) -> dict:
    """Look up a single financial metric for a given period."""
    period_norm = _normalize_period(period)
    metric_norm = metric.lower().strip().replace(" ", "_")

    matches = [
        row
        for row in _ROWS
        if row["metric"].lower() == metric_norm and row["period"].upper() == period_norm
    ]

    if not matches:
        matches = [
            row
            for row in _ROWS
            if metric_norm in row["metric"].lower() and row["period"].upper() == period_norm
        ]

    if not matches:
        return {
            "found": False,
            "metric": metric,
            "period": period,
            "error": (
                f"No data found for {metric} in {period}. "
                f"Available metrics: {list_available_metrics()[:10]}..."
            ),
        }

    row = matches[0]
    return {
        "found": True,
        "metric": row["metric"],
        "period": row["period"],
        "value": row["value"],
        "unit": row["unit"],
        "citation": f"Source: {row['source_doc']}, {row['source_page']}",
        "notes": row.get("notes", ""),
    }


def list_available_metrics() -> list[str]:
    """Return the list of all metric names. Useful for the agent prompt."""
    return sorted({row["metric"] for row in _ROWS})


def list_available_periods() -> list[str]:
    """Return the list of all periods covered in the dataset."""
    return sorted({row["period"] for row in _ROWS})


def query_series(metric: str, periods: list[str] | None = None) -> list[dict]:
    """Return all rows for one metric, optionally filtered to specific periods."""
    metric_norm = metric.lower().strip().replace(" ", "_")
    wanted = {p.upper() for p in periods} if periods else None
    rows = []
    for row in _ROWS:
        if row["metric"].lower() != metric_norm:
            continue
        if wanted and row["period"].upper() not in wanted:
            continue
        rows.append(
            {
                "found": True,
                "metric": row["metric"],
                "period": row["period"],
                "value": row["value"],
                "unit": row["unit"],
                "citation": f"Source: {row['source_doc']}, {row['source_page']}",
                "notes": row.get("notes", ""),
            }
        )
    return rows


# ---------- safe calculator ----------

_OPS = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
    ast.Mod: op.mod,
    ast.Pow: op.pow,
    ast.USub: op.neg,
    ast.UAdd: op.pos,
}


def _eval_node(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp):
        return _OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp):
        return _OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError(f"Unsupported expression: {ast.dump(node)}")


def calculate(expression: str) -> dict:
    """Evaluate an arithmetic expression safely."""
    try:
        tree = ast.parse(expression, mode="eval")
        result = _eval_node(tree.body)
        return {"ok": True, "expression": expression, "result": result}
    except Exception as exc:
        return {"ok": False, "expression": expression, "error": str(exc)}

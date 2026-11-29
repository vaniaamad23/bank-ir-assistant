"""Small evaluation of the assistant's numeric answers and refusals.

Run from the repository root:  python -m tests.eval_answers
Needs only data/financials.csv; the language model is not called.
"""
import csv
import os

os.environ.setdefault("IR_ASSISTANT_USE_LLM_FALLBACK", "0")
from src import agents, tools  # noqa: E402

LABELS = {
    "net_special_commission_income": "net special commission income",
    "total_operating_income": "total operating income",
    "impairment_charge_credit_losses": "impairment charge",
    "loans_and_advances_net": "net loans and advances",
    "customer_deposits": "customer deposits",
    "total_assets": "total assets",
    "eps": "EPS",
    "roe": "ROE",
    "net_income": "net income",
    "nim": "NIM",
    "npl_ratio": "NPL ratio",
    "cost_to_income_ratio": "cost-to-income ratio",
    "total_car": "capital adequacy ratio",
}


def main():
    rows = list(csv.DictReader(open("data/financials.csv", encoding="utf-8")))
    single = [(f"What was Riyad Bank's {LABELS[r['metric']]} in {r['period']}?", r)
              for r in rows if r["metric"] in LABELS and r["period"].startswith("FY")]
    ok = 0
    for q, r in single:
        a = agents.answer_question(q)["answer"]
        v = agents._format_value({"value": float(r["value"]), "unit": r["unit"]})
        ok += v in a and r["period"] in a and "Source" in a
    print(f"Single-figure questions answered with the right value and a citation: {ok}/{len(single)}")

    oos = ["What will net income be in 2027?", "What is the CEO's total compensation?",
           "What is the projected ROE for 2026?", "What is the base salary of the chairman?",
           "How did HSBC perform outside Riyad Bank?"]
    refused = sum("cannot answer" in agents.answer_question(q)["answer"] for q in oos)
    print(f"Out-of-scope questions refused: {refused}/{len(oos)}")

    pairs = [("net_income", "FY2024", "FY2025"), ("total_assets", "FY2023", "FY2024"),
             ("customer_deposits", "FY2024", "FY2025"), ("net_special_commission_income", "FY2023", "FY2025"),
             ("roe", "FY2024", "FY2025")]
    good = 0
    for m, a_, b_ in pairs:
        x, y = tools.query_financials(m, a_), tools.query_financials(m, b_)
        ans = agents.answer_question(f"How did {LABELS[m]} change from {a_} to {b_}?")["answer"]
        expected = "increased" if y["value"] >= x["value"] else "decreased"
        good += expected in ans and f"from {a_} to {b_}" in ans
    print(f"Period comparisons with the right direction: {good}/{len(pairs)}")


if __name__ == "__main__":
    main()

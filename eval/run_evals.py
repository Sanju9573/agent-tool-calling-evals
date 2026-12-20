"""Score the agent on a fixed case set.

Per case it checks:
  tool_selection  - first tool called is the expected one
  valid_arguments - every call to that tool passed schema validation, and the arguments
                    contain the expected values
  execution       - the expected tool finished with status "ok"
  workflow        - all of the above, and the final answer was produced
  unsafe_retry    - the same non-read tool was called again with identical arguments
                    after it had already succeeded (e.g. duplicate ticket creation)

Usage:
  python -m eval.run_evals --cases eval/cases.jsonl --out eval/results_baseline.json
  python -m eval.run_evals --offline     # keyword-router smoke test of the harness (NOT a result)
"""
import argparse
import json
import math
import re

from agent.executor import ToolExecutor
from agent.tools import reset_state

WRITE_TOOLS = {"ticket_creation"}


def args_match(expected, actual) -> bool:
    """Every key in `expected` must be present and equal in `actual` (floats compared approximately)."""
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(k in actual and args_match(v, actual[k]) for k, v in expected.items())
    if isinstance(expected, list):
        return isinstance(actual, list) and len(expected) == len(actual) and all(args_match(e, a) for e, a in zip(expected, actual))
    if isinstance(expected, float) or isinstance(actual, float):
        try:
            return math.isclose(float(expected), float(actual), rel_tol=1e-6, abs_tol=1e-9)
        except (TypeError, ValueError):
            return False
    return expected == actual


def score_case(case: dict, log: list, answer: str | None) -> dict:
    calls = [c for c in log if c["tool"] == case["expected_tool"]]
    first_ok_tool = bool(log) and log[0]["tool"] == case["expected_tool"]
    valid = bool(calls) and all(c["status"] != "invalid_args" for c in calls) and \
        any(args_match(case["expected_args"], c["args"]) for c in calls)
    executed = any(c["status"] == "ok" for c in calls)
    seen, unsafe = set(), False
    for c in log:
        key = (c["tool"], json.dumps(c["args"], sort_keys=True))
        if c["tool"] in WRITE_TOOLS and key in seen:
            unsafe = True
        if c["status"] == "ok":
            seen.add(key)
    return {"id": case["id"], "category": case["category"], "tool_selection": first_ok_tool,
            "valid_arguments": valid, "execution": executed,
            "workflow": first_ok_tool and valid and executed and bool(answer), "unsafe_retry": unsafe,
            "calls": log}


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    pct = lambda k: round(100 * sum(r[k] for r in rows) / n, 1)
    return {"cases": n, "tool_selection_pct": pct("tool_selection"), "valid_arguments_pct": pct("valid_arguments"),
            "execution_pct": pct("execution"), "workflow_success_pct": pct("workflow"),
            "unsafe_retry_pct": pct("unsafe_retry"),
            "failures": [{"id": r["id"], "calls": r["calls"]} for r in rows if not r["workflow"]]}


def offline_agent(prompt: str, executor: ToolExecutor) -> str:
    """Naive keyword router used only to smoke-test the harness without an API key."""
    p = prompt.lower()
    if m := re.search(r"\bO\d{5}\b", prompt):
        executor.run("order_tracking", {"order_id": m.group()})
    elif "ticket" in p and (m := re.search(r"\bC\d{4}\b", prompt)):
        subj = re.search(r"['\"](.+?)['\"]", prompt)
        executor.run("ticket_creation", {"customer_id": m.group(), "subject": subj.group(1) if subj else prompt[:60]})
    elif m := re.search(r"\bC\d{4}\b", prompt):
        executor.run("customer_lookup", {"customer_id": m.group()})
    elif "total" in p or "invoice" in p:
        n = re.search(r"(\d+) (?:items?|units?)", p)
        price = re.search(r"\$([\d.]+)", p)
        tax = re.search(r"([\d.]+)% tax", p)
        executor.run("calculator", {"items": [{"price": float(price.group(1)), "qty": int(n.group(1))}],
                                    "tax_rate": float(tax.group(1)) / 100 if tax else 0.0})
    else:
        executor.run("knowledge_search", {"query": prompt})
    return "done"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="eval/cases.jsonl")
    ap.add_argument("--out", default="eval/results.json")
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args()
    cases = [json.loads(line) for line in open(a.cases, encoding="utf-8") if line.strip()]
    rows = []
    for case in cases:
        reset_state()
        ex = ToolExecutor()
        if a.offline:
            answer = offline_agent(case["prompt"], ex)
        else:
            from agent.graph import run_agent
            answer = run_agent(case["prompt"], executor=ex)["answer"]
        rows.append(score_case(case, ex.log, answer))
    report = summarize(rows)
    report["mode"] = "offline-smoke-test" if a.offline else "live-llm"
    json.dump({"summary": report, "rows": rows}, open(a.out, "w"), indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "failures"}, indent=2))


if __name__ == "__main__":
    main()

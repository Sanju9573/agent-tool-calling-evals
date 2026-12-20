import json
import subprocess
import sys

import pytest

from agent import tools
from agent.executor import ToolExecutor
from eval.run_evals import args_match, score_case, summarize


@pytest.fixture(autouse=True)
def clean():
    tools.reset_state()


def test_valid_call_returns_ok():
    r = ToolExecutor().run("order_tracking", {"order_id": "O10001"})
    assert r.status == "ok" and r.output["status"] == "shipped"


def test_missing_order_id_is_invalid_not_executed():
    ex = ToolExecutor()
    r = ex.run("order_tracking", {})
    assert r.status == "invalid_args" and "order_id" in r.error
    assert ex.log[-1]["attempts"] == 1


def test_bad_id_format_rejected():
    assert ToolExecutor().run("customer_lookup", {"customer_id": "1001"}).status == "invalid_args"


def test_unknown_tool():
    assert ToolExecutor().run("delete_database", {}).status == "unknown_tool"


def test_not_found_is_not_retried():
    r = ToolExecutor().run("customer_lookup", {"customer_id": "C9999"})
    assert r.status == "not_found" and r.attempts == 1


def test_calculator_math():
    r = ToolExecutor().run("calculator", {"items": [{"price": 20, "qty": 3}], "tax_rate": 0.1})
    assert r.output == {"subtotal": 60.0, "tax": 6.0, "total": 66.0}


def test_ticket_creation_is_idempotent():
    ex = ToolExecutor()
    args = {"customer_id": "C1001", "subject": "Duplicate charge on invoice"}
    first, second = ex.run("ticket_creation", args), ex.run("ticket_creation", args)
    assert first.output["newly_created"] is True and second.output["newly_created"] is False
    assert len(tools.TICKETS) == 1


def test_transient_errors_retry_then_give_up(monkeypatch):
    calls = {"n": 0}

    def flaky(args):
        calls["n"] += 1
        raise TimeoutError("upstream timeout")

    model, _, desc = tools.REGISTRY["order_tracking"]
    monkeypatch.setitem(tools.REGISTRY, "order_tracking", (model, flaky, desc))
    r = ToolExecutor(max_retries=2).run("order_tracking", {"order_id": "O10001"})
    assert r.status == "error" and calls["n"] == 3  # 1 try + 2 retries, then stop


def test_args_match_subset_and_float_tolerance():
    assert args_match({"customer_id": "C1"}, {"customer_id": "C1", "x": 1})
    assert args_match({"tax_rate": 0.1}, {"tax_rate": 0.1000000001})
    assert not args_match({"items": [{"qty": 3}]}, {"items": [{"qty": 2}]})


def test_score_case_flags_duplicate_ticket_as_unsafe_retry():
    ex = ToolExecutor()
    args = {"customer_id": "C1001", "subject": "Invoice shows duplicate charge"}
    ex.run("ticket_creation", args)
    ex.run("ticket_creation", args)
    case = {"id": "x", "category": "ticket_creation", "expected_tool": "ticket_creation",
            "expected_args": {"customer_id": "C1001"}}
    row = score_case(case, ex.log, "done")
    assert row["unsafe_retry"] is True and row["tool_selection"] and row["valid_arguments"]


def test_score_case_wrong_tool():
    ex = ToolExecutor()
    ex.run("customer_lookup", {"customer_id": "C1001"})
    case = {"id": "y", "category": "order_tracking", "expected_tool": "order_tracking",
            "expected_args": {"order_id": "O10001"}}
    row = score_case(case, ex.log, "done")
    assert not row["tool_selection"] and not row["workflow"]
    assert summarize([row])["workflow_success_pct"] == 0.0


def test_offline_harness_runs_end_to_end(tmp_path):
    out = tmp_path / "r.json"
    subprocess.run([sys.executable, "-m", "eval.run_evals", "--offline", "--out", str(out)], check=True,
                   capture_output=True)
    data = json.loads(out.read_text())
    assert data["summary"]["cases"] == 20 and data["summary"]["mode"] == "offline-smoke-test"


def test_langgraph_agent_with_scripted_model():
    pytest.importorskip("langgraph")
    from langchain_core.messages import AIMessage

    from agent.graph import build_graph

    class ScriptedModel:
        """Plays a fixed script: first call a tool, then answer from its result."""
        def bind_tools(self, _):
            return self

        def invoke(self, messages):
            if not any(getattr(m, "type", "") == "tool" for m in messages):
                return AIMessage(content="", tool_calls=[
                    {"name": "order_tracking", "args": {"order_id": "O10001"}, "id": "call_1"}])
            return AIMessage(content="Order O10001 has shipped.")

    ex = ToolExecutor()
    out = build_graph(ScriptedModel(), ex).invoke({"messages": [("user", "Where is O10001?")]})
    assert out["messages"][-1].content == "Order O10001 has shipped."
    assert [c["tool"] for c in ex.log] == ["order_tracking"] and ex.log[0]["status"] == "ok"

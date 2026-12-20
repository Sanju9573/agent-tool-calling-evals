"""LangGraph agent: LLM node <-> validated tool node, with a hard step limit."""
import json
from typing import Annotated, TypedDict

from langchain_core.messages import SystemMessage, ToolMessage
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages

from agent.executor import ToolExecutor
from agent.tools import openai_tool_specs

SYSTEM_PROMPT = """You are a customer-operations assistant with five tools.
- Pick the single most relevant tool for each request: customer_lookup (customer profile),
  order_tracking (order status), calculator (invoice totals), knowledge_search (company policy),
  ticket_creation (open a support ticket).
- Never invent IDs or numbers. If a required argument (like an order ID) is missing, ask the user for it.
- Every tool result has a "status". Say an action succeeded ONLY if status is "ok".
  If status is anything else, explain what failed. Never retry ticket_creation yourself."""


class State(TypedDict):
    messages: Annotated[list, add_messages]


def build_graph(llm, executor: ToolExecutor):
    """llm: any chat model supporting .bind_tools(), e.g. ChatOpenAI(model="gpt-4o", temperature=0)."""
    model = llm.bind_tools(openai_tool_specs())

    def call_model(state: State):
        return {"messages": [model.invoke([SystemMessage(SYSTEM_PROMPT)] + state["messages"])]}

    def run_tools(state: State):
        out = []
        for call in state["messages"][-1].tool_calls:
            result = executor.run(call["name"], call["args"])
            out.append(ToolMessage(content=result.to_json(), tool_call_id=call["id"], name=call["name"]))
        return {"messages": out}

    def route(state: State):
        return "tools" if getattr(state["messages"][-1], "tool_calls", None) else END

    g = StateGraph(State)
    g.add_node("agent", call_model)
    g.add_node("tools", run_tools)
    g.set_entry_point("agent")
    g.add_conditional_edges("agent", route, {"tools": "tools", END: END})
    g.add_edge("tools", "agent")
    return g.compile()


def run_agent(prompt: str, llm=None, executor: ToolExecutor | None = None, max_steps: int = 6) -> dict:
    from langchain_openai import ChatOpenAI

    executor = executor or ToolExecutor()
    graph = build_graph(llm or ChatOpenAI(model="gpt-4o", temperature=0), executor)
    final = graph.invoke({"messages": [("user", prompt)]}, {"recursion_limit": max_steps * 2 + 1})
    return {"answer": final["messages"][-1].content, "tool_calls": executor.log}


if __name__ == "__main__":
    import sys
    print(json.dumps(run_agent(" ".join(sys.argv[1:]) or "Where is order O10001?"), indent=2))

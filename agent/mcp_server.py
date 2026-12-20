"""Expose the same five tools as a Model Context Protocol (MCP) server.

Any MCP client (Claude Desktop, an agent framework, etc.) can then call them, and they
go through the same validation and retry rules as the LangGraph agent.

Run:  python -m agent.mcp_server      (stdio transport)
"""
import json

from mcp.server.fastmcp import FastMCP

from agent.executor import ToolExecutor

mcp = FastMCP("business-tools")
executor = ToolExecutor()


@mcp.tool()
def customer_lookup(customer_id: str) -> str:
    """Retrieve a customer's profile by customer ID (e.g. C1001)."""
    return executor.run("customer_lookup", {"customer_id": customer_id}).to_json()


@mcp.tool()
def order_tracking(order_id: str) -> str:
    """Check the status of an order by order ID (e.g. O10001)."""
    return executor.run("order_tracking", {"order_id": order_id}).to_json()


@mcp.tool()
def calculator(items: list[dict], tax_rate: float = 0.0) -> str:
    """Calculate an invoice total. items: [{"price": 20.0, "qty": 3}], tax_rate as a fraction."""
    return executor.run("calculator", {"items": items, "tax_rate": tax_rate}).to_json()


@mcp.tool()
def knowledge_search(query: str) -> str:
    """Search company policy documents."""
    return executor.run("knowledge_search", {"query": query}).to_json()


@mcp.tool()
def ticket_creation(customer_id: str, subject: str, priority: str = "medium") -> str:
    """Create a support ticket (idempotent: the same customer and subject never creates a duplicate)."""
    return executor.run("ticket_creation", {"customer_id": customer_id, "subject": subject,
                                            "priority": priority}).to_json()


if __name__ == "__main__":
    mcp.run()

"""The five business tools, backed by small in-memory data so the project runs anywhere."""
import hashlib

from agent.schemas import (CalculatorArgs, CustomerLookupArgs, KnowledgeSearchArgs,
                           OrderTrackingArgs, TicketArgs)

CUSTOMERS = {
    "C1001": {"name": "Alice Johnson", "plan": "Enterprise", "email": "alice@example.com"},
    "C1002": {"name": "Ben Carter", "plan": "Pro", "email": "ben@example.com"},
    "C1003": {"name": "Priya Shah", "plan": "Starter", "email": "priya@example.com"},
    "C1004": {"name": "Diego Alvarez", "plan": "Pro", "email": "diego@example.com"},
}
ORDERS = {
    "O10001": {"customer_id": "C1001", "status": "shipped", "eta": "2026-12-22"},
    "O10002": {"customer_id": "C1002", "status": "processing", "eta": "2026-12-28"},
    "O10003": {"customer_id": "C1003", "status": "delivered", "eta": None},
    "O10004": {"customer_id": "C1004", "status": "cancelled", "eta": None},
}
KNOWLEDGE_BASE = [
    {"title": "Refund policy", "text": "Refunds are issued within 14 days of purchase to the original payment method."},
    {"title": "Shipping times", "text": "Standard shipping takes 3-5 business days; express takes 1-2 business days."},
    {"title": "Password reset", "text": "Reset your password from Settings > Security. Links expire after 30 minutes."},
    {"title": "Support hours", "text": "Support is available Monday to Friday, 8am to 6pm Central Time."},
]
TICKETS: dict[str, dict] = {}


def reset_state() -> None:
    TICKETS.clear()


def customer_lookup(args: CustomerLookupArgs) -> dict:
    if args.customer_id not in CUSTOMERS:
        raise LookupError(f"customer {args.customer_id} not found")
    return {"customer_id": args.customer_id, **CUSTOMERS[args.customer_id]}


def order_tracking(args: OrderTrackingArgs) -> dict:
    if args.order_id not in ORDERS:
        raise LookupError(f"order {args.order_id} not found")
    return {"order_id": args.order_id, **ORDERS[args.order_id]}


def calculator(args: CalculatorArgs) -> dict:
    subtotal = sum(i.price * i.qty for i in args.items)
    tax = round(subtotal * args.tax_rate, 2)
    return {"subtotal": round(subtotal, 2), "tax": tax, "total": round(subtotal + tax, 2)}


def knowledge_search(args: KnowledgeSearchArgs) -> dict:
    terms = {t for t in args.query.lower().split() if len(t) > 2}
    scored = sorted(((sum(t in (d["title"] + " " + d["text"]).lower() for t in terms), d)
                     for d in KNOWLEDGE_BASE), key=lambda x: x[0], reverse=True)
    return {"results": [d for s, d in scored[:2] if s > 0]}


def ticket_creation(args: TicketArgs) -> dict:
    """Idempotent: the same customer + subject always maps to the same ticket,
    so a retry (or a model that calls the tool twice) can never create a duplicate."""
    if args.customer_id not in CUSTOMERS:
        raise LookupError(f"customer {args.customer_id} not found")
    key = hashlib.sha256(f"{args.customer_id}|{args.subject.strip().lower()}".encode()).hexdigest()[:10]
    ticket_id = f"T-{key}"
    created = ticket_id not in TICKETS
    if created:
        TICKETS[ticket_id] = {"ticket_id": ticket_id, **args.model_dump()}
    return {**TICKETS[ticket_id], "newly_created": created}


# name -> (args model, function, description shown to the LLM)
REGISTRY = {
    "customer_lookup": (CustomerLookupArgs, customer_lookup, "Retrieve a customer's profile by customer ID."),
    "order_tracking": (OrderTrackingArgs, order_tracking, "Check the status of an order by order ID."),
    "calculator": (CalculatorArgs, calculator, "Calculate an invoice total from line items and a tax rate."),
    "knowledge_search": (KnowledgeSearchArgs, knowledge_search, "Search company policy documents."),
    "ticket_creation": (TicketArgs, ticket_creation, "Create a customer support ticket."),
}


def openai_tool_specs() -> list[dict]:
    return [{"type": "function", "function": {"name": n, "description": d,
                                              "parameters": model.model_json_schema()}}
            for n, (model, _, d) in REGISTRY.items()]

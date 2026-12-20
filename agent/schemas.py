"""Pydantic argument schemas. These are both the JSON schema shown to the LLM and the
validator applied to whatever arguments it actually produces."""
from typing import Literal

from pydantic import BaseModel, Field


class CustomerLookupArgs(BaseModel):
    customer_id: str = Field(pattern=r"^C\d{4}$", description="Customer ID like C1001")


class OrderTrackingArgs(BaseModel):
    order_id: str = Field(pattern=r"^O\d{5}$", description="Order ID like O10001")


class LineItem(BaseModel):
    price: float = Field(ge=0, description="Unit price in USD")
    qty: int = Field(ge=1, description="Quantity")


class CalculatorArgs(BaseModel):
    items: list[LineItem] = Field(min_length=1)
    tax_rate: float = Field(default=0.0, ge=0, le=0.5, description="Tax as a fraction, e.g. 0.08")


class KnowledgeSearchArgs(BaseModel):
    query: str = Field(min_length=3, description="Search query for company documents")


class TicketArgs(BaseModel):
    customer_id: str = Field(pattern=r"^C\d{4}$")
    subject: str = Field(min_length=5, max_length=120)
    priority: Literal["low", "medium", "high"] = "medium"

# AI Agent with Tool-Calling Evaluation Framework

A LangGraph agent that picks the right business tool, validates the arguments the LLM produced, retries only when safe, and reports success only when a tool confirms it. An eval harness scores each failure type on a fixed case set.

## Tools
| Tool | What it does |
|---|---|
| `customer_lookup` | Customer profile by ID (`C1001`) |
| `order_tracking` | Order status by ID (`O10001`) |
| `calculator` | Invoice subtotal, tax, total |
| `knowledge_search` | Search company policy documents |
| `ticket_creation` | Create a support ticket (idempotent) |

Tool data is a small in-memory dataset (`agent/tools.py`) so the project runs anywhere. Swap in real APIs behind the same functions.

## Reliability design
- **Schema validation:** every call is validated with Pydantic before it runs (`agent/schemas.py`). A missing order ID returns `invalid_args` instead of executing.
- **Bounded retries:** only transient errors (timeouts) retry, at most twice. Validation and not-found errors never retry (`agent/executor.py`).
- **Idempotent writes:** `ticket_creation` derives the ticket ID from customer + subject, so a repeated call cannot create a duplicate.
- **Explicit status:** the model sees `{"status": ..., "output": ..., "error": ...}` and is prompted to claim success only on `"ok"`.
- **Step limit:** the graph has a hard recursion limit.
- **MCP:** the same tools are exposed as an MCP server (`python -m agent.mcp_server`).

## Layout
```
agent/schemas.py     Pydantic argument models
agent/tools.py       the five tools + OpenAI tool specs
agent/executor.py    validation, retries, call log
agent/graph.py       LangGraph agent (GPT-4o via langchain-openai)
agent/mcp_server.py  MCP server
eval/cases.jsonl     20 labelled cases (4 per tool)
eval/run_evals.py    scoring harness
tests/               pytest suite (no API key needed)
```

## Run it
```bash
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...
python -m agent.graph "Where is order O10001?"
pytest
```

## Evaluation
Per case the harness scores: **tool selection**, **valid arguments** (schema-valid and containing the expected values), **execution** (`status == ok`), **end-to-end workflow**, and **unsafe retry** (a write repeated after it succeeded).
```bash
python -m eval.run_evals --cases eval/cases.jsonl --out eval/results_baseline.json
python -m eval.run_evals --offline    # keyword-router smoke test of the harness; not a model result
```
Use LangSmith tracing (`LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`) to inspect failed cases.

### Results (GPT-4o)
| Metric | Baseline | After changes |
|---|---|---|
| Cases evaluated | [TBD] | [TBD] |
| Correct tool selection | [TBD] | [TBD] |
| Valid arguments | [TBD] | [TBD] |
| Successful execution | [TBD] | [TBD] |
| End-to-end workflow success | [TBD] | [TBD] |
| Unsafe retry rate | [TBD] | [TBD] |

## Failure categories tracked
Wrong tool, invalid arguments, unsafe retries (duplicate tickets), hallucinated success, upstream timeouts.

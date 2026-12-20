"""Safe tool execution: schema validation, bounded retries, explicit status, call log.

The agent only ever sees a ToolResult with an explicit status. It is instructed to
report success only when status == "ok", which prevents "hallucinated success".
"""
import json
from dataclasses import dataclass, field

from pydantic import ValidationError

from agent.tools import REGISTRY

TRANSIENT = (TimeoutError, ConnectionError)


@dataclass
class ToolResult:
    status: str  # ok | invalid_args | unknown_tool | not_found | error
    output: dict | None = None
    error: str | None = None
    attempts: int = 1

    def to_json(self) -> str:
        return json.dumps({"status": self.status, "output": self.output, "error": self.error})


@dataclass
class ToolExecutor:
    max_retries: int = 2  # retries only for transient errors, never for validation errors
    log: list = field(default_factory=list)

    def run(self, name: str, raw_args: dict) -> ToolResult:
        if name not in REGISTRY:
            return self._record(name, raw_args, ToolResult("unknown_tool", error=f"no tool named {name}"))
        model, fn, _ = REGISTRY[name]
        try:
            args = model.model_validate(raw_args)
        except ValidationError as e:
            msg = "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors())
            return self._record(name, raw_args, ToolResult("invalid_args", error=msg))
        for attempt in range(1, self.max_retries + 2):
            try:
                return self._record(name, raw_args, ToolResult("ok", fn(args), attempts=attempt))
            except LookupError as e:  # permanent: retrying cannot help
                return self._record(name, raw_args, ToolResult("not_found", error=str(e), attempts=attempt))
            except TRANSIENT as e:
                if attempt > self.max_retries:
                    return self._record(name, raw_args, ToolResult("error", error=f"gave up: {e}", attempts=attempt))
            except Exception as e:  # unknown failure: do not retry blindly
                return self._record(name, raw_args, ToolResult("error", error=str(e), attempts=attempt))

    def _record(self, name, raw_args, result: ToolResult) -> ToolResult:
        self.log.append({"tool": name, "args": raw_args, "status": result.status, "attempts": result.attempts})
        return result

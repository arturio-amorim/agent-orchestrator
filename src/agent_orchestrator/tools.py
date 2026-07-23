"""Tool registry with permission tiers.

Every tool an agent can call is registered here with a permission level:

- ``auto``   – safe, read-only; the agent may call it freely.
- ``review`` – side-effectful (sends, writes, spends); execution is held until
               a human approves, unless the agent has earned autonomy for it
               through consistently high eval scores (see orchestrator).

This mirrors how production agent platforms gate business actions behind
security / governance controls instead of trusting the model blindly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal

Permission = Literal["auto", "review"]


@dataclass
class Tool:
    name: str
    description: str
    fn: Callable[..., Any]
    permission: Permission = "auto"

    def __call__(self, **kwargs: Any) -> Any:
        return self.fn(**kwargs)


class ToolPermissionError(RuntimeError):
    """Raised when an agent tries to execute a 'review' tool without approval."""


@dataclass
class ToolRegistry:
    _tools: dict[str, Tool] = field(default_factory=dict)

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"duplicate tool: {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        return self._tools[name]

    def names(self) -> list[str]:
        return sorted(self._tools)

    def execute(self, name: str, approved: bool = False, **kwargs: Any) -> Any:
        tool = self.get(name)
        if tool.permission == "review" and not approved:
            raise ToolPermissionError(
                f"tool '{name}' requires human approval before execution"
            )
        return tool(**kwargs)


# --------------------------------------------------------------------------- demo tools
def _search_docs(query: str, corpus: dict[str, str] | None = None) -> list[str]:
    """Naive keyword search over an in-memory corpus (stand-in for a RAG store)."""
    corpus = corpus or DEMO_CORPUS
    q = query.lower()
    return [text for title, text in corpus.items() if q in title.lower() or q in text.lower()]


def _calculate(expression: str) -> float:
    """Safely evaluate a basic arithmetic expression."""
    allowed = set("0123456789+-*/(). %")
    if not set(expression) <= allowed:
        raise ValueError("only basic arithmetic is allowed")
    return float(eval(expression, {"__builtins__": {}}, {}))  # noqa: S307 - input sanitized above


def _send_report(recipient: str, body: str) -> str:
    """Pretend to send a report. Side-effectful => registered as 'review'."""
    return f"report sent to {recipient} ({len(body)} chars)"


DEMO_CORPUS = {
    "onboarding policy": "New clients must sign the data processing agreement before kickoff.",
    "pricing 2026": "Standard plan is $499/mo; enterprise pricing is custom.",
    "sla": "Production incidents: first response under 30 minutes, 24/7.",
}


def default_registry() -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(Tool("search_docs", "Search the internal knowledge base.", _search_docs, "auto"))
    reg.register(Tool("calculate", "Evaluate a basic arithmetic expression.", _calculate, "auto"))
    reg.register(Tool("send_report", "Send a report to a recipient.", _send_report, "review"))
    return reg

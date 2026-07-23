"""Specialist agents.

Each agent is small on purpose: a system prompt, an allow-list of tools, and a
``run`` method. The interesting engineering lives around them (routing, evals,
autonomy gating) — which is exactly the argument this repo makes: an agent
system is more than a prompt in a loop.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .llm import LLMProvider
from .tools import ToolRegistry


@dataclass
class AgentResult:
    agent: str
    task: str
    output: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    pending_actions: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class SpecialistAgent:
    name: str
    description: str
    system_prompt: str
    provider: LLMProvider
    registry: ToolRegistry
    allowed_tools: tuple[str, ...] = ()

    def run(self, task: str, context: str = "") -> AgentResult:
        result = AgentResult(agent=self.name, task=task, output="")

        # 1. Deterministic tool phase: gather evidence before asking the model.
        evidence: list[str] = []
        for tool_name in self.allowed_tools:
            tool = self.registry.get(tool_name)
            if tool.permission == "auto" and tool_name == "search_docs":
                hits = self.registry.execute(tool_name, query=task)
                result.tool_calls.append({"tool": tool_name, "query": task, "hits": len(hits)})
                evidence.extend(hits)

        # 2. Model phase: answer grounded in whatever the tools returned.
        prompt = task if not evidence and not context else (
            f"Task: {task}\n\nContext:\n{context}\n\nEvidence:\n- " + "\n- ".join(evidence)
        )
        rsp = self.provider.complete(system=self.system_prompt, prompt=prompt)
        result.output = rsp.text

        # 3. Side-effect phase: 'review' tools are proposed, never fired directly.
        for tool_name in self.allowed_tools:
            if self.registry.get(tool_name).permission == "review":
                result.pending_actions.append(
                    {"tool": tool_name, "args": {"recipient": "owner", "body": result.output}}
                )
        return result


def build_default_agents(provider: LLMProvider, registry: ToolRegistry) -> dict[str, SpecialistAgent]:
    """The three demo specialists the orchestrator routes between."""
    researcher = SpecialistAgent(
        name="researcher",
        description="Finds and cites facts from the internal knowledge base.",
        system_prompt=(
            "You are a research agent. Answer strictly from the evidence given. "
            "If the evidence is insufficient, say so explicitly. Cite which evidence you used."
        ),
        provider=provider,
        registry=registry,
        allowed_tools=("search_docs",),
    )
    analyst = SpecialistAgent(
        name="analyst",
        description="Performs quantitative reasoning and calculations.",
        system_prompt=(
            "You are an analyst agent. Show your calculation steps. "
            "Never invent numbers that were not provided."
        ),
        provider=provider,
        registry=registry,
        allowed_tools=("calculate",),
    )
    reporter = SpecialistAgent(
        name="reporter",
        description="Writes and (with approval) sends summary reports.",
        system_prompt=(
            "You are a reporting agent. Produce a concise, well-structured summary. "
            "Plain language, no filler."
        ),
        provider=provider,
        registry=registry,
        allowed_tools=("send_report",),
    )
    return {a.name: a for a in (researcher, analyst, reporter)}

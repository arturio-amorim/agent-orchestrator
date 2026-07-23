"""The orchestrator: routing, execution, eval, and the autonomy gate.

Flow per task:

    route -> specialist.run -> eval -> record score -> autonomy gate
                                                        |- autonomous: execute pending actions
                                                        |- otherwise:  hold for human approval

This is the pattern behind "evals gate what agents are allowed to do alone":
side-effectful actions only run automatically once the agent has earned trust,
and every decision is auditable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .agents import AgentResult, SpecialistAgent, build_default_agents
from .evals import EvalResult, ScoreTracker, full_eval
from .llm import LLMProvider
from .tools import ToolRegistry, default_registry

ROUTING_KEYWORDS = {
    "researcher": ("policy", "docs", "sla", "pricing", "what is", "find"),
    "analyst": ("calculate", "sum", "%", "how much", "average", "margin"),
    "reporter": ("report", "summary", "summarize", "email", "send"),
}


@dataclass
class TaskOutcome:
    result: AgentResult
    evaluation: EvalResult
    executed_actions: list[dict[str, Any]] = field(default_factory=list)
    held_actions: list[dict[str, Any]] = field(default_factory=list)
    autonomous: bool = False

    @property
    def needs_approval(self) -> bool:
        return bool(self.held_actions)


@dataclass
class Orchestrator:
    provider: LLMProvider
    registry: ToolRegistry = field(default_factory=default_registry)
    tracker: ScoreTracker = field(default_factory=ScoreTracker)
    audit_log: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.agents: dict[str, SpecialistAgent] = build_default_agents(self.provider, self.registry)

    # ------------------------------------------------------------------ routing
    def route(self, task: str) -> str:
        """Cheap deterministic routing first; LLM fallback for ambiguous tasks."""
        lowered = task.lower()
        scores = {
            name: sum(1 for kw in kws if kw in lowered)
            for name, kws in ROUTING_KEYWORDS.items()
        }
        best, hits = max(scores.items(), key=lambda kv: kv[1])
        if hits > 0:
            return best

        menu = "\n".join(f"- {a.name}: {a.description}" for a in self.agents.values())
        rsp = self.provider.complete(
            system="Route the task. Reply with exactly one agent name from the list.",
            prompt=f"Agents:\n{menu}\n\nTask: {task}\n\nAgent name:",
            max_tokens=8,
        )
        name = rsp.text.strip().lower()
        return name if name in self.agents else "researcher"

    # ---------------------------------------------------------------- execution
    def submit(self, task: str, context: str = "") -> TaskOutcome:
        agent_name = self.route(task)
        agent = self.agents[agent_name]
        result = agent.run(task, context=context)

        evaluation = full_eval(self.provider, task, result.output)
        self.tracker.record(agent_name, evaluation.score)

        outcome = TaskOutcome(result=result, evaluation=evaluation)
        outcome.autonomous = self.tracker.has_autonomy(agent_name)

        for action in result.pending_actions:
            if outcome.autonomous and not evaluation.failures:
                output = self.registry.execute(action["tool"], approved=True, **action["args"])
                outcome.executed_actions.append({**action, "output": output})
            else:
                outcome.held_actions.append(action)

        self.audit_log.append(
            {
                "task": task,
                "agent": agent_name,
                "score": evaluation.score,
                "autonomous": outcome.autonomous,
                "executed": len(outcome.executed_actions),
                "held": len(outcome.held_actions),
            }
        )
        return outcome

    # ----------------------------------------------------------------- approval
    def approve(self, outcome: TaskOutcome) -> TaskOutcome:
        """Human-in-the-loop: execute actions previously held for review."""
        for action in list(outcome.held_actions):
            output = self.registry.execute(action["tool"], approved=True, **action["args"])
            outcome.executed_actions.append({**action, "output": output})
            outcome.held_actions.remove(action)
        return outcome

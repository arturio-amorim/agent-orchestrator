"""Evaluation harness: heuristics + LLM-as-judge.

Scores in [0, 1]. The orchestrator consumes these scores to decide autonomy:
an agent whose recent outputs score consistently high earns the right to
execute side-effectful tools without a human in the loop; one that scores low
gets its actions held for review. Evals are not a report at the end of the
project — they are a control surface.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .llm import LLMProvider

BANNED_PHRASES = (
    "as an ai language model",
    "i cannot help with that",
    "lorem ipsum",
)

JUDGE_SYSTEM = (
    "You are a strict evaluator. Given a task and an answer, reply with only a "
    "number between 0 and 10 scoring correctness, groundedness, and completeness."
)


@dataclass
class EvalResult:
    task: str
    output: str
    heuristic_score: float
    judge_score: float | None = None
    failures: list[str] = field(default_factory=list)

    @property
    def score(self) -> float:
        if self.judge_score is None:
            return self.heuristic_score
        return 0.4 * self.heuristic_score + 0.6 * self.judge_score


def heuristic_eval(task: str, output: str) -> EvalResult:
    """Fast, deterministic checks that run on every single agent output."""
    failures: list[str] = []
    text = output.strip()

    if not text:
        failures.append("empty output")
    if len(text) < 20:
        failures.append("output too short to be useful")
    lowered = text.lower()
    for phrase in BANNED_PHRASES:
        if phrase in lowered:
            failures.append(f"banned phrase: {phrase!r}")
    # Unresolved template artifacts are a classic silent failure in LLM pipelines.
    if re.search(r"\{\{.*?\}\}|\[TODO\]", text):
        failures.append("unresolved template artifact")

    score = max(0.0, 1.0 - 0.34 * len(failures))
    return EvalResult(task=task, output=output, heuristic_score=round(score, 3), failures=failures)


def judge_eval(provider: LLMProvider, task: str, output: str) -> float:
    """LLM-as-judge score in [0, 1]. Provider-agnostic, so tests can mock it."""
    rsp = provider.complete(
        system=JUDGE_SYSTEM,
        prompt=f"Task:\n{task}\n\nAnswer:\n{output}\n\nScore (0-10):",
        max_tokens=8,
    )
    match = re.search(r"\d+(\.\d+)?", rsp.text)
    raw = float(match.group()) if match else 0.0
    return round(min(raw, 10.0) / 10.0, 3)


def full_eval(provider: LLMProvider, task: str, output: str) -> EvalResult:
    result = heuristic_eval(task, output)
    # Judge only what passed the cheap checks: saves tokens, and a hard
    # heuristic failure should never be rescued by a generous judge.
    if not result.failures:
        result.judge_score = judge_eval(provider, task, output)
    return result


@dataclass
class ScoreTracker:
    """Rolling per-agent eval history that backs the autonomy decision."""

    window: int = 5
    autonomy_threshold: float = 0.8
    _history: dict[str, list[float]] = field(default_factory=dict)

    def record(self, agent: str, score: float) -> None:
        self._history.setdefault(agent, []).append(score)

    def rolling_score(self, agent: str) -> float:
        scores = self._history.get(agent, [])[-self.window :]
        return round(sum(scores) / len(scores), 3) if scores else 0.0

    def has_autonomy(self, agent: str) -> bool:
        scores = self._history.get(agent, [])
        # Autonomy must be earned: a full window of history is required.
        return len(scores) >= self.window and self.rolling_score(agent) >= self.autonomy_threshold

"""End-to-end tests for routing, evals, and the autonomy gate.

Everything runs on MockProvider: no API keys, no network, deterministic.
"""

from agent_orchestrator import (
    MockProvider,
    Orchestrator,
    ScoreTracker,
    ToolPermissionError,
    default_registry,
    heuristic_eval,
    judge_eval,
)

GOOD_ANSWER = (
    "Based on the SLA evidence, production incidents get a first response in under "
    "30 minutes, 24/7. Source: internal SLA document."
)


def make_orchestrator(judge_score: str = "9") -> Orchestrator:
    provider = MockProvider(canned={"Score (0-10)": judge_score, "sla": GOOD_ANSWER})
    return Orchestrator(provider=provider)


# --------------------------------------------------------------------- routing
def test_routing_is_deterministic_for_keyword_matches():
    orch = make_orchestrator()
    assert orch.route("What does our SLA policy say?") == "researcher"
    assert orch.route("Calculate 12 * 7 for the margin") == "analyst"
    assert orch.route("Send the weekly report") == "reporter"


# ----------------------------------------------------------------------- evals
def test_heuristic_eval_flags_empty_and_banned_output():
    assert heuristic_eval("t", "").failures
    bad = heuristic_eval("t", "As an AI language model, I cannot help with that request.")
    assert any("banned" in f for f in bad.failures)


def test_heuristic_eval_passes_grounded_answer():
    result = heuristic_eval("t", GOOD_ANSWER)
    assert result.failures == []
    assert result.heuristic_score == 1.0


def test_judge_eval_parses_score():
    provider = MockProvider(canned={"Score (0-10)": "8"})
    assert judge_eval(provider, "task", "answer") == 0.8


# --------------------------------------------------------------- autonomy gate
def test_review_tool_blocked_without_approval():
    registry = default_registry()
    try:
        registry.execute("send_report", recipient="x", body="y")
        raise AssertionError("expected ToolPermissionError")
    except ToolPermissionError:
        pass


def test_side_effect_held_until_human_approval():
    orch = make_orchestrator()
    outcome = orch.submit("Summarize this week and send the report")
    assert outcome.needs_approval
    assert outcome.executed_actions == []

    orch.approve(outcome)
    assert not outcome.needs_approval
    assert outcome.executed_actions and "report sent" in outcome.executed_actions[0]["output"]


def test_autonomy_is_earned_after_consistent_high_scores():
    orch = make_orchestrator(judge_score="10")
    for _ in range(5):  # fill the rolling window with high scores
        orch.submit("Send the daily report")
    outcome = orch.submit("Send the daily report")
    assert outcome.autonomous
    assert outcome.executed_actions and not outcome.held_actions


def test_low_scores_never_earn_autonomy():
    tracker = ScoreTracker()
    for _ in range(10):
        tracker.record("reporter", 0.5)
    assert not tracker.has_autonomy("reporter")


# ------------------------------------------------------------------ audit trail
def test_every_submission_is_audited():
    orch = make_orchestrator()
    orch.submit("What is the pricing policy?")
    orch.submit("Send the report")
    assert len(orch.audit_log) == 2
    assert {"task", "agent", "score", "autonomous"} <= set(orch.audit_log[0])

"""Offline demo: run the full orchestration loop with the mock provider.

    python examples/run_demo.py

To run against Claude instead:

    export ANTHROPIC_API_KEY=...
    python examples/run_demo.py --provider anthropic
"""

import argparse

from agent_orchestrator import AnthropicProvider, MockProvider, Orchestrator


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", choices=["mock", "anthropic"], default="mock")
    args = parser.parse_args()

    provider = AnthropicProvider() if args.provider == "anthropic" else MockProvider(
        canned={"Score (0-10)": "9"}
    )
    orch = Orchestrator(provider=provider)

    tasks = [
        "What does the SLA policy say about incident response?",
        "Calculate 499 * 12 for the annual price",
        "Summarize the findings and send the report",
    ]
    for task in tasks:
        outcome = orch.submit(task)
        print(f"\n=== {task}")
        print(f" agent      : {outcome.result.agent}")
        print(f" score      : {outcome.evaluation.score}")
        print(f" output     : {outcome.result.output[:120]}")
        if outcome.needs_approval:
            print(f" HELD       : {outcome.held_actions} -> approving manually")
            orch.approve(outcome)
        print(f" executed   : {outcome.executed_actions}")

    print("\nAudit log:")
    for entry in orch.audit_log:
        print(" ", entry)


if __name__ == "__main__":
    main()

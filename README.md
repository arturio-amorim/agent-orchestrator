# agent-orchestrator

**Eval-gated multi-agent orchestration: agents earn autonomy through measured quality, they don't get it for free.**

Most agent demos are a prompt in a loop. Production agent systems have a harder problem: *when is an agent allowed to act without a human watching?* This repo implements one answer, end to end:

> Every agent output is evaluated (heuristics + LLM-as-judge). Side-effectful actions are held for human approval by default. An agent only earns autonomous execution after a full window of consistently high eval scores — and loses it when quality drops.

```
             ┌──────────────┐
   task ───► │ Orchestrator │──── route ────► researcher / analyst / reporter
             └──────┬───────┘                        │
                    │                          tools (permission-tiered)
                    ▼                                │
             ┌──────────────┐                        ▼
             │ Eval harness │ ◄──────────────── agent output
             │ heuristics + │
             │ LLM-as-judge │──── score ───► ScoreTracker (rolling window)
             └──────────────┘                        │
                                          ┌──────────┴──────────┐
                                          ▼                     ▼
                                   autonomy earned        autonomy not earned
                                   execute actions        hold for human approval
                                          │                     │
                                          └──────► audit log ◄──┘
```

## Why this design

- **Evals as a control surface, not a report.** Scores feed a rolling window per agent (`ScoreTracker`); crossing the threshold unlocks autonomous execution of `review`-tier tools. This is the "evals gate what agents are allowed to do alone" pattern used by production agent platforms.
- **Permission-tiered tools.** `auto` tools (read-only) run freely; `review` tools (send, write, spend) raise `ToolPermissionError` unless approved by a human or an agent with earned autonomy. Governance is enforced in the registry, not in the prompt.
- **Provider-agnostic.** One `LLMProvider` protocol with Anthropic (Claude), OpenAI, and a deterministic `MockProvider`. The entire test suite runs offline in CI, no API keys.
- **Audit trail.** Every submission logs agent, score, autonomy decision, and executed vs. held actions.

## Quickstart

```bash
pip install -e ".[dev]"
pytest                       # full suite, offline, no keys needed
python examples/run_demo.py  # offline demo with the mock provider
```

Against Claude:

```bash
pip install -e ".[anthropic]"
export ANTHROPIC_API_KEY=sk-...
python examples/run_demo.py --provider anthropic
```

## What to read first

| File | What it shows |
|---|---|
| `src/agent_orchestrator/orchestrator.py` | Routing, execution loop, autonomy gate, audit log |
| `src/agent_orchestrator/evals.py` | Heuristic checks, LLM-as-judge, rolling `ScoreTracker` |
| `src/agent_orchestrator/tools.py` | Permission-tiered tool registry (`auto` vs `review`) |
| `tests/test_orchestrator.py` | The autonomy lifecycle, tested end to end |

## Design decisions worth debating

- **Judge only what passes heuristics.** Cheap deterministic checks run on everything; the (paid) judge call only runs on outputs that survive them. A hard heuristic failure should never be rescued by a generous judge.
- **Autonomy requires a full window.** An agent with two great answers is not trusted; one with five consecutive scored tasks above 0.8 is. Trust is a property of history, not of a single output.
- **Deterministic routing first, LLM routing as fallback.** Keyword routing is free, fast, and predictable; the model is only consulted for genuinely ambiguous tasks.

## Roadmap

- [ ] Persistence for `ScoreTracker` and audit log (Postgres)
- [ ] MCP server exposing the orchestrator as a tool
- [ ] Structured outputs via Pydantic models per agent
- [ ] Prompt-injection screening on tool inputs (security gateway)

## License

MIT — Arturio Amorim Sobrinho · [linkedin.com/in/arturio-amorim](https://linkedin.com/in/arturio-amorim)

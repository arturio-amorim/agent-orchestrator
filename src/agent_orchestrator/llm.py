"""LLM provider abstraction.

The orchestrator never talks to a vendor SDK directly. Everything goes through
``LLMProvider`` so the same code runs against Anthropic, OpenAI, or the
deterministic ``MockProvider`` used in tests and CI (no API key, no network).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class LLMResponse:
    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0


class LLMProvider(Protocol):
    def complete(self, system: str, prompt: str, max_tokens: int = 1024) -> LLMResponse:
        """Return a completion for the given system + user prompt."""
        ...


@dataclass
class MockProvider:
    """Deterministic provider for tests, CI, and offline demos.

    ``canned`` maps a substring of the prompt to a fixed reply; if nothing
    matches, a structured echo is returned. Keeping this deterministic is what
    lets the eval harness and the autonomy gate be unit-tested.
    """

    canned: dict[str, str] = field(default_factory=dict)
    model: str = "mock-1"

    def complete(self, system: str, prompt: str, max_tokens: int = 1024) -> LLMResponse:
        for needle, reply in self.canned.items():
            if needle.lower() in prompt.lower():
                return LLMResponse(text=reply, model=self.model)
        return LLMResponse(text=f"[mock:{system[:24]}] {prompt[:200]}", model=self.model)


class AnthropicProvider:
    """Claude via the official SDK. Requires ANTHROPIC_API_KEY."""

    def __init__(self, model: str = "claude-sonnet-4-5", api_key: str | None = None):
        from anthropic import Anthropic  # lazy import: optional dependency

        self.model = model
        self._client = Anthropic(api_key=api_key or os.environ["ANTHROPIC_API_KEY"])

    def complete(self, system: str, prompt: str, max_tokens: int = 1024) -> LLMResponse:
        msg = self._client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": prompt}],
        )
        return LLMResponse(
            text="".join(b.text for b in msg.content if b.type == "text"),
            model=self.model,
            input_tokens=msg.usage.input_tokens,
            output_tokens=msg.usage.output_tokens,
        )


class OpenAIProvider:
    """GPT via the official SDK. Requires OPENAI_API_KEY."""

    def __init__(self, model: str = "gpt-4o", api_key: str | None = None):
        from openai import OpenAI  # lazy import: optional dependency

        self.model = model
        self._client = OpenAI(api_key=api_key or os.environ["OPENAI_API_KEY"])

    def complete(self, system: str, prompt: str, max_tokens: int = 1024) -> LLMResponse:
        rsp = self._client.chat.completions.create(
            model=self.model,
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        )
        usage = rsp.usage
        return LLMResponse(
            text=rsp.choices[0].message.content or "",
            model=self.model,
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
        )

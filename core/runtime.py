"""Deterministic offline ModelProvider, EffectHandler interfaces, and extensible runtime hooks."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable


class BaseModelProvider(ABC):
    """Abstract interface for plugging real LLMs or deterministic offline providers into Mnemo."""

    @abstractmethod
    def invoke(
        self,
        *,
        agent_name: str,
        method: str,
        prompt: str,
        context: dict[str, Any],
    ) -> Any:
        ...


@dataclass
class ProviderInvocation:
    agent_name: str
    method: str
    prompt: str
    context_summary: dict[str, Any]
    response: Any


class DeterministicOfflineProvider(BaseModelProvider):
    """Zero-network deterministic model provider for offline verification and tests.

    Records every live invocation (prompt, agent, method, response) so unit and E2E tests
    can verify:
    - Out-of-band provenance never leaks into prompts
    - Stripped blind-review fields never leak into prompts
    - Suspended workflows do NOT re-invoke completed agents on resume
    """

    def __init__(
        self,
        *,
        custom_responses: dict[tuple[str, str], Callable[[str, dict[str, Any]], Any]] | None = None,
    ) -> None:
        self.custom_responses = dict(custom_responses or {})
        self.call_log: list[ProviderInvocation] = []

    @property
    def invocation_count(self) -> int:
        return len(self.call_log)

    def count_for(self, agent_name: str, method: str | None = None) -> int:
        return sum(
            1
            for c in self.call_log
            if c.agent_name == agent_name and (method is None or c.method == method)
        )

    @property
    def last_prompt(self) -> str:
        return self.call_log[-1].prompt if self.call_log else ""

    def invoke(
        self,
        *,
        agent_name: str,
        method: str,
        prompt: str,
        context: dict[str, Any],
    ) -> Any:
        handler = self.custom_responses.get((agent_name, method))
        if handler is not None:
            resp = handler(prompt, context)
        elif method == "verify":
            snap_hash = str(context.get("state_hash", ""))[:12]
            resp = {
                "verdict": "approved",
                "reviewer": agent_name,
                "checked_hash": snap_hash,
                "notes": f"{agent_name} verified snapshot {snap_hash} under pinned rules",
            }
        elif method in ("propose", "draft"):
            goal = context.get("goal") or "task"
            resp = f"{agent_name}::proposal({goal})"
        else:
            snippet = prompt.splitlines()[0][:60] if prompt else "empty-view"
            resp = f"{agent_name}.{method}:ok[{snippet}]"

        self.call_log.append(
            ProviderInvocation(
                agent_name=agent_name,
                method=method,
                prompt=prompt,
                context_summary={
                    k: v
                    for k, v in context.items()
                    if k in ("state_version", "state_hash", "rule_version", "goal", "stripped_fields")
                },
                response=resp,
            )
        )
        return resp


class BaseEffectHandler(ABC):
    """Optional host handler for algebraic effects (AskHuman, EmitEvent, etc.)."""

    @abstractmethod
    def handle(self, effect: str, payload: Any) -> tuple[bool, Any]:
        """Return (handled, result). If handled is False, the VM suspends execution."""
        ...


@dataclass
class SyncEffectHandler(BaseEffectHandler):
    """Simple synchronous handler mapping effect names to callables."""

    handlers: dict[str, Callable[[Any], Any]] = field(default_factory=dict)
    emitted_events: list[dict[str, Any]] = field(default_factory=list)

    def handle(self, effect: str, payload: Any) -> tuple[bool, Any]:
        if effect in self.handlers:
            return True, self.handlers[effect](payload)
        if effect == "EmitEvent":
            self.emitted_events.append({"effect": effect, "payload": payload})
            return True, True
        return False, None

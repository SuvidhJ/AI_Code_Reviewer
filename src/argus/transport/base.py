"""Task dispatch abstraction (ADR-0001).

The orchestrator fans work out to reviewer agents through a ``TaskDispatcher``.
Two implementations exist:

* ``LocalDispatcher`` — in-process thread-pool fan-out (CLI, tests, demo).
* ``ArqDispatcher`` — one Redis queue per role, so each agent scales
  independently (``docker compose up --scale worker-security=3``).

Both consume ``Envelope[AgentTask]`` and return ``Envelope[AgentReport]``, so
the orchestrator is identical regardless of transport.
"""

from __future__ import annotations

from typing import Protocol

from ..schemas.review import AgentReport, AgentTask, Envelope


class AgentFactory(Protocol):
    """Builds the agent instance for a given role (so workers construct lazily)."""

    def __call__(self, role: str) -> AgentHandler: ...


class AgentHandler(Protocol):
    role: str

    def handle(self, envelope: Envelope[AgentTask]) -> Envelope[AgentReport]: ...


class TaskDispatcher(Protocol):
    def dispatch(self, tasks: list[Envelope[AgentTask]]) -> list[Envelope[AgentReport]]:
        """Run all tasks (order-independent) and return their reports."""

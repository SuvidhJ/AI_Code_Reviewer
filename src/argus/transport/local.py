"""In-process dispatcher: concurrent fan-out via a thread pool.

Agents are I/O-bound (LLM calls), so threads give real concurrency without a
broker. This is the default for the CLI, tests, and the offline demo.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor

from ..schemas.review import AgentReport, AgentTask, Envelope
from .base import AgentFactory

log = logging.getLogger(__name__)


class LocalDispatcher:
    def __init__(self, agent_factory: AgentFactory, max_workers: int = 4) -> None:
        self.agent_factory = agent_factory
        self.max_workers = max_workers

    def dispatch(self, tasks: list[Envelope[AgentTask]]) -> list[Envelope[AgentReport]]:
        if not tasks:
            return []
        with ThreadPoolExecutor(max_workers=min(self.max_workers, len(tasks))) as pool:
            return list(pool.map(self._run_one, tasks))

    def _run_one(self, envelope: Envelope[AgentTask]) -> Envelope[AgentReport]:
        role = envelope.payload.agent_role
        agent = self.agent_factory(role)
        try:
            return agent.handle(envelope)
        except Exception as exc:
            log.exception("Agent %s crashed", role)
            return Envelope[AgentReport](
                run_id=envelope.run_id,
                sender=role,
                recipient="orchestrator",
                payload=AgentReport(
                    task_id=envelope.payload.task_id,
                    run_id=envelope.run_id,
                    agent_role=role,
                    error=f"{type(exc).__name__}: {exc}",
                ),
            )

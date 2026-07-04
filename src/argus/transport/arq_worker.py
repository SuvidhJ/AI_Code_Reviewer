"""Arq/Redis transport for server mode (ADR-0001, ADR-0006).

One queue per agent role. The dispatcher enqueues a job on each role's queue and
awaits the reply; a worker started with ``ARGUS_WORKER_ROLES=security`` consumes
only ``argus:queue:security`` — so scaling one agent is literally running more of
its worker container.

This module is imported lazily (only when ``ARGUS_DISPATCHER=arq``); arq/redis
are not needed for the CLI, tests, or the offline demo.
"""

from __future__ import annotations

import asyncio
import logging

from ..config import Settings, get_settings
from ..schemas.review import AgentReport, AgentTask, Envelope

log = logging.getLogger(__name__)


def queue_name(role: str) -> str:
    return f"argus:queue:{role}"


# -- worker side -------------------------------------------------------------
async def review_task(ctx: dict, envelope_json: str) -> str:
    """Arq job function: run one agent on one task envelope."""
    factory = ctx["agent_factory"]
    envelope = Envelope[AgentTask].model_validate_json(envelope_json)
    role = envelope.payload.agent_role
    try:
        agent = factory(role)
        result = agent.handle(envelope)
    except Exception as exc:
        log.exception("arq agent %s failed", role)
        result = Envelope[AgentReport](
            run_id=envelope.run_id, sender=role, recipient="orchestrator",
            payload=AgentReport(task_id=envelope.payload.task_id, run_id=envelope.run_id, agent_role=role, error=str(exc)),
        )
    return result.model_dump_json()


def build_worker_settings(settings: Settings | None = None):
    """Construct an arq WorkerSettings for the roles this worker serves."""
    from arq import cron  # noqa: F401  (imported to validate arq present)
    from arq.connections import RedisSettings

    from ..agents.factory import ReviewAgentFactory

    settings = settings or get_settings()
    roles = settings.worker_roles or settings.enabled_agents

    async def on_startup(ctx: dict) -> None:
        ctx["agent_factory"] = ReviewAgentFactory(settings)
        log.info("Argus worker up; roles=%s", roles)

    class WorkerSettings:
        functions = (review_task,)
        redis_settings = RedisSettings.from_dsn(settings.redis_url)
        queue_name = f"argus:queue:{roles[0]}" if len(roles) == 1 else "argus:queue:all"
        on_startup = staticmethod(on_startup)
        max_jobs = 10

    return WorkerSettings


# -- dispatcher side ---------------------------------------------------------
class ArqDispatcher:
    """Enqueue one job per role and gather replies.

    Each role has its own queue so workers scale per role. Uses a fresh event
    loop per dispatch to stay usable from synchronous orchestrator code.
    """

    def __init__(self, settings: Settings, timeout: float = 300.0) -> None:
        self.settings = settings
        self.timeout = timeout

    def dispatch(self, tasks: list[Envelope[AgentTask]]) -> list[Envelope[AgentReport]]:
        return asyncio.run(self._dispatch_async(tasks))

    async def _dispatch_async(self, tasks: list[Envelope[AgentTask]]) -> list[Envelope[AgentReport]]:
        from arq import create_pool
        from arq.connections import RedisSettings

        pool = await create_pool(RedisSettings.from_dsn(self.settings.redis_url))
        try:
            jobs = []
            for env in tasks:
                role = env.payload.agent_role
                job = await pool.enqueue_job(
                    "review_task", env.model_dump_json(), _queue_name=queue_name(role)
                )
                jobs.append(job)
            results = []
            for job in jobs:
                raw = await job.result(timeout=self.timeout)
                results.append(Envelope[AgentReport].model_validate_json(raw))
            return results
        finally:
            await pool.aclose()

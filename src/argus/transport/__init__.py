from .base import AgentFactory, TaskDispatcher
from .local import LocalDispatcher


def build_dispatcher(settings, agent_factory):
    """Pick a dispatcher based on settings.dispatcher (local | arq)."""
    if settings.dispatcher == "arq":
        from .arq_worker import ArqDispatcher

        return ArqDispatcher(settings)
    return LocalDispatcher(agent_factory)


__all__ = ["AgentFactory", "LocalDispatcher", "TaskDispatcher", "build_dispatcher"]

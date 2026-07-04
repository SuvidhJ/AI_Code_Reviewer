"""Application assembly — construct the full pipeline from settings.

Shared by the CLI, the API, and the demo so wiring lives in exactly one place.
"""

from __future__ import annotations

from pathlib import Path

from .agents.factory import ReviewAgentFactory
from .agents.orchestrator import Orchestrator
from .config import Settings, get_settings
from .llm.base import BaseLLMClient
from .llm.factory import create_llm_client
from .memory import MemoryService
from .rag import Indexer
from .rag.embeddings import Embedder, build_embedder
from .rag.store import VectorStore, build_vector_store
from .schemas.feedback import FeedbackEvent
from .transport import build_dispatcher
from .transport.base import TaskDispatcher


class ArgusService:
    """Facade over the whole system: index, review, feedback, distill, stats."""

    def __init__(
        self,
        settings: Settings | None = None,
        llm_client: BaseLLMClient | None = None,
        vector_store: VectorStore | None = None,
        embedder: Embedder | None = None,
        dispatcher: TaskDispatcher | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.embedder = embedder or build_embedder(self.settings.embedder)
        self.vector_store = vector_store or build_vector_store(
            persist_dir=self.settings.data_dir / "chroma", url=self.settings.chroma_url
        )
        self.llm_client = llm_client or create_llm_client(self.settings)

        self.memory = MemoryService(
            self.settings, vector_store=self.vector_store, embedder=self.embedder
        )
        self.indexer = Indexer(self.settings, store=self.vector_store, embedder=self.embedder)
        self.agent_factory = ReviewAgentFactory(self.settings, client=self.llm_client)
        self.dispatcher = dispatcher or build_dispatcher(self.settings, self.agent_factory)
        self.orchestrator = Orchestrator(
            self.settings, self.dispatcher, self.memory, indexer=self.indexer
        )

    # -- operations ------------------------------------------------------------
    def index(self, repo_path: str | Path, repo_id: str | None = None):
        repo_path = Path(repo_path).resolve()
        rid = repo_id or repo_path.name
        return self.indexer.index_repo(repo_path, rid)

    def review(self, request):
        return self.orchestrator.review(request)

    def feedback(self, repo_id: str, event: FeedbackEvent) -> None:
        self.memory.record_feedback(repo_id, event, client=self.llm_client)

    def distill(self, repo_id: str) -> int:
        return self.memory.distill(repo_id, self.llm_client)

    def stats(self, repo_id: str) -> dict:
        return self.memory.stats(repo_id)

    def get_report(self, run_id: str):
        return self.memory.store.get_report(run_id)


def build_service(settings: Settings | None = None) -> ArgusService:
    return ArgusService(settings=settings)

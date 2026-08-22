"""Application assembly — construct the full pipeline from settings.

Shared by the CLI, the API, and the demo so wiring lives in exactly one place.
"""

from __future__ import annotations

from pathlib import Path

from .agents.factory import ReviewAgentFactory
from .agents.orchestrator import Orchestrator
from .agents.verifier import FindingVerifier
from .config import Settings, get_settings
from .ids import normalize_repo_id
from .llm.base import BaseLLMClient
from .llm.factory import create_llm_client
from .memory import MemoryService
from .rag import Indexer
from .rag.embeddings import Embedder, build_embedder
from .rag.store import VectorStore, build_vector_store
from .schemas.common import RunStatus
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
        verifier = None
        if self.settings.verify_findings:
            verifier = FindingVerifier(
                client=self.llm_client,
                system_prompt=self.agent_factory.registry.get(
                    "verifier", self.settings.prompt_version_for("verifier")
                ),
                threshold=self.settings.verify_threshold,
                max_output_tokens=self.settings.llm_max_output_tokens,
                max_rounds=self.settings.agent_max_rounds,
                max_requests_per_round=self.settings.agent_max_requests_per_round,
            )
        self.orchestrator = Orchestrator(
            self.settings, self.dispatcher, self.memory, indexer=self.indexer, verifier=verifier
        )

    # -- operations ------------------------------------------------------------
    # repo_id is normalized once here (and in Orchestrator.review, the other
    # entry point) so DB keys and vector-store collection names always agree.
    def resolve_repo_id(self, repo_path: str | Path, repo_id: str | None = None) -> str:
        return normalize_repo_id(repo_id or Path(repo_path).resolve().name)

    def index(self, repo_path: str | Path, repo_id: str | None = None):
        repo_path = Path(repo_path).resolve()
        return self.indexer.index_repo(repo_path, self.resolve_repo_id(repo_path, repo_id))

    def review(self, request):
        return self.orchestrator.review(request)

    def feedback(self, repo_id: str, event: FeedbackEvent) -> bool:
        return self.memory.record_feedback(
            normalize_repo_id(repo_id), event, client=self.llm_client
        )

    def distill(self, repo_id: str) -> int:
        return self.memory.distill(normalize_repo_id(repo_id), self.llm_client)

    def stats(self, repo_id: str) -> dict:
        return self.memory.stats(normalize_repo_id(repo_id))

    def reset(self, repo_id: str) -> None:
        """Erase the repo's learned memory and RAG index."""
        rid = normalize_repo_id(repo_id)
        self.memory.reset(rid)
        self.indexer.drop_index(rid)

    def get_report(self, run_id: str):
        return self.memory.store.get_report(run_id)

    # -- run tracking ----------------------------------------------------------
    # Durable so status survives a restart and is shared by every API worker.
    def create_run(self, run_id: str, repo_id: str, status: RunStatus) -> None:
        self.memory.store.create_run(run_id, normalize_repo_id(repo_id), status.value)

    def set_run_status(self, run_id: str, status: RunStatus) -> None:
        self.memory.store.set_run_status(run_id, status.value)

    def get_run_status(self, run_id: str) -> RunStatus | None:
        raw = self.memory.store.get_run_status(run_id)
        return RunStatus(raw) if raw else None


def build_service(settings: Settings | None = None) -> ArgusService:
    return ArgusService(settings=settings)

"""Arq worker entrypoint.

Run with:  arq argus.worker.WorkerSettings
Configure the (single) role via ARGUS_WORKER_ROLES, e.g. ARGUS_WORKER_ROLES=security.
"""

from .transport.arq_worker import build_worker_settings

WorkerSettings = build_worker_settings()

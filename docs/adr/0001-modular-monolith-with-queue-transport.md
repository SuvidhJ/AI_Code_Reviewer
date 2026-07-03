# ADR-0001: Modular monolith with pluggable queue transport

**Status:** Accepted · 2026-07-03

## Context
The system needs multiple agents with independent scaling and per-agent prompt
iteration, but must be buildable, debuggable, and demo-able by a small team on one
machine. Candidates: microservice-per-agent, monolith with logical agents + queue
workers, single-process monolith only.

## Decision
One Python package and one Docker image. Agents are stateless logical components
behind an `Agent` protocol; all inter-component traffic uses versioned Pydantic
`Envelope[T]` contracts. A `TaskDispatcher` abstraction has two implementations:
in-process (`LocalDispatcher`, default) and arq/Redis with one named queue per agent
role. Scaling agent X = running more replicas of the same image configured with
`ARGUS_WORKER_ROLES=X`.

## Consequences
- Independent scaling is real (per-role queues, `--scale worker-security=3`) without
  microservice operational overhead.
- Contracts are identical in both transports, so tests exercise real message shapes
  with zero infrastructure.
- Trade-off: no process/language isolation between agents; a shared bad deploy affects
  all roles. Accepted for v1; the JSON envelope contract is the extraction seam if an
  agent ever needs to become a separate service.

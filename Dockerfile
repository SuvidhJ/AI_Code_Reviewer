# Argus — multi-stage, lean image (no torch, no model weights baked in).
FROM python:3.12-slim AS builder

WORKDIR /build
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir --prefix=/install .

FROM python:3.12-slim

LABEL org.opencontainers.image.title="Argus" \
      org.opencontainers.image.description="Multi-agent AI code review with AST analysis, RAG, and feedback-learning memory"

RUN useradd --create-home --uid 1000 argus \
    && mkdir -p /data /app \
    && chown -R argus:argus /data /app

COPY --from=builder /install /usr/local
WORKDIR /app
COPY --chown=argus:argus prompts ./prompts
COPY --chown=argus:argus examples ./examples

ENV PYTHONUNBUFFERED=1 \
    ARGUS_PROMPTS_DIR=/app/prompts \
    ARGUS_DATA_DIR=/data

USER argus
VOLUME /data
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
    CMD python -c "import httpx; httpx.get('http://localhost:8000/healthz', timeout=2).raise_for_status()" || exit 1

CMD ["uvicorn", "argus.api.server:app", "--host", "0.0.0.0", "--port", "8000"]

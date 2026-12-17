FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    PATH="/app/.venv/bin:$PATH" \
    FASTEMBED_CACHE_PATH=/root/.cache/fastembed \
    HF_HOME=/root/.cache/huggingface

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml uv.lock README.md alembic.ini ./
RUN uv sync --frozen --no-dev --no-cache --no-install-project

COPY alembic ./alembic
COPY src ./src
RUN uv sync --frozen --no-dev --no-cache

RUN mkdir -p /app/data/raw/uploads /root/.cache/fastembed /root/.cache/huggingface

# Pre-bake FastEmbed ONNX models into the image for fast serverless cold starts (e.g., Cloud Run)
ARG PREBAKE_MODELS=true
RUN if [ "$PREBAKE_MODELS" = "true" ]; then \
      python -c "from fastembed import TextEmbedding, SparseTextEmbedding; from fastembed.rerank.cross_encoder import TextCrossEncoder; TextEmbedding('BAAI/bge-small-en-v1.5'); SparseTextEmbedding('Qdrant/bm25'); TextCrossEncoder('BAAI/bge-reranker-base')"; \
    fi

EXPOSE 8000

CMD ["sh", "-c", "alembic upgrade head && uvicorn hybrid_rag.api.app:app --host 0.0.0.0 --port ${PORT:-8000}"]

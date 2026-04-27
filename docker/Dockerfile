# ─────────────────────────────────────────────────────────────────────────────
# MultiModal Assistant — Production Dockerfile
# Build:  docker build -f docker/Dockerfile -t multimodal-assistant .
# ─────────────────────────────────────────────────────────────────────────────

# Stage 1: Build dependencies
FROM python:3.11-slim AS builder
WORKDIR /build
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ libglib2.0-0 libsm6 libxext6 libxrender-dev libgomp1 git curl \
    && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml README.md ./
COPY src/ src/
RUN pip install --no-cache-dir --prefix=/install ".[ui,openai,clip]"

# Stage 2: Runtime image
FROM python:3.11-slim AS runtime
LABEL org.opencontainers.image.title="MultiModal Assistant"
LABEL org.opencontainers.image.licenses="Apache-2.0"
RUN addgroup --system mmassist && adduser --system --ingroup mmassist mmassist
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libsm6 libxext6 libxrender1 libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*
COPY --from=builder /install /usr/local
WORKDIR /app
COPY src/ src/
COPY app/ app/
COPY configs/ configs/
RUN mkdir -p /app/weights && chown mmassist:mmassist /app/weights
USER mmassist
EXPOSE 8000 7860
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/v1/health || exit 1
CMD ["uvicorn", "multimodal_assistant.api.app:app", "--host", "0.0.0.0", "--port", "8000"]

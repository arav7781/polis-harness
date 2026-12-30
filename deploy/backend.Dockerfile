# syntax=docker/dockerfile:1
# Polis Studio backend (FastAPI). Build from the repository root:
#   docker build -f deploy/backend.Dockerfile -t polis-backend .
# Settings come from environment variables; see deploy/README.md.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app \
    POLIS_DATA_DIR=/data

WORKDIR /app

# Dependencies first, so code changes don't reinstall them.
COPY pyproject.toml README.md ./
COPY polis ./polis
# The "studio" extra holds the web server dependencies; fastapi and uvicorn are
# also named here so the image works even before that extra exists.
RUN pip install ".[studio]" "fastapi>=0.110" "uvicorn>=0.29"

# A fixed, unprivileged user. Volumes and Kubernetes fsGroup use uid/gid 10001.
RUN groupadd --system --gid 10001 polis \
 && useradd --system --uid 10001 --gid polis --home-dir /app --shell /usr/sbin/nologin polis \
 && mkdir -p /data \
 && chown polis:polis /data

USER 10001:10001
VOLUME ["/data"]
EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/api/health', timeout=4)"]

CMD ["python", "-m", "polis.studio.server", "--host", "0.0.0.0", "--port", "8080"]

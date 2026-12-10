# syntax=docker/dockerfile:1
# Multi-arch (linux/amd64 and linux/arm64): python:3.12-slim and the
# pure-wheel/manylinux dependencies (asyncpg, uvloop, httptools, ...) all
# ship prebuilt wheels for both, so no compiler is needed in either stage.

# ---- builder: install the package and its dependencies into a venv ----
FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

WORKDIR /build
COPY pyproject.toml ./
COPY routeguard ./routeguard
RUN pip install --no-cache-dir .

# ---- runtime ----
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH=/opt/venv/bin:$PATH

RUN groupadd --system --gid 10001 routeguard \
 && useradd --system --uid 10001 --gid routeguard \
        --home-dir /app --shell /usr/sbin/nologin routeguard

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
# Config files are read at startup (ROUTEGUARD_CONFIG defaults to config.yaml).
COPY config.yaml config.mock.yaml ./

USER 10001:10001

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).status == 200 else 1)"

# --workers 1: circuit breakers and the 429-log throttle live in process memory, so several
# workers would each keep their own breaker state. Rate limits and cache are in Redis either way.
CMD ["uvicorn", "routeguard.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--workers", "1"]

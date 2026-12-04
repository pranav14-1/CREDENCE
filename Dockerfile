# syntax=docker/dockerfile:1
# Reproducible build: the base images are pinned by digest and Python deps are
# installed strictly from uv.lock (--frozen: fail rather than re-resolve).

ARG PYTHON_IMAGE=python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
ARG LIBGOMP_VERSION=14.2.0-19
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.11.6@sha256:b1e699368d24c57cda93c338a57a8c5a119009ba809305cc8e86986d4a006754

FROM ${UV_IMAGE} AS uv

# ---------------------------------------------------------------- builder ---
FROM ${PYTHON_IMAGE} AS builder
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PYTHON=/usr/local/bin/python3.12
WORKDIR /app

# Dependencies first, in their own layer, so code edits don't reinstall them.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev --no-editable

# ---------------------------------------------------------------- runtime ---
FROM ${PYTHON_IMAGE} AS runtime
ARG LIBGOMP_VERSION
# libgomp: OpenMP runtime that LightGBM needs.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1=${LIBGOMP_VERSION} \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --create-home --uid 10001 app
WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONHASHSEED=0 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
USER app
ENTRYPOINT ["bondval"]
CMD ["run", "--out", "/app/out"]

# ------------------------------------------------------------------- test ---
FROM builder AS test
ARG LIBGOMP_VERSION
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1=${LIBGOMP_VERSION} \
 && rm -rf /var/lib/apt/lists/*
RUN uv sync --frozen
COPY tests ./tests
ENV PATH="/app/.venv/bin:${PATH}" PYTHONHASHSEED=0 HYPOTHESIS_PROFILE=ci
CMD ["pytest", "-p", "no:cacheprovider"]

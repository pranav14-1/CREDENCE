# syntax=docker/dockerfile:1
# Reproducible build: the base images are pinned by digest and Python deps are
# installed strictly from uv.lock (--frozen: fail rather than re-resolve).

ARG PYTHON_IMAGE=python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
# libgomp (the OpenMP runtime LightGBM needs) is fetched as one pinned .deb and verified
# by SHA-256. That matches Debian's signed index, and skips the 10 MB `apt-get update`.
ARG LIBGOMP_DEB=https://deb.debian.org/debian/pool/main/g/gcc-14/libgomp1_14.2.0-19_amd64.deb
ARG LIBGOMP_SHA256=72b7a1a33c48f3195efeb044111b34ae684b1e640bb6495c832443b798601cd5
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

# Dependencies first, from the lockfile alone, so code or docs edits never reinstall them.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev --no-editable

# ---------------------------------------------------------------- runtime ---
FROM ${PYTHON_IMAGE} AS runtime
ARG LIBGOMP_DEB
ARG LIBGOMP_SHA256
ADD ${LIBGOMP_DEB} /tmp/libgomp.deb
RUN echo "${LIBGOMP_SHA256}  /tmp/libgomp.deb" | sha256sum -c - \
 && dpkg -i /tmp/libgomp.deb \
 && rm /tmp/libgomp.deb \
 && useradd --create-home --uid 10001 app
WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONHASHSEED=0 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
USER app
ENTRYPOINT ["credence"]
CMD ["run", "--out", "/app/out"]

# ------------------------------------------------------------------- test ---
FROM builder AS test
ARG LIBGOMP_DEB
ARG LIBGOMP_SHA256
ADD ${LIBGOMP_DEB} /tmp/libgomp.deb
RUN echo "${LIBGOMP_SHA256}  /tmp/libgomp.deb" | sha256sum -c - \
 && dpkg -i /tmp/libgomp.deb \
 && rm /tmp/libgomp.deb
RUN uv sync --frozen
COPY tests ./tests
ENV PATH="/app/.venv/bin:${PATH}" PYTHONHASHSEED=0 HYPOTHESIS_PROFILE=ci
CMD ["pytest", "-p", "no:cacheprovider"]

# ---------------------------------------------------------------- default ---
# The last stage is what a plain `docker build .` produces, so it must be the app, not
# the test runner. `make run` targets `runtime` directly and never builds the test stage.
FROM runtime AS app

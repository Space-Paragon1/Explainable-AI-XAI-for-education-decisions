# syntax=docker/dockerfile:1
# XAI-ED image: the package, the REST API with the web app, and the dashboard, from the lock files.
#
#   docker build -t xai-ed --build-arg GIT_COMMIT=$(git rev-parse HEAD) .
#   docker compose up            # pipeline (once) -> web app and API on :8000, dashboard on :8501

FROM node:24-slim AS web

WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN --mount=type=cache,target=/root/.npm npm ci
COPY web ./
RUN npm run build


FROM python:3.12-slim AS app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    MPLBACKEND=Agg

# libgomp1: OpenMP runtime for XGBoost and LightGBM. make: the cached pipeline.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 make \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.13.16 /uv /usr/local/bin/uv

WORKDIR /app

# Dependencies first (cached unless pyproject.toml or uv.lock change)
COPY pyproject.toml uv.lock LICENSE ./
COPY docs/package.md ./docs/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --all-extras --no-install-project

# Then the project itself
COPY src ./src
COPY ui ./ui
COPY app.py dashboard.py Makefile ./
COPY .streamlit ./.streamlit
COPY data ./data
COPY --from=web /web/dist ./web/dist
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --all-extras

ENV PATH="/app/.venv/bin:$PATH" \
    XAI_ED_DATA_DIR=/app/data \
    XAI_ED_OUTPUTS_DIR=/app/outputs

RUN useradd --create-home --uid 1000 xai \
    && mkdir -p /app/outputs \
    && chown -R xai:xai /app/outputs /app/data
USER xai

# Provenance for model manifests, since .git is not copied in:
#   docker build --build-arg GIT_COMMIT=$(git rev-parse HEAD) .
ARG GIT_COMMIT=""
ENV XAI_ED_GIT_COMMIT=$GIT_COMMIT

EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz')" || exit 1

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]

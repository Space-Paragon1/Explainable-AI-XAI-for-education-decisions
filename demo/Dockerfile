# A public demonstration on simulated students: the web app and the API, open to everybody,
# saving nothing. Made for a Docker Space on Hugging Face, and works anywhere Docker does:
#
#   docker build -t xai-ed-demo demo && docker run --rm -p 7860:7860 xai-ed-demo
#
# It fetches the code itself, so a Space needs only this file and README.md. REF is a branch,
# a tag or a commit; name a release there, so that the demonstration changes when you say so.

FROM python:3.12-slim AS source
ARG REF=master
RUN apt-get update && apt-get install -y --no-install-recommends git
RUN git init -q /src \
    && cd /src \
    && git fetch -q --depth 1 https://github.com/Space-Paragon1/Explainable-AI-XAI-for-education-decisions.git "$REF" \
    && git checkout -q FETCH_HEAD \
    && git rev-parse HEAD > COMMIT


FROM node:24-slim AS web
WORKDIR /web
COPY --from=source /src/web ./
RUN npm ci && npm run build


FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 UV_PYTHON_DOWNLOADS=never MPLBACKEND=Agg
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 make \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 xai
COPY --from=ghcr.io/astral-sh/uv:0.13.16 /uv /usr/local/bin/uv
COPY --from=source --chown=xai /src /app
WORKDIR /app
RUN chown xai /app
USER xai
RUN uv sync --locked --no-dev --all-extras --no-cache
COPY --from=web --chown=xai /web/dist ./web/dist
ENV PATH="/app/.venv/bin:$PATH"

# The class, its models and a few invented decisions are made here, once
RUN export XAI_ED_GIT_COMMIT="$(cat COMMIT)" \
    && set -a && . demo/settings.env && set +a \
    && make all \
    && python demo/fill.py

ENV XAI_ED_DEMO=true XAI_ED_N_STUDENTS=1000 XAI_ED_ADVISOR_CAPACITY=8 \
    # Visitors come through one proxy and count as one, so the limit is for all of them together
    XAI_ED_RATE_LIMIT_PER_MINUTE=3000
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/healthz')" || exit 1
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860", "--no-access-log"]

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_CACHE_DIR=/tmp/uv-cache
WORKDIR /app

RUN useradd --create-home --uid 10001 appuser \
    && pip install --no-cache-dir uv==0.12.19

COPY pyproject.toml uv.lock README.md ./
COPY --chown=appuser:appuser . .
RUN uv sync --locked --no-dev --extra serving

USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)" || exit 1

CMD ["uv", "run", "--no-sync", "uvicorn", "src.serving:app", "--host", "0.0.0.0", "--port", "8000"]

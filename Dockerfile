FROM python:3.12-slim

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    ISSUEMEMORY_DATA=/app/data \
    ISSUEMEMORY_EMBEDDER=hashing \
    PORT=8100

RUN useradd --create-home --uid 1000 app
WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install .

# Demo corpus: 600 public DXVK / vkd3d-proton issues. Build the index at image build time.
COPY demo/issues.jsonl /app/data/issues.jsonl
RUN issuememory --data /app/data index && chown -R app:app /app/data

USER app
EXPOSE 8100
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/healthz')"
CMD ["sh", "-c", "uvicorn issuememory.app:app --host 0.0.0.0 --port ${PORT}"]

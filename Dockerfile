# RAG PDF Chat: production image with sign-in, served by Gunicorn.
#
#   docker compose up -d --build                        # see docker-compose.yml
#   docker compose exec app rag-pdf users add alice     # create an account
#
# Needs about 2 GB of RAM at run time (embedding model, reranker, torch).

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/opt/models

WORKDIR /app

COPY requirements.txt .
# CPU-only torch first, at the version requirements.txt pins: the default wheel bundles
# ~2 GB of CUDA libraries this image never uses. The next step then keeps this build.
RUN pip install "$(grep -E '^torch==' requirements.txt)" \
        --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements.txt

COPY pyproject.toml README.md ./
COPY rag_pdf ./rag_pdf
RUN pip install --no-deps .

# Download the embedding model and reranker at build time, so the container starts
# without network access to Hugging Face and the first question is not slowed by it.
RUN python -c "from sentence_transformers import CrossEncoder, SentenceTransformer; \
SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); \
CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"
ENV HF_HUB_OFFLINE=1

# Run as an unprivileged user; everything it writes lives on the /data volume.
RUN useradd --system --uid 10001 --home-dir /data --shell /usr/sbin/nologin app \
    && mkdir -p /data \
    && chown -R app:app /data /opt/models
USER app

ENV RAG_WEB_AUTH=true \
    RAG_WEB_DATA_DIR=/data/documents \
    RAG_WEB_USERS_DB=/data/users.db \
    RAG_WEB_CONVERSATIONS_DB=/data/conversations.db \
    RAG_CACHE_DIR=/data/index-cache \
    RAG_LOG_LEVEL=INFO \
    RAG_LOG_FORMAT=json

VOLUME ["/data"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4)"

# One worker process on purpose: conversations, document indexes and rate limits live
# in memory, and the models are loaded once. Threads serve concurrent users; answers
# stream for up to a minute, so the timeout is generous.
CMD ["gunicorn", "rag_pdf.web.wsgi:app", \
     "--bind", "0.0.0.0:8000", \
     "--workers", "1", \
     "--worker-class", "gthread", \
     "--threads", "16", \
     "--timeout", "180", \
     "--graceful-timeout", "30", \
     "--access-logfile", "-"]

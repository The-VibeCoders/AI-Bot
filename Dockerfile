# Lightweight CPU image (chat, RAG, web, PDF generation, coding agent)
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DOREMON_HOST=0.0.0.0 \
    DOREMON_PORT=8000 \
    DOREMON_ENABLED_MODULES=chat,website_bot,rag,web,pdf_gen,coding_agent \
    DOREMON_LOG_FORMAT=json

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY app ./app
COPY static ./static
COPY cli.py ./cli.py

RUN pip install --no-cache-dir --upgrade pip && pip install --no-cache-dir ".[rag,crawler,web,pdf_gen]" \
 && mkdir -p /app/data /app/uploads /app/chroma_db /app/images /app/pdfs /app/static/thumbnails

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python -c "import os, urllib.request; port = os.getenv('PORT', os.getenv('DOREMON_PORT', '8000')); urllib.request.urlopen(f'http://127.0.0.1:{port}/ready')" || exit 1

CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]

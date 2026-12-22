# Lightweight CPU image (chat, RAG, web, PDF generation, coding agent)
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DOREMON_HOST=0.0.0.0 \
    DOREMON_PORT=8000 \
    DOREMON_ENABLED_MODULES=chat,rag,web,pdf_gen,coding_agent \
    DOREMON_LOG_FORMAT=json

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
RUN pip install --no-cache-dir --upgrade pip && pip install --no-cache-dir ".[rag]"

COPY app ./app
COPY static ./static
COPY cli.py ./cli.py

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

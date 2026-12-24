FROM python:3.12-slim

WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . /srv/website_bot

ENV WEBSITE_BOT_HOST=0.0.0.0 \
    PORT=8100 \
    WEBSITE_BOT_AUTH_REQUIRED=true \
    WEBSITE_BOT_COOKIE_SECURE=true \
    WEBSITE_BOT_DATA_DIR=/srv/data

VOLUME ["/srv/data"]
EXPOSE 8100

CMD ["sh", "-c", "python -m uvicorn website_bot.main:app --host 0.0.0.0 --port ${PORT:-8100} --proxy-headers"]

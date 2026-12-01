FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr tesseract-ocr-ind tesseract-ocr-eng poppler-utils \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt requirements-ml.txt ./
RUN pip install --no-cache-dir -r requirements-ml.txt
COPY wargaku_bot ./wargaku_bot
COPY eval ./eval

# Data (korpus, indeks, log) dipasang sebagai volume: -v ./data:/app/data
ENV BOT_DATA_DIR=/app/data
EXPOSE 8100
CMD ["uvicorn", "wargaku_bot.api:app_factory", "--factory", "--host", "0.0.0.0", "--port", "8100"]

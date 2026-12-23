FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TESSERACT_CMD=/usr/bin/tesseract

# Tesseract gives the scan-to-import feature fast local OCR on the server.
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Build the seeded demo database, trained forecaster, and collected static
# files into the image so the container starts ready to serve.
RUN python manage.py migrate \
    && python manage.py seed_data \
    && python manage.py simulate --seed 42 \
    && python manage.py forecast \
    && python manage.py collectstatic --noinput

EXPOSE 8000

# Shell form so Render's $PORT is expanded at runtime.
CMD gunicorn nourishlink.wsgi:application --bind 0.0.0.0:${PORT:-8000} --workers 1 --threads 4 --timeout 300

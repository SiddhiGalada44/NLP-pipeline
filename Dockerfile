# Single Dockerfile used by both the pipeline service and the Flask API.
# The CMD is overridden per service in docker-compose.yml.

FROM python:3.11-slim

# System deps for psycopg2 and spaCy
RUN apt-get update && apt-get install -y --no-install-recommends \
      gcc \
      libpq-dev \
      curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download spaCy model (pinned to match spaCy 3.7.x)
RUN pip install --no-cache-dir \
    https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.7.1/en_core_web_sm-3.7.1-py3-none-any.whl

# Copy source
COPY data/      ./data/
COPY pipeline/  ./pipeline/
COPY api/       ./api/
COPY .env       .env

# Default: start the Flask API
# (pipeline service overrides this in docker-compose.yml)
CMD ["python", "api/app.py"]

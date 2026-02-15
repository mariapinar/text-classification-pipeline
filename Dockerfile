# Optional Docker setup for reproducible training/inference
# syntax=docker/dockerfile:1
FROM python:3.11-slim

# Environment settings for clean, reproducible runs
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1

WORKDIR /app

# System deps (common for pandas/openpyxl + matplotlib)
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies (cached layer)
COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip && pip install -r requirements.txt

# Copy project files
COPY . /app

# Create runtime directories
RUN mkdir -p /app/artifacts /app/mlruns /app/.cache/huggingface

# Default command (reviewer-friendly)
CMD ["python", "-m", "train_pipeline", "--help"]

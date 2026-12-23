# linux/arm64 CPU-only container for Raspberry Pi 5 (Debian / python:3.11-slim)
# Build: docker buildx build --platform linux/arm64 -f docker/Dockerfile -t chatty-cv-solution:latest --load .
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/tmp \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    ORT_DISABLE_TELEMETRY=1 \
    NUMBA_CACHE_DIR=/tmp \
    MPLCONFIGDIR=/tmp

# Minimal runtime system deps (ffmpeg for ASD video/audio decoding, libgomp1 for ORT/OpenCV)
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        libgomp1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY docker/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt && rm -f /tmp/requirements.txt

COPY solution /solution
RUN chmod +x /solution/run

WORKDIR /solution

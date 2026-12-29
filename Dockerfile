# syntax=docker/dockerfile:1
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# ffmpeg/ffprobe are runtime requirements (see README "Requirements").
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

# Model weights are deliberately NOT copied into the image; mount them
# read-only at /models (see README "Run with Docker").
RUN groupadd --gid 10001 depthreel \
    && useradd --uid 10001 --gid 10001 --create-home depthreel \
    && mkdir -p /input /output /models \
    && chown -R depthreel:depthreel /input /output /models
USER 10001
WORKDIR /work

ENTRYPOINT ["depthreel"]
CMD ["--help"]

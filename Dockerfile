# F1 Apex Intelligence - CPU image (not tested on the development machine: Docker unavailable there)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    APEX_APP__HOST=0.0.0.0 APEX_APP__PORT=8050
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
COPY docs ./docs
COPY *.md ./
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install -e ".[dl,nlp]"
VOLUME ["/app/data"]
EXPOSE 8050
CMD ["python", "-m", "apex", "serve"]

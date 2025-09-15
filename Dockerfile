FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    build-essential \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --upgrade pip setuptools

COPY requirements.txt .
RUN pip3 install -r requirements.txt

# Set environment variables for ColPali
ARG COLPALI_MODEL_NAME=vidore/colqwen2-v1.0
ARG TRUST_REMOTE_CODE=false
ENV COLPALI_MODEL_NAME=${COLPALI_MODEL_NAME}
ENV TRUST_REMOTE_CODE=${TRUST_REMOTE_CODE}

# Download ColPali model
COPY download.py .
RUN python download.py

# Copy application code
COPY . .

# Expose port
EXPOSE 8080

# Health check
HEALTHCHECK --interval=30s --timeout=30s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8080/.well-known/live || exit 1

ENTRYPOINT ["/bin/sh", "-c"]
CMD ["uvicorn app:app --host 0.0.0.0 --port 8080"]

# Serving image for the agent API. Runs as a non-root user.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY data ./data

RUN useradd --create-home --uid 10001 appuser && mkdir -p /app/artifacts && chown appuser /app/artifacts
USER appuser

ENV PYTHONPATH=/app/src \
    AML_DOCS_DIR=/app/data/docs \
    AML_INTENT_CSV=/app/data/intents.csv \
    AML_ARTIFACTS_DIR=/app/artifacts

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/health').status == 200 else 1)"

CMD ["uvicorn", "aml.serve.api:app", "--host", "0.0.0.0", "--port", "8000"]

# One image for both the API and the Streamlit UI (start.sh picks which, from $SERVICE).
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app ./app
COPY ui ./ui
COPY .streamlit ./.streamlit
COPY evals ./evals
COPY start.sh ./start.sh
# Documents are not baked into the image: docker-compose mounts ./data, and a cloud
# deployment ingests straight into its database. That keeps the image small.

# /data holds the reranker model cache; it's a volume so the model downloads only once.
RUN useradd --create-home --uid 10001 appuser && mkdir -p /data/models /app/data \
    && chown -R appuser /data /app/evals /app/data && sed -i 's/\r$//' start.sh
USER appuser

EXPOSE 8000 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os,sys,urllib.request as u; ui=os.getenv('SERVICE')=='ui'; port=os.getenv('PORT') or ('8501' if ui else '8000'); path='/_stcore/health' if ui else '/health'; sys.exit(0 if u.urlopen(f'http://127.0.0.1:{port}{path}').status==200 else 1)"

CMD ["sh", "start.sh"]

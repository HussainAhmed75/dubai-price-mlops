# One Dockerfile, three images:  --target pipeline | api | app
ARG BASE_IMAGE=python:3.12-slim

# ---------------------------------------------------------------- base
FROM ${BASE_IMAGE} AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DUBAI_HOME=/app \
    DUBAI_ARTIFACTS=/app/artifacts \
    DUBAI_PROCESSED_FILE=/app/artifacts/data/features.parquet \
    PYTHONPATH=/app/src:/app \
    GIT_PYTHON_REFRESH=quiet \
    MLFLOW_DISABLE_AGENT_HINT=1
# LightGBM needs the OpenMP runtime (missing from python:slim)
RUN (ldconfig -p | grep -q libgomp.so.1) || \
    (apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*)
RUN useradd --create-home --uid 1000 app && mkdir -p /app/artifacts /app/data/raw && chown -R app:app /app
WORKDIR /app
COPY requirements/core.txt requirements/core.txt
# optional build secret "pip_ca": a CA bundle for builds behind a TLS-inspecting proxy
RUN --mount=type=secret,id=pip_ca,required=false \
    if [ -f /run/secrets/pip_ca ]; then export PIP_CERT=/run/secrets/pip_ca; fi; \
    pip install -r requirements/core.txt
COPY configs configs
COPY src src

# ---------------------------------------------------------------- pipeline: prepare / train / promote / monitor / mlflow server
FROM base AS pipeline
COPY requirements/pipeline.txt requirements/pipeline.txt
RUN --mount=type=secret,id=pip_ca,required=false \
    if [ -f /run/secrets/pip_ca ]; then export PIP_CERT=/run/secrets/pip_ca; fi; \
    pip install -r requirements/pipeline.txt
USER app
ENTRYPOINT ["python", "-m", "dubai_mlops.cli"]
CMD ["status"]

# ---------------------------------------------------------------- api
FROM base AS api
COPY requirements/api.txt requirements/api.txt
RUN --mount=type=secret,id=pip_ca,required=false \
    if [ -f /run/secrets/pip_ca ]; then export PIP_CERT=/run/secrets/pip_ca; fi; \
    pip install -r requirements/api.txt
COPY api api
USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import json,sys,urllib.request; r=json.load(urllib.request.urlopen('http://localhost:8000/health', timeout=4)); sys.exit(0 if r.get('status')=='ok' else 1)"
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]

# ---------------------------------------------------------------- app (UI)
FROM base AS app
COPY requirements/app.txt requirements/app.txt
RUN --mount=type=secret,id=pip_ca,required=false \
    if [ -f /run/secrets/pip_ca ]; then export PIP_CERT=/run/secrets/pip_ca; fi; \
    pip install -r requirements/app.txt
COPY app app
USER app
EXPOSE 8501
HEALTHCHECK --interval=20s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=4).status==200 else 1)"
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501", "--browser.gatherUsageStats=false"]

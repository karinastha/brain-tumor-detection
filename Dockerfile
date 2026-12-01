FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    KERAS_BACKEND=tensorflow \
    BTD_PROJECT_ROOT=/srv/app \
    BTD_MODELS_DIR=/srv/app/artifacts/models \
    BTD_HOST=0.0.0.0 \
    BTD_PORT=5000

WORKDIR /srv/app

# Dependencies first for better layer caching.
COPY requirements.txt ./
RUN python -m pip install --upgrade pip && python -m pip install -r requirements.txt

COPY pyproject.toml setup.py README.md requirements-dev.txt ./
COPY src ./src
COPY app ./app
COPY configs ./configs
COPY run.py ./
RUN python -m pip install --no-deps .

# Trained models are mounted or copied into artifacts/models.
RUN mkdir -p artifacts/models \
    && useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /srv/app
USER appuser

EXPOSE 5000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/health' % os.environ.get('BTD_PORT','5000'), timeout=3)"

CMD ["python", "run.py"]

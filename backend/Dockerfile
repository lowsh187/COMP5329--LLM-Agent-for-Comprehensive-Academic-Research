FROM python:3.13-slim
WORKDIR /srv/research
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*
COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY backend/requirements-reranker.txt requirements-reranker.txt
ARG INSTALL_LOCAL_RERANKER=false
RUN if [ "$INSTALL_LOCAL_RERANKER" = "true" ]; then pip install --no-cache-dir -r requirements-reranker.txt; fi
COPY backend/app app
COPY backend/prompts prompts
COPY backend/skills skills
COPY backend/rubrics rubrics
COPY backend/model_catalog.json model_catalog.json
RUN groupadd --system research && useradd --system --gid research research \
    && mkdir data fulltext_files && chown research:research data fulltext_files
USER research
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

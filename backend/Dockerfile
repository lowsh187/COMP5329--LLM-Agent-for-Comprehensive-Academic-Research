FROM python:3.13-slim
WORKDIR /srv/research
COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY backend/app app
COPY backend/prompts prompts
COPY backend/rubrics rubrics
RUN groupadd --system research && useradd --system --gid research research \
    && mkdir data && chown research:research data
USER research
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

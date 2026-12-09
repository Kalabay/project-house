ARG PYTHON_IMAGE=python:3.12-slim
FROM ${PYTHON_IMAGE} AS dependencies
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
ENV PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
FROM dependencies
COPY *.py ./
COPY data/catalog.json data/pending.json data/report.json data/seed.cbm data/vectors.npz data/pairs.npz ./data/
COPY web ./web
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
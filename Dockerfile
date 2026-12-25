# Single-container deployment: FastAPI serves the API, the source PDFs and the built React app.

# ---- 1. Build the React frontend ----------------------------------------
FROM node:22-alpine AS frontend
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# ---- 2. Python backend ----------------------------------------------------
FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FRONTEND_DIST=/app/frontend/dist

WORKDIR /app/backend
COPY backend/requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/ ./
COPY --from=frontend /frontend/dist /app/frontend/dist

# Bake the embedding model and the vector index into the image, so a cold start
# needs no download and the index survives restarts on hosts with ephemeral disks.
RUN python -c "from app.services.embeddings import get_model; get_model()" \
 && python -m app.ingest

# Hosts such as Render / Hugging Face Spaces provide PORT.
ENV PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]

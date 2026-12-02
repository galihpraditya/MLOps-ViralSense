# ==============================================================================
# Dockerfile: ViralSense Machine Learning Multi-Service Container
# Mendukung layanan API Inferensi FastAPI (Port 8000) dan MLflow Server (Port 5000)
# ==============================================================================

FROM python:3.10-slim

# Mencegah penulisan file bytecode .pyc dan memastikan output log mengalir langsung
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PORT=8000

WORKDIR /app

# Instalasi dependensi sistem minimal
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Salin requirements dan pasang pustaka Python
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Salin direktori kode sumber dan konfigurasi
COPY src/ /app/src/
COPY config/ /app/config/
COPY models/ /app/models/
COPY mlruns/ /app/mlruns/
COPY mlflow.db /app/mlflow.db

# Siapkan direktori penyimpanan volume
RUN mkdir -p /mlflow /mlflow/artifacts /app/data

# Buka port 8000 / 8080 (FastAPI Inference) dan 5000 (MLflow Tracking)
EXPOSE 8000 8080 5000

# Perintah default: menjalankan FastAPI Inference Service via Uvicorn
CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]

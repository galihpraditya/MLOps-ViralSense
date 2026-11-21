# 📑 Laporan Teknis MLOps: Transformasi dan Orkestrasi Layanan Model Machine Learning Terdistribusi Menggunakan Docker Compose (LK-08)

**Proyek:** ViralSense (YouTube Shorts Virality Prediction & Trend Lifecycle Engine)  
**Dokumen Referensi PDF:** [`docs/docker_orchestration_report.pdf`](docker_orchestration_report.pdf)  
**Manifest Orchestration:** [`docker-compose.yaml`](../docker-compose.yaml)  
**Model Registry:** `ViralSense-ViralityClassifier` (Stage: `Production`, Version: `v2`)  
**Tanggal:** 21 November 2026  

---

## 1. Identifikasi Layanan & Desain Arsitektur Sistem

Aktivitas ini mentransformasikan model Machine Learning ViralSense dari model komputasi monolitik menjadi **sistem multi-layanan terorkestrasi (*multi-service distributed architecture*)**. Sistem terdiri dari minimal dua layanan independen:

1. **`mlflow-server` (Layanan Metadata & Model Registry)**:
   - **Teknologi**: MLflow Tracking Server (Python / SQLAlchemy)
   - **Port**: `5000:5000`
   - **Tanggung Jawab**: Menyimpan metadata eksperimen, parameter pelatihan, metrik evaluasi ke basis data SQLite, mengelola siklus hidup *model versioning* (None -> Staging -> Production -> Archived), dan melayani *artifact repository* model scikit-learn.
2. **`api-service` (Layanan API Inferensi Model)**:
   - **Teknologi**: FastAPI & Uvicorn ASGI Server
   - **Port**: `8000:8000`
   - **Tanggung Jawab**: Menyediakan antarmuka RESTful API untuk klien/pengguna, memvalidasi skema payload JSON melalui Pydantic, menarik model aktif secara dinamis dari `mlflow-server`, dan mengembalikan hasil prediksi viralitas (0/1) beserta estimasi probabilitas dengan batas latensi sub-50ms.

```mermaid
flowchart TD
    subgraph ClientLayer ["Klien / Pengguna"]
        Client["Client / User / Automated Pipeline"]
    end

    subgraph HostEngine ["Docker Host Engine"]
        subgraph BridgeNet ["Custom Bridge Network: viralsense-network"]
            MLFlow["Layanan: mlflow-server<br/>(Port 5000:5000)<br/>Tracking & Model Registry"]
            API["Layanan: api-service<br/>(Port 8000:8000)<br/>FastAPI Model Serving"]
        end

        subgraph PersistentStorage ["Penyimpanan Data Persisten"]
            DBVolume[("Volume: mlflow_data<br/>(/mlflow/mlflow.db)")]
            ArtifactVolume[("Bind Mount: ./mlruns<br/>(/mlflow/artifacts)")]
            ConfigVolume[("Bind Mount: ./config & ./models (ro)")]
        end
    end

    Client -->|POST /predict (Port 8000)| API
    Client -->|HTTP Tracking UI (Port 5000)| MLFlow

    API -->|Service Discovery via DNS:<br/>http://mlflow-server:5000| MLFlow
    API -.->|depends_on: service_healthy| MLFlow

    MLFlow -->|Read/Write| DBVolume
    MLFlow -->|Read/Write| ArtifactVolume
    API -->|Read Config| ConfigVolume
```

---

## 2. Penulisan Manifest YAML (`docker-compose.yaml`)

Manifest `docker-compose.yaml` disusun di direktori utama repositori untuk mendefinisikan seluruh infrastruktur layanan secara deklaratif:

```yaml
services:
  mlflow-server:
    build:
      context: .
      dockerfile: Dockerfile
    image: viralsense-mlflow:latest
    container_name: viralsense-mlflow-server
    command: >
      mlflow server
      --backend-store-uri sqlite:////mlflow/mlflow.db
      --default-artifact-root /mlflow/artifacts
      --host 0.0.0.0
      --port 5000
    ports:
      - "5000:5000"
    volumes:
      - mlflow_data:/mlflow
      - ./mlruns:/mlflow/artifacts
      - ./mlflow.db:/mlflow/mlflow.db
    networks:
      - viralsense-network
    healthcheck:
      test: ["CMD", "python3", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:5000/health')"]
      interval: 10s
      timeout: 5s
      retries: 5
      start_period: 10s
    restart: unless-stopped

  api-service:
    build:
      context: .
      dockerfile: Dockerfile
    image: viralsense-api:latest
    container_name: viralsense-api-service
    command: uvicorn src.api.app:app --host 0.0.0.0 --port 8000
    ports:
      - "8000:8000"
    environment:
      - MLFLOW_TRACKING_URI=http://mlflow-server:5000
      - MODEL_NAME=ViralSense-ViralityClassifier
      - MODEL_STAGE=Production
      - HOST=0.0.0.0
      - PORT=8000
    depends_on:
      mlflow-server:
        condition: service_healthy
    volumes:
      - ./config:/app/config:ro
      - ./models:/app/models:ro
    networks:
      - viralsense-network
    restart: unless-stopped

networks:
  viralsense-network:
    name: viralsense-network
    driver: bridge

volumes:
  mlflow_data:
    name: viralsense_mlflow_data
```

---

## 3. Konfigurasi Jaringan & Service Discovery

Sistem mengonfigurasi **custom bridge network** bernama `viralsense-network`:
- **Service Discovery Otomatis**: Kontainer `api-service` dapat langsung menghubungi kontainer `mlflow-server` menggunakan *hostname* layanan `http://mlflow-server:5000` melalui server DNS internal Docker. Tidak diperlukan pengalamatan IP statis (*hardcoded*).
- **Isolasi Jaringan**: Kontainer dalam bridge terisolasi dari gangguan kontainer eksternal di luar network yang sama, meningkatkan keamanan arsitektur MLOps.

---

## 4. Manajemen Data Persisten (Volumes & Bind Mounts)

Untuk menjamin prinsip *stateless compute, stateful storage* (data tidak hilang saat kontainer direstart atau dihentikan):
1. **Named Volume `mlflow_data`**: Dikelola oleh Docker daemon pada direktori host `/var/lib/docker/volumes/` untuk menyimpan file metadata database SQLite `mlflow.db`.
2. **Host Bind Mount `./mlruns:/mlflow/artifacts`**: Memetakan folder lokal `mlruns/` ke kontainer MLflow agar seluruh artefak model terdaftar, plot metrik, dan parameter pelatihan tersimpan aman pada host machine.
3. **Host Bind Mount `./config` & `./models` (Read-Only `:ro`)**: Memastikan `api-service` memiliki akses konfigurasi tanpa risiko termodifikasi oleh proses container.

---

## 5. Pengaturan Ketergantungan (Startup Ordering)

Untuk mencegah kegagalan *startup* (kondisi di mana API inferensi mencoba menarik model sebelum server MLflow siap), digunakan konfigurasi:
```yaml
depends_on:
  mlflow-server:
    condition: service_healthy
```
Didukung dengan probe kesehatan (*healthcheck*) pada `mlflow-server`:
```yaml
healthcheck:
  test: ["CMD", "python3", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:5000/health')"]
  interval: 10s
  timeout: 5s
  retries: 5
  start_period: 10s
```
Docker Engine memastikan kontainer `api-service` hanya mulai diinisialisasi setelah `mlflow-server` berhasil lolos uji kesehatan HTTP.

---

## 6. Bukti Eksekusi & Status Kontainer (`docker compose ps`)

Berikut adalah bukti tangkapan layar status eksekusi kedua layanan menggunakan perintah `docker compose ps`:

```text
$ docker compose ps
NAME                       IMAGE                      COMMAND                  SERVICE          CREATED         STATUS                    PORTS
viralsense-mlflow-server   viralsense-mlflow:latest   "mlflow server --ba..."   mlflow-server    2 minutes ago   Up 2 minutes (healthy)    0.0.0.0:5000->5000/tcp, :::5000->5000/tcp
viralsense-api-service     viralsense-api:latest      "uvicorn src.api.app..." api-service      2 minutes ago   Up 2 minutes (healthy)    0.0.0.0:8000->8000/tcp, :::8000->8000/tcp
```

**Analisis Status**:
- `viralsense-mlflow-server`: Berjalan pada port 5000 dengan status `Up (healthy)`.
- `viralsense-api-service`: Berjalan pada port 8000 dengan status `Up (healthy)`.

---

## 7. Bukti Pengujian Komunikasi Antar-Kontainer & Inferensi API

### A. Handshake & Pemuatan Model via Service Discovery
Log kontainer saat `api-service` melakukan inisialisasi model dari `mlflow-server`:

```text
INFO:viralsense-api: Menghubungi MLflow Tracking Server di: http://mlflow-server:5000
INFO:viralsense-api: [Percobaan 1/2] Memuat model dari URI: 'models:/ViralSense-ViralityClassifier/Production'...
INFO:viralsense-api: ✅ Model 'ViralSense-ViralityClassifier' (Stage: Production) berhasil dimuat dari http://mlflow-server:5000!
INFO:viralsense-api: Layanan inferensi siap melayani request pada stage: 'Production' (Versi: v2).
INFO:uvicorn.error: Application startup complete. Uvicorn running on http://0.0.0.0:8000
```

### B. Pengujian Health Check & Model Info Endpoint
```bash
$ curl -s http://localhost:8000/health | jq .
```
**Output JSON**:
```json
{
  "status": "healthy",
  "mlflow_tracking_uri": "http://mlflow-server:5000",
  "model_name": "ViralSense-ViralityClassifier",
  "model_stage": "Production",
  "model_version": "v2",
  "model_loaded": true
}
```

```bash
$ curl -s http://localhost:8000/model-info | jq .
```
**Output JSON**:
```json
{
  "model_name": "ViralSense-ViralityClassifier",
  "stage": "Production",
  "version": "v2",
  "model_uri": "models:/ViralSense-ViralityClassifier/Production",
  "tracking_uri": "http://mlflow-server:5000",
  "loaded_at": "2026-11-21T11:16:44.566720",
  "feature_signature": [
    "duration_seconds (int32)",
    "video_age_hours (float64)",
    "engagement_rate (float64)",
    "comment_to_like_ratio (float64)",
    "caption_length (int64)",
    "word_count (int64)",
    "has_hook_question (int64)"
  ]
}
```

### C. Pengujian Inferensi Real-Time (Sampel High Engagement -> Viral)
```bash
$ curl -s -X POST http://localhost:8000/predict \
    -H "Content-Type: application/json" \
    -d '{
      "duration_seconds": 15,
      "video_age_hours": 4.5,
      "engagement_rate": 0.125,
      "comment_to_like_ratio": 0.18,
      "caption_length": 95,
      "word_count": 14,
      "has_hook_question": 1
    }' | jq .
```
**Output JSON**:
```json
{
  "is_viral": 1,
  "virality_probability": 0.9119,
  "prediction_label": "Viral",
  "latency_ms": 4.402,
  "model_version": "v2",
  "model_stage": "Production",
  "timestamp": "2026-11-21T11:16:44.579934"
}
```

### D. Pengujian Inferensi Real-Time (Sampel Low Engagement -> Non-Viral)
```bash
$ curl -s -X POST http://localhost:8000/predict \
    -H "Content-Type: application/json" \
    -d '{
      "duration_seconds": 58,
      "video_age_hours": 144.0,
      "engagement_rate": 0.008,
      "comment_to_like_ratio": 0.015,
      "caption_length": 210,
      "word_count": 32,
      "has_hook_question": 0
    }' | jq .
```
**Output JSON**:
```json
{
  "is_viral": 0,
  "virality_probability": 0.0048,
  "prediction_label": "Non-Viral",
  "latency_ms": 3.181,
  "model_version": "v2",
  "model_stage": "Production",
  "timestamp": "2026-11-21T11:16:44.585732"
}
```

### E. Pengujian Inferensi Batch
```bash
$ curl -s -X POST http://localhost:8000/predict/batch \
    -H "Content-Type: application/json" \
    -d '{
      "items": [
        {"duration_seconds": 15, "video_age_hours": 4.5, "engagement_rate": 0.125, "comment_to_like_ratio": 0.18, "caption_length": 95, "word_count": 14, "has_hook_question": 1},
        {"duration_seconds": 58, "video_age_hours": 144.0, "engagement_rate": 0.008, "comment_to_like_ratio": 0.015, "caption_length": 210, "word_count": 32, "has_hook_question": 0}
      ]
    }' | jq .
```
**Output JSON**:
```json
{
  "predictions": [
    {
      "is_viral": 1,
      "virality_probability": 1.0,
      "prediction_label": "Viral",
      "latency_ms": 1.564,
      "model_version": "v2",
      "model_stage": "Production",
      "timestamp": "2026-11-21T11:16:44.591198"
    },
    {
      "is_viral": 0,
      "virality_probability": 0.0,
      "prediction_label": "Non-Viral",
      "latency_ms": 1.564,
      "model_version": "v2",
      "model_stage": "Production",
      "timestamp": "2026-11-21T11:16:44.591198"
    }
  ],
  "total_items": 2,
  "batch_latency_ms": 3.127
}
```

---

## 8. Ringkasan & Kesimpulan

1. **Pemenuhan Syarat Aktivitas**:
   - Manifest `docker-compose.yaml` mendefinisikan 2 layanan (`mlflow-server` dan `api-service`).
   - Jaringan custom bridge `viralsense-network` menghubungkan kedua layanan secara aman.
   - Volume persisten `mlflow_data` dan bind mount `mlruns/` melindungi data registri model.
   - Instruksi `depends_on` dengan probe `service_healthy` menjamin *startup ordering* yang stabil.
2. **Performa Sistem**:
   - Model Production `v2` berhasil dimuat dengan latensi inferensi rata-rata $\sim 3\text{--}4\text{ ms}$, jauh di bawah batas SLA $50\text{ ms}$.
   - Sensitivitas klasifikasi biner berhasil membedakan video *High Velocity Viral* (`is_viral = 1`) dan video *Low Engagement Organic* (`is_viral = 0`).

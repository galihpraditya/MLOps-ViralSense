# ViralSense: Social Media Virality Prediction & Trend Saturation Detection Engine

[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/downloads/release/python-3100/)
[![MLflow](https://img.shields.io/badge/MLflow-Tracking-blue)](https://mlflow.org/)
[![Codespaces](https://img.shields.io/badge/GitHub-Codespaces-brightgreen)](https://github.com/features/codespaces)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

ViralSense is an end-to-end MLOps pipeline featuring continual learning capabilities, engineered to forecast early virality scores for short-form video content (YouTube Shorts) and identify trend lifecycle stages (early-rise, peak, and saturated). The system addresses real-world constraints such as label latency, concept drift, and API quota limits through an automated, staged machine learning workflow.

---

## Key Objectives & Problem Domain

The lifecycle of short-form digital content is exceptionally brief, often decaying within days or a few weeks before reaching audience fatigue. ViralSense resolves this bottleneck by:
* Predicting content virality early via interaction growth rates (views, likes, comments, shares).
* Classifying trend phases using the slope of virality scores over time.
* Mitigating label latency by isolating immature observations from final evaluation datasets during a 3–7 day maturation window.
* Monitoring covariate shift and concept drift to trigger adaptive model retraining.
* Assisting content creators and digital marketing teams in discovering emerging viral opportunities and optimizing promotional content strategies.

---

## Data Pipeline Architecture

Data is ingested periodically via an automated ETL pipeline, cleaned, feature-engineered, and versioned using DVC prior to consumption by machine learning models.

```mermaid
flowchart LR
    A["Dynamic Ingestion Sources<br/>(YouTube Shorts API & yt-dlp)"] -->|Extract| B["data/raw/<br/>(JSON Snapshots)"]
    B -->|Transform: Clean| C["data/processed/<br/>(clean_videos.parquet)"]
    C -->|Transform: Features| D["data/processed/<br/>(features_matrix.parquet)"]
    D -->|Version Control| E["DVC + Git Tagging<br/>(data-v1.0.0)"]
```

For complete technical specifications and architectural design, refer to **[docs/data_pipeline_architecture.md](docs/data_pipeline_architecture.md)**.

---

## Directory Structure

This repository adheres to the **Cookiecutter Data Science** standard:

```text
├── .devcontainer/         # GitHub Codespaces container setup and reproducibility config
├── config/                # Pipeline parameter files (config.yaml)
├── data/
│   ├── external/          # Auxiliary trend signals (Google Trends)
│   ├── processed/         # Cleaned, feature-engineered datasets (Parquet)
│   └── raw/               # Raw batch snapshots extracted from APIs and feeds
│       └── youtube/       # YouTube Shorts snapshots
├── docs/                  # Technical design and architecture documentation
├── models/                # Serialized model artifacts and experiment weights
├── notebooks/             # Exploratory Data Analysis (EDA) and prototype notebooks
├── src/                   # Production-grade source code
│   ├── __init__.py
│   ├── ingest_data.py     # Unified dynamic data ingestion & periodic simulation script
│   ├── preprocess.py      # Automated preprocessing (tokenization, stopwords, missing values)
│   ├── data/              # Modular data extraction and validation modules
│   │   ├── clean.py       # Data cleaning, deduplication, and schema validation
│   │   └── ingest_youtube.py # YouTube Data API v3 and trending ingestion
│   ├── features/          # Tabular metric computation and text vectorization
│   │   └── build_features.py # Velocity, engagement rates, and label generation
│   └── models/            # Staged regression and classification pipelines
├── .env.example           # Template for environment variables and API keys
├── .gitignore             # Standard Python/ML git ignore configuration
├── LICENSE                # Project license (MIT)
├── requirements.txt       # Core project dependencies
└── README.md              # Project documentation
```

---

## Pipeline Execution Guide

### 1. Environment Setup
Install project dependencies and configure environment variables:
```bash
cp .env.example .env
pip install -r requirements.txt
```

### 2. Data Ingestion (Dynamic & Continual Learning Ready)
Dynamic data extraction is orchestrated using `src/ingest_data.py`. This module pulls short-form content from **YouTube Shorts**, providing a non-destructive periodic simulation mechanism (*append-only timestamped snapshots*) to support **Continual Learning**.

```bash
# 1. Execute a single ingestion run for YouTube Shorts
python src/ingest_data.py --source youtube

# 2. Periodic simulation (Continual Learning: e.g., 3 cycles with a 5-second interval)
# Each cycle generates a distinct timestamped JSON snapshot without overwriting historical batches
python src/ingest_data.py --source youtube --runs 3 --interval 5
```

**Raw Snapshot Storage Layout:**
* `data/raw/youtube/{YYYY-MM-DD}/youtube_trending_{HHMMSS}.json`
* `data/raw/sample_raw_videos.csv` (consolidated sample snapshot in tabular CSV format)

### 3. Automated Preprocessing & NLP Cleaning
Raw data preprocessing is automated via `src/preprocess.py` to cleanse and prepare snapshots prior to feature extraction:

```bash
python src/preprocess.py
```

**Preprocessing Workflow:**
1. **Snapshot Aggregation**: Recursively ingests all historical snapshot batches from `data/raw/`.
2. **Missing Value Imputation**: Imputes numeric interaction metrics (`views`, `likes`, `comments`, `shares`) with `0` and trims whitespace on textual features.
3. **Composite Deduplication**: Eliminates duplicate entries based on `(platform, video_id)`, retaining the latest interaction snapshot.
4. **Short-Form Content Validation**: Filters and retains video content with duration $\le 60$ seconds.
5. **Text Sanitization & Hashtag Extraction**: Strips URLs, removes `@user` mentions, and parses hashtags into `extracted_hashtags`.
6. **Tokenization**: Splits clean sentences into word tokens populated in the `tokens` column.
7. **Stopword Removal**: Eliminates common Indonesian and English stopwords in-memory without external download dependencies, populating `clean_tokens` and `clean_text_final`.
8. **Dual-Format Export**: Persists clean data to `data/processed/clean_videos.parquet` (optimized for ML training) and `data/processed/clean_videos.csv` (human-readable inspection).

### 4. Feature Engineering
Compute velocity metrics (views/hour, likes/hour), engagement ratios, content signals, and virality ground-truth labels:
```bash
python src/features/build_features.py
```

### 5. Automated Pipeline Unit Testing
Execute the test suite to validate data schemas, missing value resilience, duration filtering, tokenization, stopword removal, and model training:
```bash
python -m unittest tests/test_data_pipeline.py
python -m unittest tests/test_train.py
```

### 6. Machine Learning Training & MLflow Experiment Tracking
Train virality prediction models, perform hyperparameter tuning across multiple algorithm families, log metrics/artifacts, and register the Champion model into the MLflow Model Registry:

```bash
# 1. Run full 5-experiment tuning suite & automatically register the Champion model:
python src/models/train.py --run_all --register_best

# 2. Or execute a single custom run:
python src/models/train.py --model_type gbm --n_estimators 150 --learning_rate 0.08 --max_depth 4

# 3. Launch the MLflow UI Dashboard:
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 0.0.0.0 --port 5000
```

### 7. Model Registry, Versioning & Production Inference Readiness
ViralSense orchestrates the full model lifecycle using the **MLflow Model Registry** integrated with **DVC** to enforce rigorous stage transitions and preserve verifiable data lineage from raw snapshots to real-time production inference.

#### Registered Models & Active Production Versions:
* **Registered Model Name**: `ViralSense-ViralityClassifier`
* **Active Production Version**: **Version 2 (v2)** — Stage: `Production` (Aliases: `@production`, `@champion`)
* **Archived Version**: **Version 1 (v1)** — Stage: `Archived` (Alias: `@archived_v1`)

#### Why Version 2 Was Selected for Production:
Model Version 2 (`run6_gbm_optimized_v2_lr0.04_n220`) was selected and promoted to **Production** replacing Version 1 based on the following technical evaluation:
1. **Superior Discriminative Capability (ROC-AUC 0.9625 vs. 0.9508)**: Version 2 yields sharper probability separation between genuinely viral and non-viral content, providing greater stability across varying classification decision thresholds.
2. **Balanced Precision-Recall Profile (F1-Score: 0.8000, Recall: 85.71%)**: In short-form video virality forecasting, false negatives (missing an emerging viral video) incur substantially higher opportunity costs than false positives. Version 2 sustains high recall ($85.71\%$) alongside solid precision ($75.00\%$) and overall test accuracy of $95.59\%$.
3. **Tuned Regularization Hyperparameters**: Optimizing `n_estimators=220`, `learning_rate=0.04`, `max_depth=4`, and `subsample=0.85` ensures robust regularization, preventing overfitting on lexical signals and interaction ratios.

#### Model Lifecycle Stage Transition Workflow:
```text
[Experiment Suite / Run 6] 
       │ (Register Model)
       ▼
 [Stage: None] ──(Validation & Benchmarking)──► [Stage: Staging] ──(Promote Winner)──► [Stage: Production (v2 Active)]
                                                                                               │
                                                                             [Stage: Archived (v1 Archived)]
```

#### Programmatic Production Inference Verification:
The active Production model can be dynamically loaded and queried via `mlflow.pyfunc.load_model`:

```python
import mlflow.pyfunc
import pandas as pd

# 1. Configure MLflow tracking URI
mlflow.set_tracking_uri("sqlite:///mlflow.db")

# 2. Load the active Production model from the registry
model = mlflow.pyfunc.load_model("models:/ViralSense-ViralityClassifier/Production")

# 3. Formulate inference payload (YouTube Shorts features)
sample_payload = pd.DataFrame([{
    "duration_seconds": 15,
    "video_age_hours": 4.5,
    "engagement_rate": 0.125,
    "comment_to_like_ratio": 0.18,
    "caption_length": 95,
    "word_count": 14,
    "has_hook_question": 1
}])

# 4. Predict binary class (0 = Non-Viral, 1 = Viral)
prediction = model.predict(sample_payload)
print(f"Content Prediction: {'VIRAL' if prediction[0] == 1 else 'NON-VIRAL'}")
```

#### Running the Lifecycle Manager & Inference Verification Tools:
```bash
# 1. Inspect all registered model versions and stages:
python src/models/registry_manager.py --list

# 2. Synchronize active production metadata to YAML and DVC:
python src/models/registry_manager.py --sync_dvc

# 3. Execute real-time programmatic inference verification (latency < 3 ms):
python src/models/verify_inference.py

# 4. Run automated inference unit tests:
python -m unittest tests/test_inference.py
```

**Key Deliverables & Artifacts:**
* **Model Lineage Metadata (JSON)**: [`models/model_metadata.json`](models/model_metadata.json)
* **DVC Lineage Pointer**: [`models/production_model.yaml.dvc`](models/production_model.yaml.dvc) (linked to raw snapshot `sample_raw_videos.csv.dvc` / `data-v3.0`)


---


## Data Versioning Strategy (DVC) & Continual Learning

ViralSense implements **Data Version Control (DVC)** coupled with **Git Tagging** and **Cloudflare R2 Object Storage** to track binary dataset evolution without bloating repository size.

### Why Data Versioning is Critical for ML Reproducibility

In machine learning and MLOps, code versioning alone via Git is insufficient to reproduce model outputs. Data versioning plays a critical role because:

1. **Deterministic Model Training**:
   If models are retrained against changing datasets without tracking (*silent data drift*), performance metrics, weights, and evaluation scores cannot be reproduced. DVC locks cryptographic hashes (*MD5*) of each batch, guaranteeing 100% reproducible training in future runs.

2. **Mitigating Data Drift and Concept Drift in Continual Learning**:
   Short-form content dynamics shift rapidly (lifecycle decays within days). Tracking dataset releases (`data-v1.0` through `data-v3.0`) enables MLOps teams to monitor feature distribution shifts, detect *covariate shift*, and evaluate whether performance drops originate from audience habit changes or algorithmic degradation.

3. **Data Lineage and Auditability**:
   DVC connects registered models in MLflow to the exact raw snapshots (`data/raw/`) and feature matrices (`data/processed/`) used during training. This is essential for compliance audits, debugging, and model transparency.

4. **Zero-Downtime Dataset Rollback**:
   If a newly retrained model exhibits bias or anomalies in production, teams can instantly revert to a proven dataset state via `git checkout` and `dvc checkout` in seconds.

5. **Decoupled Storage Architecture**:
   Git is built for text files, not massive binary files. DVC offloads heavy binary payloads to external object storage (**Cloudflare R2**) and keeps only lightweight metadata pointer files (`.dvc`) in Git, keeping the repository lightweight and responsive.

```mermaid
flowchart LR
    subgraph Git_Repository["Git Repository (Code & Metadata)"]
        GitTag1["Tag: data-v1.0<br/>sample_raw_videos.csv.dvc<br/>(MD5: 44d69d... | 30 vids)"]
        GitTag2["Tag: data-v2.0<br/>sample_raw_videos.csv.dvc<br/>(MD5: 9dc31b... | 256 vids)"]
    end
    subgraph DVC_Storage["DVC Remote (Cloudflare R2 Object Storage)"]
        R2Obj1["s3://viralsense/viralsense-dvc/files/md5/44/d69d... (v1.0)"]
        R2Obj2["s3://viralsense/viralsense-dvc/files/md5/9d/c31b... (v2.0)"]
    end
    GitTag1 -. Points to .- R2Obj1
    GitTag2 -. Points to .- R2Obj2
```

### 1. Initial Dataset Baseline Tracking (v1.0)
1. **Initialize DVC**:
   ```bash
   dvc init
   git commit -m "chore: initialize DVC"
   ```
2. **Track Initial Baseline Dataset (YouTube Shorts Baseline)**:
   ```bash
   # Track raw dataset (30 YouTube Shorts videos)
   dvc add data/raw/sample_raw_videos.csv

   # Commit metadata pointer (.dvc) and .gitignore to Git
   git add data/raw/sample_raw_videos.csv.dvc data/raw/.gitignore
   git commit -m "feat(data): track initial baseline dataset v1.0 via DVC"
   git tag -a "data-v1.0" -m "Initial YouTube Shorts dataset baseline v1.0"
   ```

### 2. Continual Learning Simulation & Dataset Versioning (v2.0)
1. **Simulate Ingestion of Additional Batches**:
   Trigger the dynamic ingestion script to fetch recent YouTube Shorts:
   ```bash
   python src/ingest_data.py --source youtube
   ```
   The consolidated snapshot `data/raw/sample_raw_videos.csv` grows from 31 rows (30 videos) to 257 rows (256 videos).

2. **Detect Changes with DVC**:
   ```bash
   dvc status
   # Output: data/raw/sample_raw_videos.csv.dvc: modified: data/raw/sample_raw_videos.csv
   ```

3. **Track Updated Dataset Version**:
   ```bash
   # Update DVC tracking to the latest snapshot
   dvc add data/raw/sample_raw_videos.csv

   # Commit new pointer to Git and tag as release v2.0
   git add data/raw/sample_raw_videos.csv.dvc
   git commit -m "feat(data): track updated dataset v2.0 after continual learning ingestion"
   git tag -a "data-v2.0" -m "Updated YouTube Shorts dataset v2.0 after continual learning"
   ```

### 3. Auditing, Diffing, and Version Rollbacks
* **Compare Dataset Versions (Metadata Diff)**:
  ```bash
  dvc diff data-v1.0 data-v2.0
  # Output: Modified: data/raw/sample_raw_videos.csv (1 modified)

  git diff data-v1.0 data-v2.0 data/raw/sample_raw_videos.csv.dvc
  # Shows MD5 hash change (44d69db... -> 9dc31b...) and file size update (8.4 KB -> 47.4 KB)
  ```

* **Rollback / Switch Dataset Version**:
  Revert the dataset state to version 1.0 at any point:
  ```bash
  git checkout data-v1.0 data/raw/sample_raw_videos.csv.dvc
  dvc checkout
  # The dataset automatically restores to the initial 30-row baseline (8.4 KB)
  ```

### 4. Remote Storage Configuration (Cloudflare R2 / S3-Compatible)
Binary datasets are synchronized to **Cloudflare R2** using S3-compatible protocols:

```bash
# 1. Register Cloudflare R2 remote as default remote
dvc remote add -d r2-storage s3://viralsense/viralsense-dvc
dvc remote modify r2-storage endpointurl https://<ACCOUNT_ID>.r2.cloudflarestorage.com

# 2. Configure local credentials (.dvc/config.local is gitignored for security)
dvc remote modify --local r2-storage url s3://viralsense/viralsense-dvc
dvc remote modify --local r2-storage endpointurl https://<ACCOUNT_ID>.r2.cloudflarestorage.com
dvc remote modify --local r2-storage access_key_id <R2_ACCESS_KEY_ID>
dvc remote modify --local r2-storage secret_access_key <R2_SECRET_ACCESS_KEY>

# 3. Synchronize datasets with cloud storage
dvc push
dvc pull
```

---

## 8. MLOps Automation: "Code as a Trigger" CI/CD Pipeline (LK-08)

ViralSense enforces the core MLOps paradigm **"Code as a Trigger"** through an automated GitHub Actions workflow (`.github/workflows/mlops-automation.yaml`). Any modification to model code, preprocessing logic, or hyperparameters automatically initiates an end-to-end continuous training, evaluation, and registry pipeline without human intervention.

```text
[Code Change / Push to Main / PR]
       │
       ▼
 [Tahap 1: Automated Testing] ──(pytest tests/)──► (Fail-Fast Gate)
       │ (Pass)
       ▼
 [Tahap 2: Automated Training] ──(DVC Pull + train.py)──► [MLflow Experiment Tracking]
       │
       ▼
 [Tahap 3: Model Evaluation] ──(LK-01 Benchmark Gates)──► Accuracy >= 82%, F1 >= 0.80, Latency < 200ms
       │ (Pass)
       ▼
 [Tahap 4: Auto-Registry Staging] ──► MLflow Model Registry (Stage: Staging) ──► Inference Verification
```

### 4-Stage Automation Pipeline
1. **Tahap 1: Automated Testing (Code Integrity Gate)**:
   - Executes `pytest -v tests/` verifying data ingestion, preprocessing tokenization, model training pipelines, and inference schemas.
   - Any failing test halts execution immediately (*fail-fast*), preventing compute consumption for broken code.
2. **Tahap 2: Automated Retraining (DVC Data Lineage)**:
   - Synchronizes latest dataset tracked by DVC (`data/raw/sample_raw_videos.csv.dvc`).
   - Executes `python train.py` using parameters defined in `config/config.yaml`.
   - Logs metrics, parameters, confusion matrix, and ROC curves to MLflow.
3. **Tahap 3: Automated Evaluation & LK-01 Benchmarking**:
   - Executes `python src/models/evaluate.py`.
   - Enforces hard quality gates defined in LK-01 Table 4.1:
     - **Accuracy**: $\ge 82\%$ ($0.82$)
     - **Macro F1-Score**: $\ge 0.80$
     - **Inference Latency (p95)**: $< 200\text{ ms}$
     - **ROC-AUC**: $\ge 0.85$
   - If any metric fails, the build terminates with exit code 1, rejecting the model candidate.
4. **Tahap 4: Auto-Registry Update & Staging Transition**:
   - Automatically registers the approved candidate to MLflow Model Registry (`ViralSense-ViralityClassifier`).
   - Transitions model version stage to **`Staging`**.
   - Binds cryptographic data lineage tags (Git Commit SHA, DVC dataset MD5 hash, and evaluation scores).
   - Validates live inference readiness via `python src/models/verify_inference.py --stage Staging`.

---

## 9. Multi-Service Container Orchestration with Docker Compose (LK-08)

ViralSense encapsulates and orchestrates its production Machine Learning system into an isolated, multi-service architecture using **Docker Compose**. The orchestration topology coordinates the **MLflow Tracking & Model Registry Server** (`mlflow-server`) and the **FastAPI Inference Engine** (`api-service`) through an internal custom bridge network with persistent volume mounts.

```mermaid
flowchart LR
    Client["Client / HTTP Request"] -->|POST :8000/predict| API["api-service<br/>(FastAPI Serving)"]
    Admin["ML Engineer / Browser"] -->|HTTP :5000| MLFlow["mlflow-server<br/>(Tracking & Registry)"]
    API -->|Service Discovery:<br/>http://mlflow-server:5000| MLFlow
    MLFlow -->|State Persistence| Vol1[("Volume: mlflow_data<br/>(SQLite DB & Artifacts)")]
    API -->|Read Config| Vol2[("Mount: ./config & ./models")]
```

### Architecture Highlights
* **Services**:
  - `mlflow-server` (Port `5000:5000`): Serves experiment tracking metadata and the model registry backend (`sqlite:////mlflow/mlflow.db`).
  - `api-service` (Port `8000:8000`): High-performance RESTful API serving model inference from the `Production` registry stage with sub-5ms latency.
* **Custom Bridge Network (`viralsense-network`)**: Enables automatic container DNS service discovery (`http://mlflow-server:5000`).
* **Persistent Storage**: Named volume `mlflow_data` and bind mounts (`./mlruns` and `./mlflow.db`) prevent state loss when containers restart.
* **Dependency Ordering (`depends_on`)**: The API service utilizes `condition: service_healthy` to ensure the tracking server is fully ready before initiating model retrieval.

### Orchestration Commands

#### 1. Start the Entire Multi-Service Stack
Launch all services in detached mode with a single command:
```bash
docker compose up -d --build
```

#### 2. Inspect Running Container Status
Verify both services are running and healthy:
```bash
docker compose ps
```
Expected output:
```text
NAME                       IMAGE                      COMMAND                  SERVICE          STATUS                    PORTS
viralsense-mlflow-server   viralsense-mlflow:latest   "mlflow server --ba..."   mlflow-server    Up (healthy)              0.0.0.0:5000->5000/tcp
viralsense-api-service     viralsense-api:latest      "uvicorn src.api.app..." api-service      Up (healthy)              0.0.0.0:8000->8000/tcp
```

#### 3. Verify Health Check & Model Metadata
Check that the API successfully pulled the Production model from the tracking server:
```bash
# Health Check
curl -s http://localhost:8000/health | jq .

# Active Model Information & Signature
curl -s http://localhost:8000/model-info | jq .
```

#### 4. Execute Real-Time Model Inference
Send a sample short-form video payload to test virality prediction:
```bash
# Test Viral Prediction (High Engagement Short)
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "duration_seconds": 15,
    "video_age_hours": 4.5,
    "engagement_rate": 0.125,
    "comment_to_like_ratio": 0.18,
    "caption_length": 95,
    "word_count": 14,
    "has_hook_question": 1
  }'
```
Expected response:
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

#### 5. View Aggregated Logs
Monitor live logs across all orchestrated services:
```bash
docker compose logs -f
```

#### 6. Stop and Clean Up Services
Gracefully stop all containers while preserving data volumes:
```bash
docker compose down
```

> [!NOTE]
> Complete technical documentation and container communication screenshots are available in **[docs/docker_orchestration_report.pdf](docs/docker_orchestration_report.pdf)** and **[docs/docker_orchestration_report.md](docs/docker_orchestration_report.md)**.

---

## 10. MLflow Model Serving, Containerization & Horizontal Scaling (LK-10)

ViralSense operationalizes the `Production` model registered in the MLflow Model Registry as a scalable REST API using **MLflow Models** (`mlflow models serve` and `mlflow models build-docker`) combined with **Docker Compose Horizontal Scaling** (`deploy: replicas: 3`) behind an **Nginx** reverse proxy load balancer.

### Architecture Overview

```mermaid
flowchart LR
    Client["Client / curl / Postman"] -->|POST :8080/invocations| LB["nginx-lb<br/>(Load Balancer :8080)"]
    LB -->|Round-Robin DNS| R1["api-service-1<br/>(MLflow Serving :8080)"]
    LB -->|Round-Robin DNS| R2["api-service-2<br/>(MLflow Serving :8080)"]
    LB -->|Round-Robin DNS| R3["api-service-3<br/>(MLflow Serving :8080)"]
    Admin["ML Engineer / Browser"] -->|HTTP :5000| MLFlow["mlflow-server<br/>(Tracking & Registry)"]
```

### 1. Local Model Serving (`mlflow models serve`)

Ensure the champion model is in the `Production` stage inside the MLflow Model Registry, then serve it locally:

```bash
# Verify Production model in MLflow Model Registry
python src/models/registry_manager.py --list

# Serve the Production model locally on port 5001 (avoiding port 5000 if MLflow UI is running)
MLFLOW_TRACKING_URI=sqlite:///mlflow.db mlflow models serve \
  -m "models:/ViralSense-ViralityClassifier/Production" \
  --host 0.0.0.0 \
  --port 5001 \
  --env-manager local
```

Test the local serving endpoint (`/ping` and `/invocations`):
```bash
# Health check
curl -i http://localhost:5001/ping

# Prediction request (MLflow dataframe_split format)
curl -X POST http://localhost:5001/invocations \
  -H "Content-Type: application/json" \
  -d '{
    "dataframe_split": {
      "columns": [
        "duration_seconds",
        "video_age_hours",
        "engagement_rate",
        "comment_to_like_ratio",
        "caption_length",
        "word_count",
        "has_hook_question"
      ],
      "data": [
        [15, 4.5, 0.125, 0.18, 95, 14, 1],
        [58, 144.0, 0.008, 0.015, 210, 32, 0]
      ]
    }
  }'
```

### 2. Model Containerization (`mlflow models build-docker`)

Package the `Production` model into a self-contained Docker image before starting Docker Compose:

```bash
MLFLOW_TRACKING_URI=sqlite:///mlflow.db mlflow models build-docker \
  -m "models:/ViralSense-ViralityClassifier/Production" \
  -n "viralsense-mlflow-model:latest"
```

### 3. Horizontal Scaling with Docker Compose (`replicas: 3`)

`docker-compose.yaml` configures `api-service` with `deploy: replicas: 3` (no static `container_name` or conflicting host port bindings) and exposes traffic through `nginx-lb` on port `8080`:

```bash
# Start all services including 3 replicas of api-service and nginx-lb
docker compose up -d

# Verify all 3 model replicas are running and healthy
docker compose ps
```

### 4. Accessing the Scaled API Endpoint

All client requests are routed to `http://localhost:8080` and automatically load-balanced across the active `api-service` replicas:

```bash
# Check load-balanced model server health
curl -i http://localhost:8080/ping

# Send prediction request to the scaled MLflow API
curl -X POST http://localhost:8080/invocations \
  -H "Content-Type: application/json" \
  -d '{
    "dataframe_split": {
      "columns": [
        "duration_seconds",
        "video_age_hours",
        "engagement_rate",
        "comment_to_like_ratio",
        "caption_length",
        "word_count",
        "has_hook_question"
      ],
      "data": [
        [15, 4.5, 0.125, 0.18, 95, 14, 1]
      ]
    }
  }'
```
Expected response:
```json
{"predictions": [1]}
```

### 5. Dynamic Replica Scaling

You can scale the number of `api-service` containers up or down dynamically without modifying configuration files or rebuilding images:

```bash
# Scale up dynamically from 3 replicas to 5 replicas
docker compose up -d --scale api-service=5

# Verify the 5 running replicas
docker compose ps

# Scale back down to 3 replicas
docker compose up -d --scale api-service=3
```

> [!TIP]
> `nginx-lb` uses Docker's embedded DNS resolver (`127.0.0.11` with `valid=5s`), so newly scaled replicas automatically receive traffic within seconds without restarting Nginx. To make a new replica count permanent, update `deploy.replicas` in `docker-compose.yaml`.

---

## 11. Proactive Model Observability with Prometheus & Grafana (LK-11)

ViralSense extends its 3-replica serving stack with automated metrics scraping (**Prometheus v2.50.0**) and real-time visualization (**Grafana 10.3.3**) to bridge technical metrics from LK-01 (latency, throughput, CPU/RAM, and prediction quality) into production dashboards.

### Monitoring Architecture & Service Discovery

* **`api-service` (`/metrics`)**: Each of the 3 FastAPI inference replicas exposes Prometheus metrics via `prometheus-client` alongside `/predict`, `/predict/batch`, `/ping`, and `/invocations`.
* **`prometheus` (`http://localhost:9091`)**: Configured via [`prometheus.yml`](prometheus.yml) using `dns_sd_configs` on `api-service:8080` (`scrape_interval: 5s`), automatically discovering and scraping all active container replicas (`3/3 UP`).
* **`grafana` (`http://localhost:3001`)**: Auto-provisioned via [`monitoring/grafana/provisioning/`](monitoring/grafana/provisioning/) with the **ViralSense MLOps - Model Serving & Observability** dashboard connected to Prometheus.

### Exposed Metrics & Dashboard Panels

| Category | Prometheus Metric | Purpose |
| :--- | :--- | :--- |
| **Inference Latency** | `viralsense_inference_latency_seconds` | Tracks P50, P95, and P99 latency against the LK-01 SLA (`P95 < 200ms`). |
| **Throughput & Load Balance** | `viralsense_inference_requests_total` | Measures RPS and traffic share across all 3 `api-service` replicas. |
| **Resource Utilization** | `process_cpu_seconds_total`, `process_resident_memory_bytes` | Monitors per-replica CPU % and resident RAM usage (MB). |
| **Data Drift & Decay** | `viralsense_prediction_probability`, `viralsense_prediction_confidence`, `viralsense_predictions_class_total`, `viralsense_input_engagement_rate` | Detects score distribution shifts, confidence drops, class imbalance anomalies, and input covariate shift. |

### Running the Monitoring Stack & Load Simulation

```bash
# 1. Start the full 5-service stack (mlflow-server, 3x api-service, nginx-lb, prometheus, grafana)
docker compose up -d --build

# 2. Verify all containers and replicas are healthy
docker compose ps

# 3. Simulate balanced production traffic & data drift across the 3 replicas
python scripts/simulate_monitoring_load.py --normal 180 --drift 120 --interval 0.15

# 4. Inspect Prometheus targets & Grafana dashboard
#    Prometheus UI : http://localhost:9091/targets
#    Grafana UI    : http://localhost:3001/d/viralsense-observability (user/pass: admin/admin)
```

### Detecting Model Decay from the Dashboard

Because short-form video labels mature slowly (*label latency* of 3–7 days), the Grafana dashboard detects early **model decay** without waiting for ground-truth labels:
1. **Covariate Shift**: Shifts in `viralsense_input_engagement_rate` indicate incoming video behavior no longer matches training distributions.
2. **Prediction & Confidence Drift**: A drop in `viralsense_prediction_confidence` (`2 * |p - 0.5|`) toward `0` or clustering of `viralsense_prediction_probability` around `0.5` signals increasing decision uncertainty.
3. **Class Ratio Anomaly**: Sudden spikes or collapses in `viralsense_predictions_class_total` (`viral` vs `non_viral` rate) relative to historical baselines point to concept drift and trigger Continual Learning retraining.

> [!NOTE]
> Complete observability screenshots and monitoring analysis are available in **[docs/observability_monitoring_report.pdf](docs/observability_monitoring_report.pdf)**.

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

"""FastAPI Model Inference Service - ViralSense MLOps.

Layanan ini mengorkestrasi inferensi model prediksi viralitas video short-form (YouTube Shorts).
Model dimuat secara dinamis dari MLflow Model Registry (layanan mlflow-server) melalui protokol
jaringan terdistribusi dengan mekanisme fallback otomatis jika server tracking sedang startup.
"""

import datetime
import logging
import os
import socket
import sqlite3
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response, status
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

# Pastikan sys.path mencakup root proyek
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Nonaktifkan prompt interaktif MLflow di container
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
import mlflow
import mlflow.pyfunc
from mlflow.tracking import MlflowClient

from src.api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    PredictionResponse,
    VideoFeatures,
)

# Konfigurasi Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - [%(levelname)s] - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("viralsense-api")

# Konfigurasi Lingkungan
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
MODEL_NAME = os.getenv("MODEL_NAME", "ViralSense-ViralityClassifier")
MODEL_STAGE = os.getenv("MODEL_STAGE", "Production")

# Identitas replika kontainer untuk observabilitas distribusi beban
REPLICA_ID = os.getenv("HOSTNAME", socket.gethostname())

# Global state untuk menyimpan model dan metadata
app_state: Dict[str, Any] = {
    "model": None,
    "model_uri": None,
    "model_version": None,
    "model_stage": MODEL_STAGE,
    "tracking_uri": MLFLOW_TRACKING_URI,
    "loaded_at": None,
}

# ==============================================================================
# Metrik Prometheus (Operasional, Sumber Daya & Deteksi Data Drift)
# ==============================================================================
INFERENCE_REQUESTS_TOTAL = Counter(
    "viralsense_inference_requests_total",
    "Total permintaan inferensi yang diproses layanan model",
    ["endpoint", "status_code", "replica"],
)
INFERENCE_LATENCY_SECONDS = Histogram(
    "viralsense_inference_latency_seconds",
    "Distribusi latensi inferensi model dalam detik",
    ["endpoint", "model_version"],
    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.5, 1.0),
)
PREDICTION_CLASS_TOTAL = Counter(
    "viralsense_predictions_class_total",
    "Jumlah prediksi per kelas untuk memantau pergeseran rasio prediksi",
    ["predicted_class", "model_version", "replica"],
)
PREDICTION_PROBABILITY = Histogram(
    "viralsense_prediction_probability",
    "Distribusi probabilitas skor viralitas untuk deteksi data drift",
    ["endpoint", "model_version"],
    buckets=(0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0),
)
PREDICTION_CONFIDENCE = Histogram(
    "viralsense_prediction_confidence",
    "Tingkat keyakinan model terhadap boundary 0.5 (0=ambigu, 1=sangat yakin)",
    ["model_version"],
    buckets=(0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)
INPUT_ENGAGEMENT_RATE = Histogram(
    "viralsense_input_engagement_rate",
    "Distribusi fitur input engagement_rate untuk deteksi covariate shift",
    buckets=(0.005, 0.01, 0.02, 0.05, 0.08, 0.12, 0.2, 0.5),
)
INPUT_DURATION_SECONDS = Histogram(
    "viralsense_input_duration_seconds",
    "Distribusi fitur input duration_seconds untuk deteksi covariate shift",
    buckets=(5, 15, 25, 35, 45, 55, 65, 90, 120),
)
ACTIVE_MODEL_INFO = Gauge(
    "viralsense_model_info",
    "Metadata model aktif yang sedang dimuat pada replika",
    ["model_name", "model_version", "model_stage", "replica"],
)


def _utc_now_iso() -> str:
    """Mengembalikan timestamp UTC ISO-8601 tanpa DeprecationWarning."""
    return datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None).isoformat()


def _load_pyfunc_checked(uri: str) -> Any:
    """Memuat model MLflow pyfunc dan memastikan objek model tidak None."""
    loaded = mlflow.pyfunc.load_model(uri)
    if loaded is None:
        raise RuntimeError(f"mlflow.pyfunc.load_model('{uri}') mengembalikan None.")
    return loaded


def _find_local_model_artifact(model_id: Optional[str] = None) -> Optional[Path]:
    """Mencari direktori artefak MLmodel lokal pada struktur MLflow 2.x maupun 3.x."""
    search_roots = [PROJECT_ROOT / "mlruns", Path("/mlflow/artifacts")]
    for root in search_roots:
        if not root.exists():
            continue
        if model_id:
            specific = list(root.glob(f"**/models/{model_id}/artifacts"))
            for cand in specific:
                if (cand / "MLmodel").exists():
                    return cand
        for pattern in ("**/models/*/artifacts", "**/artifacts/model"):
            for cand in sorted(root.glob(pattern), reverse=True):
                if (cand / "MLmodel").exists():
                    return cand
    return None


def _lookup_model_from_sqlite(model_name: str, stage: str) -> Tuple[Optional[str], Optional[str]]:
    """Fallback ringan membaca versi & model_id aktif langsung dari mlflow.db."""
    for db_path in (PROJECT_ROOT / "mlflow.db", Path("/mlflow/mlflow.db")):
        if not db_path.exists():
            continue
        try:
            with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
                row = conn.execute(
                    "SELECT version, source FROM model_versions "
                    "WHERE name = ? AND current_stage = ? "
                    "ORDER BY version DESC LIMIT 1",
                    (model_name, stage),
                ).fetchone()
            if row:
                ver = f"v{row[0]}"
                src = str(row[1] or "")
                mid = src.split("models:/", 1)[1].strip("/") if src.startswith("models:/") else None
                return ver, mid
        except Exception:
            continue
    return None, None


def load_model_with_fallback(
    tracking_uri: str,
    model_name: str,
    stage: str,
    max_retries: int = 2,
    retry_delay: float = 1.0,
) -> Tuple[Any, str, Optional[str]]:
    """Memuat model dari MLflow Registry dengan strategi toleransi kesalahan (fault-tolerant)."""
    mlflow.set_tracking_uri(tracking_uri)
    logger.info(f"Menghubungi MLflow Tracking Server di: {tracking_uri}")

    primary_uri = f"models:/{model_name}/{stage}"
    last_error = None
    version_str = None
    resolved_model_id = None

    # Ambil metadata versi dan model_id dari MLflowClient terlebih dahulu
    try:
        client = MlflowClient(tracking_uri=tracking_uri)
        latest_v = client.get_latest_versions(model_name, stages=[stage])
        if latest_v:
            version_str = f"v{latest_v[0].version}"
            src = str(latest_v[0].source or "")
            if src.startswith("models:/"):
                resolved_model_id = src.split("models:/", 1)[1].strip("/")
    except Exception as e_client:
        logger.warning(f"Gagal mengambil metadata versi dari client: {e_client}")

    if not resolved_model_id:
        sql_ver, sql_mid = _lookup_model_from_sqlite(model_name, stage)
        version_str = version_str or sql_ver
        resolved_model_id = sql_mid

    # Percobaan pemuatan utama melalui tracking_uri
    for attempt in range(1, max_retries + 1):
        try:
            logger.info(
                f"[Percobaan {attempt}/{max_retries}] Memuat model dari URI: '{primary_uri}'..."
            )
            loaded_model = _load_pyfunc_checked(primary_uri)
            logger.info(
                f"✅ Model '{model_name}' (Stage: {stage}) berhasil dimuat dari {tracking_uri}!"
            )
            return loaded_model, primary_uri, version_str or "v2"
        except Exception as e:
            last_error = e
            logger.warning(
                f"Gagal memuat model dari '{primary_uri}' (Percobaan {attempt}): {e}"
            )
            if attempt < max_retries:
                time.sleep(retry_delay)

    # Fallback 0: Resolusi artefak lokal berdasarkan model_id dari tracking server
    if resolved_model_id:
        matched_dir = _find_local_model_artifact(resolved_model_id)
        if matched_dir is not None:
            logger.info(
                f"🔄 Menggunakan artefak lokal tersinkronisasi dari Registry ({resolved_model_id}): '{matched_dir}'..."
            )
            try:
                loaded_model = _load_pyfunc_checked(str(matched_dir))
                return loaded_model, str(matched_dir), version_str or "v2"
            except Exception as e_matched:
                logger.warning(f"Gagal memuat artefak {resolved_model_id}: {e_matched}")

    # Fallback 1: Coba akses basis data lokal SQLite jika ada
    local_sqlite = PROJECT_ROOT / "mlflow.db"
    if local_sqlite.exists():
        fallback_uri = f"sqlite:///{local_sqlite.resolve()}"
        logger.info(f"🔄 Menggunakan Fallback 1: Database SQLite lokal '{fallback_uri}'...")
        try:
            mlflow.set_tracking_uri(fallback_uri)
            loaded_model = _load_pyfunc_checked(primary_uri)
            logger.info("✅ Model berhasil dimuat melalui Fallback SQLite lokal!")
            return loaded_model, primary_uri, version_str or "v2-fallback-local"
        except Exception as e_local:
            logger.warning(f"Fallback SQLite lokal gagal: {e_local}")

    # Fallback 2: Coba muat direktori artefak lokal langsung dari mlruns (MLflow 2.x & 3.x)
    artifact_dir = _find_local_model_artifact()
    if artifact_dir is not None:
        artifact_path = str(artifact_dir)
        logger.info(f"🔄 Menggunakan Fallback 2: Artefak direktori langsung '{artifact_path}'...")
        try:
            loaded_model = _load_pyfunc_checked(artifact_path)
            logger.info("✅ Model berhasil dimuat melalui Fallback direktori artefak!")
            return loaded_model, artifact_path, version_str or "v2-local-artifact"
        except Exception as e_art:
            logger.error(f"Fallback direktori artefak gagal: {e_art}")

    raise RuntimeError(
        f"Kritikal: Tidak dapat memuat model '{model_name}' dari tracking server maupun fallback: {last_error}"
    )


def get_model() -> Any:
    """Mengambil instance model aktif, memuat secara lazy jika belum diinisialisasi."""
    if app_state["model"] is None:
        try:
            model, resolved_uri, version_str = load_model_with_fallback(
                tracking_uri=app_state.get("tracking_uri") or MLFLOW_TRACKING_URI,
                model_name=MODEL_NAME,
                stage=MODEL_STAGE,
            )
            app_state["model"] = model
            app_state["model_uri"] = resolved_uri
            app_state["model_version"] = version_str or "v2"
            app_state["loaded_at"] = _utc_now_iso()
            ACTIVE_MODEL_INFO.labels(
                model_name=MODEL_NAME,
                model_version=app_state["model_version"],
                model_stage=app_state["model_stage"],
                replica=REPLICA_ID,
            ).set(1)
        except Exception as e:
            logger.error(f"Gagal memuat model secara lazy: {e}")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Model MLflow belum siap atau tidak dapat dimuat: {e}",
            )
    return app_state["model"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manajemen siklus hidup aplikasi FastAPI untuk inisialisasi model ML saat startup."""
    logger.info("===================================================================")
    logger.info("   MEMULAI LAYANAN INFERENSI MODEL VIRALSENSE (API-SERVICE)        ")
    logger.info("===================================================================")

    try:
        _ = get_model()
        logger.info(
            f"Layanan inferensi siap melayani request pada stage: '{MODEL_STAGE}' "
            f"(Versi: {app_state['model_version']})."
        )
    except Exception as e:
        logger.warning(f"Peringatan startup: Model akan dimuat saat request pertama: {e}")

    yield

    # Cleanup saat shutdown
    logger.info("Menghentikan layanan inferensi API ViralSense. Membersihkan memori...")
    app_state["model"] = None


# Inisialisasi Aplikasi FastAPI
app = FastAPI(
    title="ViralSense Virality Prediction Service",
    description=(
        "API Inferensi Layanan Terdistribusi untuk Memprediksi Skor dan Probabilitas "
        "Viralitas Konten Video YouTube Shorts. Terintegrasi dengan MLflow Model Registry."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


FEATURE_COLUMNS = [
    "duration_seconds",
    "video_age_hours",
    "engagement_rate",
    "comment_to_like_ratio",
    "caption_length",
    "word_count",
    "has_hook_question",
]


def _prepare_dataframe_from_records(records: List[Dict[str, Any]]) -> pd.DataFrame:
    """Mengonversi list dictionary fitur ke DataFrame dengan tipe data skema MLflow."""
    df = pd.DataFrame(records)
    missing_cols = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Kolom fitur tidak lengkap: {missing_cols}")
    df = df[FEATURE_COLUMNS].copy()
    df["duration_seconds"] = df["duration_seconds"].astype(np.int32)
    df["video_age_hours"] = df["video_age_hours"].astype(np.float64)
    df["engagement_rate"] = df["engagement_rate"].astype(np.float64)
    df["comment_to_like_ratio"] = df["comment_to_like_ratio"].astype(np.float64)
    df["caption_length"] = df["caption_length"].astype(np.int64)
    df["word_count"] = df["word_count"].astype(np.int64)
    df["has_hook_question"] = df["has_hook_question"].astype(np.int64)
    return df


def _prepare_dataframe(features_list: List[VideoFeatures]) -> pd.DataFrame:
    """Mengonversi payload Pydantic ke DataFrame dengan tipe data skema MLflow yang ketat."""
    return _prepare_dataframe_from_records([f.model_dump() for f in features_list])


def _extract_probabilities(model: Any, df: pd.DataFrame, preds: List[int]) -> List[float]:
    """Mengambil probabilitas kelas positif (viral) dari wrapper pyfunc/sklearn."""
    try:
        estimator = model
        if hasattr(model, "_model_impl"):
            impl = model._model_impl
            estimator = getattr(impl, "sklearn_model", impl)
        if hasattr(estimator, "predict_proba"):
            probs = estimator.predict_proba(df)
            return [float(row[1]) for row in probs]
    except Exception as exc:
        logger.debug(f"Gagal mengekstrak predict_proba, menggunakan fallback biner: {exc}")
    return [1.0 if int(p) == 1 else 0.0 for p in preds]


def _record_inference_metrics(
    endpoint: str,
    status_code: int,
    latency_seconds: float,
    preds: Optional[List[int]] = None,
    probs: Optional[List[float]] = None,
    df: Optional[pd.DataFrame] = None,
) -> None:
    """Mencatat metrik operasional, latensi, kelas prediksi, dan distribusi drift ke Prometheus."""
    model_version = app_state.get("model_version") or "unknown"
    INFERENCE_REQUESTS_TOTAL.labels(
        endpoint=endpoint,
        status_code=str(status_code),
        replica=REPLICA_ID,
    ).inc()
    INFERENCE_LATENCY_SECONDS.labels(
        endpoint=endpoint,
        model_version=model_version,
    ).observe(latency_seconds)

    if preds is not None and probs is not None:
        for pred_val, prob_val in zip(preds, probs):
            class_label = "viral" if int(pred_val) == 1 else "non_viral"
            PREDICTION_CLASS_TOTAL.labels(
                predicted_class=class_label,
                model_version=model_version,
                replica=REPLICA_ID,
            ).inc()
            PREDICTION_PROBABILITY.labels(
                endpoint=endpoint,
                model_version=model_version,
            ).observe(float(prob_val))
            PREDICTION_CONFIDENCE.labels(model_version=model_version).observe(
                abs(float(prob_val) - 0.5) * 2.0
            )

    if df is not None and not df.empty:
        for eng_rate in df["engagement_rate"].tolist():
            INPUT_ENGAGEMENT_RATE.observe(float(eng_rate))
        for dur in df["duration_seconds"].tolist():
            INPUT_DURATION_SECONDS.observe(float(dur))


def _execute_inference(
    endpoint: str, df: pd.DataFrame, response: Optional[Response] = None
) -> Tuple[List[int], List[float], float]:
    """Menjalankan inferensi model dan mencatat metrik Prometheus secara seragam."""
    model = get_model()
    start_time = time.perf_counter()
    try:
        raw_preds = model.predict(df)
        preds = [int(p) for p in raw_preds]
    except Exception as e:
        elapsed = time.perf_counter() - start_time
        _record_inference_metrics(endpoint=endpoint, status_code=500, latency_seconds=elapsed)
        logger.error(f"Gagal mengeksekusi inferensi pada {endpoint}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Terjadi kesalahan saat memproses prediksi: {str(e)}",
        )

    elapsed = time.perf_counter() - start_time
    probs = _extract_probabilities(model, df, preds)
    _record_inference_metrics(
        endpoint=endpoint,
        status_code=200,
        latency_seconds=elapsed,
        preds=preds,
        probs=probs,
        df=df,
    )
    if response is not None:
        response.headers["X-Replica-Id"] = REPLICA_ID
    return preds, probs, elapsed * 1000.0


@app.get("/", tags=["General"])
async def root():
    """Endpoint indeks yang memberikan deskripsi layanan dan tautan dokumentasi."""
    return {
        "service": "ViralSense Model Inference Service",
        "status": "online",
        "replica": REPLICA_ID,
        "documentation": "/docs",
        "health_check": "/health",
        "metrics": "/metrics",
        "model_info": "/model-info",
        "mlflow_tracking_server": app_state["tracking_uri"],
        "active_model": {
            "name": MODEL_NAME,
            "stage": app_state["model_stage"],
            "version": app_state["model_version"],
            "loaded": app_state["model"] is not None,
        },
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Pemeriksaan kesehatan sistem dan status koneksi ke model MLflow."""
    is_loaded = app_state["model"] is not None
    if not is_loaded:
        try:
            _ = get_model()
            is_loaded = True
        except Exception:
            is_loaded = False

    return HealthResponse(
        status="healthy" if is_loaded else "degraded",
        mlflow_tracking_uri=app_state["tracking_uri"],
        model_name=MODEL_NAME,
        model_stage=app_state["model_stage"],
        model_version=app_state["model_version"],
        model_loaded=is_loaded,
    )


@app.get("/ping", tags=["Health"])
async def ping():
    """Endpoint health check kompatibel MLflow Serving untuk Docker & Nginx LB."""
    _ = get_model()
    return {"status": "ok", "replica": REPLICA_ID}


@app.get("/metrics", tags=["Monitoring"])
async def metrics():
    """Mengekspos metrik operasional, sumber daya, dan performa model untuk Prometheus."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/model-info", tags=["Model Registry"])
async def model_info():
    """Mengembalikan informasi teknis model yang sedang aktif di layanan inferensi."""
    _ = get_model()
    return {
        "model_name": MODEL_NAME,
        "stage": app_state["model_stage"],
        "version": app_state["model_version"],
        "model_uri": app_state["model_uri"],
        "tracking_uri": app_state["tracking_uri"],
        "loaded_at": app_state["loaded_at"],
        "replica": REPLICA_ID,
        "feature_signature": [
            "duration_seconds (int32)",
            "video_age_hours (float64)",
            "engagement_rate (float64)",
            "comment_to_like_ratio (float64)",
            "caption_length (int64)",
            "word_count (int64)",
            "has_hook_question (int64)",
        ],
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
async def predict_single(features: VideoFeatures, response: Response):
    """Menjalankan inferensi real-time untuk sebuah sampel video YouTube Shorts."""
    df = _prepare_dataframe([features])
    preds, probs, latency_ms = _execute_inference("/predict", df, response=response)
    pred_val = preds[0]
    probability = probs[0]

    return PredictionResponse(
        is_viral=pred_val,
        virality_probability=probability,
        prediction_label="Viral" if pred_val == 1 else "Non-Viral",
        latency_ms=round(latency_ms, 3),
        model_version=app_state["model_version"],
        model_stage=app_state["model_stage"],
        timestamp=_utc_now_iso(),
    )


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Inference"])
async def predict_batch(batch_req: BatchPredictionRequest, response: Response):
    """Menjalankan inferensi batch untuk beberapa data video sekaligus."""
    if not batch_req.items:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Daftar item untuk inferensi batch tidak boleh kosong.",
        )

    df = _prepare_dataframe(batch_req.items)
    preds, probs, total_latency_ms = _execute_inference("/predict/batch", df, response=response)
    per_item_latency = total_latency_ms / len(batch_req.items)

    now_iso = _utc_now_iso()
    predictions = [
        PredictionResponse(
            is_viral=p_val,
            virality_probability=prob_val,
            prediction_label="Viral" if p_val == 1 else "Non-Viral",
            latency_ms=round(per_item_latency, 3),
            model_version=app_state["model_version"],
            model_stage=app_state["model_stage"],
            timestamp=now_iso,
        )
        for p_val, prob_val in zip(preds, probs)
    ]

    return BatchPredictionResponse(
        predictions=predictions,
        total_items=len(predictions),
        batch_latency_ms=round(total_latency_ms, 3),
    )


@app.post("/invocations", tags=["Inference"])
async def invocations(request: Request, response: Response):
    """Endpoint inferensi kompatibel MLflow Models Serving (/invocations)."""
    try:
        payload = await request.json()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Payload JSON tidak valid: {exc}",
        )

    records: List[Dict[str, Any]] = []
    if isinstance(payload, dict) and "dataframe_split" in payload:
        split = payload["dataframe_split"]
        columns = split.get("columns", [])
        rows = split.get("data", [])
        records = [dict(zip(columns, row)) for row in rows]
    elif isinstance(payload, dict) and "dataframe_records" in payload:
        records = payload["dataframe_records"]
    elif isinstance(payload, dict) and ("inputs" in payload or "instances" in payload):
        raw_items = payload.get("inputs") or payload.get("instances") or []
        if raw_items and isinstance(raw_items[0], list):
            records = [dict(zip(FEATURE_COLUMNS, row)) for row in raw_items]
        else:
            records = raw_items
    else:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Format payload harus menggunakan 'dataframe_split' atau 'dataframe_records'.",
        )

    if not records:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Daftar data inferensi tidak boleh kosong.",
        )

    try:
        df = _prepare_dataframe_from_records(records)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Skema kolom fitur tidak sesuai: {exc}",
        )

    preds, _, _ = _execute_inference("/invocations", df, response=response)
    return {"predictions": preds}


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("src.api.app:app", host=host, port=port, reload=False)

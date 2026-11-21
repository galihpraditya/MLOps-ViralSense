"""FastAPI Model Inference Service - ViralSense MLOps.

Layanan ini mengorkestrasi inferensi model prediksi viralitas video short-form (YouTube Shorts).
Model dimuat secara dinamis dari MLflow Model Registry (layanan mlflow-server) melalui protokol
jaringan terdistribusi dengan mekanisme fallback otomatis jika server tracking sedang startup.
"""

import datetime
import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, status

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

# Global state untuk menyimpan model dan metadata
app_state: Dict[str, Any] = {
    "model": None,
    "model_uri": None,
    "model_version": None,
    "model_stage": MODEL_STAGE,
    "tracking_uri": MLFLOW_TRACKING_URI,
    "loaded_at": None,
}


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

    # Percobaan pemuatan utama melalui tracking_uri (hanya jika tracking_uri bukan remote yg down)
    for attempt in range(1, max_retries + 1):
        try:
            logger.info(
                f"[Percobaan {attempt}/{max_retries}] Memuat model dari URI: '{primary_uri}'..."
            )
            loaded_model = mlflow.pyfunc.load_model(primary_uri)

            # Coba ambil nomor versi model dari MLflowClient
            version_str = None
            try:
                client = MlflowClient(tracking_uri=tracking_uri)
                latest_v = client.get_latest_versions(model_name, stages=[stage])
                if latest_v:
                    version_str = f"v{latest_v[0].version}"
            except Exception as e_client:
                logger.warning(f"Gagal mengambil metadata versi dari client: {e_client}")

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

    # Fallback 1: Coba akses basis data lokal SQLite jika ada
    local_sqlite = PROJECT_ROOT / "mlflow.db"
    if local_sqlite.exists():
        fallback_uri = f"sqlite:///{local_sqlite.resolve()}"
        logger.info(f"🔄 Menggunakan Fallback 1: Database SQLite lokal '{fallback_uri}'...")
        try:
            mlflow.set_tracking_uri(fallback_uri)
            loaded_model = mlflow.pyfunc.load_model(primary_uri)
            logger.info("✅ Model berhasil dimuat melalui Fallback SQLite lokal!")
            return loaded_model, primary_uri, "v2-fallback-local"
        except Exception as e_local:
            logger.warning(f"Fallback SQLite lokal gagal: {e_local}")

    # Fallback 2: Coba muat direktori artefak lokal langsung dari mlruns
    candidate_dirs = list((PROJECT_ROOT / "mlruns").glob("**/artifacts/model"))
    if candidate_dirs:
        artifact_path = str(candidate_dirs[0])
        logger.info(f"🔄 Menggunakan Fallback 2: Artefak direktori langsung '{artifact_path}'...")
        try:
            loaded_model = mlflow.pyfunc.load_model(artifact_path)
            logger.info("✅ Model berhasil dimuat melalui Fallback direktori artefak!")
            return loaded_model, artifact_path, "v2-local-artifact"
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
            app_state["loaded_at"] = datetime.datetime.utcnow().isoformat()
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


def _prepare_dataframe(features_list: List[VideoFeatures]) -> pd.DataFrame:
    """Mengonversi payload Pydantic ke DataFrame dengan tipe data skema MLflow yang ketat."""
    records = [f.model_dump() for f in features_list]
    df = pd.DataFrame(records)
    df["duration_seconds"] = df["duration_seconds"].astype(np.int32)
    df["video_age_hours"] = df["video_age_hours"].astype(np.float64)
    df["engagement_rate"] = df["engagement_rate"].astype(np.float64)
    df["comment_to_like_ratio"] = df["comment_to_like_ratio"].astype(np.float64)
    df["caption_length"] = df["caption_length"].astype(np.int64)
    df["word_count"] = df["word_count"].astype(np.int64)
    df["has_hook_question"] = df["has_hook_question"].astype(np.int64)
    return df


@app.get("/", tags=["General"])
async def root():
    """Endpoint indeks yang memberikan deskripsi layanan dan tautan dokumentasi."""
    return {
        "service": "ViralSense Model Inference Service",
        "status": "online",
        "documentation": "/docs",
        "health_check": "/health",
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
async def predict_single(features: VideoFeatures):
    """Menjalankan inferensi real-time untuk sebuah sampel video YouTube Shorts."""
    model = get_model()
    start_time = time.perf_counter()
    try:
        df = _prepare_dataframe([features])
        raw_pred = model.predict(df)
        pred_val = int(raw_pred[0])
    except Exception as e:
        logger.error(f"Gagal mengeksekusi inferensi: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Terjadi kesalahan saat memproses prediksi: {str(e)}",
        )

    latency_ms = (time.perf_counter() - start_time) * 1000.0

    # Estimasi probabilitas jika tersedia
    probability = None
    try:
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(df)
            probability = float(probs[0][1])
        elif hasattr(model, "_model_impl") and hasattr(
            model._model_impl, "predict_proba"
        ):
            probs = model._model_impl.predict_proba(df)
            probability = float(probs[0][1])
    except Exception:
        probability = 1.0 if pred_val == 1 else 0.0

    return PredictionResponse(
        is_viral=pred_val,
        virality_probability=probability,
        prediction_label="Viral" if pred_val == 1 else "Non-Viral",
        latency_ms=round(latency_ms, 3),
        model_version=app_state["model_version"],
        model_stage=app_state["model_stage"],
        timestamp=datetime.datetime.utcnow().isoformat(),
    )


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Inference"])
async def predict_batch(batch_req: BatchPredictionRequest):
    """Menjalankan inferensi batch untuk beberapa data video sekaligus."""
    model = get_model()

    if not batch_req.items:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Daftar item untuk inferensi batch tidak boleh kosong.",
        )

    total_start_time = time.perf_counter()
    try:
        df = _prepare_dataframe(batch_req.items)
        preds = model.predict(df)
    except Exception as e:
        logger.error(f"Gagal mengeksekusi inferensi batch: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Terjadi kesalahan pada inferensi batch: {str(e)}",
        )

    total_latency_ms = (time.perf_counter() - total_start_time) * 1000.0
    per_item_latency = total_latency_ms / len(batch_req.items)

    predictions = []
    now_iso = datetime.datetime.utcnow().isoformat()
    for idx, p in enumerate(preds):
        p_val = int(p)
        predictions.append(
            PredictionResponse(
                is_viral=p_val,
                virality_probability=1.0 if p_val == 1 else 0.0,
                prediction_label="Viral" if p_val == 1 else "Non-Viral",
                latency_ms=round(per_item_latency, 3),
                model_version=app_state["model_version"],
                model_stage=app_state["model_stage"],
                timestamp=now_iso,
            )
        )

    return BatchPredictionResponse(
        predictions=predictions,
        total_items=len(predictions),
        batch_latency_ms=round(total_latency_ms, 3),
    )


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("src.api.app:app", host=host, port=port, reload=False)

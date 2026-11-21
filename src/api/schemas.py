"""Skema Data Pydantic untuk Validasi Input/Output API Inferensi ViralSense."""

from typing import List, Optional
from pydantic import BaseModel, Field


class VideoFeatures(BaseModel):
    """Skema fitur input untuk inferensi video short-form tunggal."""

    duration_seconds: int = Field(
        ...,
        description="Durasi video dalam detik (format short-form: 1-60 detik)",
        example=15,
        ge=1,
        le=120,
    )
    video_age_hours: float = Field(
        ...,
        description="Umur video sejak dipublikasikan dalam jam",
        example=4.5,
        ge=0.0,
    )
    engagement_rate: float = Field(
        ...,
        description="Rasio interaksi (likes + comments) terhadap total views",
        example=0.125,
        ge=0.0,
    )
    comment_to_like_ratio: float = Field(
        ...,
        description="Rasio komentar terhadap jumlah likes",
        example=0.18,
        ge=0.0,
    )
    caption_length: int = Field(
        ...,
        description="Jumlah karakter pada judul / caption video",
        example=95,
        ge=0,
    )
    word_count: int = Field(
        ...,
        description="Jumlah kata pada judul / caption video",
        example=14,
        ge=0,
    )
    has_hook_question: int = Field(
        ...,
        description="Indikator adanya kalimat tanya/hook (1 jika ada, 0 jika tidak)",
        example=1,
        ge=0,
        le=1,
    )


class PredictionResponse(BaseModel):
    """Skema respons hasil inferensi viralitas video."""

    is_viral: int = Field(
        ..., description="Prediksi biner kelas viralitas (1: Viral, 0: Non-Viral)"
    )
    virality_probability: Optional[float] = Field(
        None, description="Probabilitas video menjadi viral (rentang 0.0 - 1.0)"
    )
    prediction_label: str = Field(
        ..., description="Label prediktif yang mudah dibaca ('Viral' atau 'Non-Viral')"
    )
    latency_ms: float = Field(
        ..., description="Waktu pemrosesan inferensi dalam milidetik"
    )
    model_version: Optional[str] = Field(
        None, description="Versi model MLflow yang aktif"
    )
    model_stage: Optional[str] = Field(
        None, description="Tahap/stage model di Model Registry"
    )
    timestamp: str = Field(
        ..., description="Stempel waktu inferensi dijalankan (format ISO 8601)"
    )


class BatchPredictionRequest(BaseModel):
    """Skema permintaan inferensi untuk kumpulan beberapa video."""

    items: List[VideoFeatures] = Field(
        ..., description="Daftar objek VideoFeatures yang akan diproses secara batch"
    )


class BatchPredictionResponse(BaseModel):
    """Skema respons hasil inferensi batch."""

    predictions: List[PredictionResponse] = Field(
        ..., description="Daftar hasil prediksi per item video"
    )
    total_items: int = Field(..., description="Jumlah total video yang diproses")
    batch_latency_ms: float = Field(
        ..., description="Total durasi eksekusi inferensi batch dalam milidetik"
    )


class HealthResponse(BaseModel):
    """Skema respons pemeriksaan kesehatan dan kesiapan sistem (health check)."""

    status: str = Field(..., description="Status operasional layanan ('healthy'/'degraded')")
    mlflow_tracking_uri: str = Field(
        ..., description="URI server MLflow Tracking yang terhubung"
    )
    model_name: str = Field(..., description="Nama model terdaftar di MLflow Registry")
    model_stage: str = Field(..., description="Stage model aktif (misal: 'Production')")
    model_version: Optional[str] = Field(
        None, description="Versi model yang berhasil dimuat"
    )
    model_loaded: bool = Field(
        ..., description="Apakah model telah siap dan terpasang di memori runtime"
    )

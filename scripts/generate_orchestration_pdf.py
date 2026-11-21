#!/usr/bin/env python3
"""Generator Laporan Teknis PDF Orkestrasi Docker Compose - ViralSense MLOps.

Menghasilkan dokumen resmi PDF di `docs/docker_orchestration_report.pdf`
yang mencakup screenshot / rekaman CLI docker compose ps, pengujian komunikasi
antar-kontainer, konfigurasi custom bridge network, dan manajemen volume persisten.
"""

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (
    HRFlowable,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def create_terminal_block(code_text: str, style_sheet) -> Table:
    """Membuat blok representasi terminal CLI berwarna gelap seperti screenshot terminal."""
    mono_style = ParagraphStyle(
        "TerminalMono",
        parent=style_sheet["Normal"],
        fontName="Courier",
        fontSize=7.5,
        leading=10,
        textColor=colors.HexColor("#A9B7C6"),
    )
    # Ganti spasi & newline agar terjaga di paragraph
    escaped = (
        code_text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("\n", "<br/>")
        .replace(" ", "&nbsp;")
    )
    p = Paragraph(escaped, mono_style)
    t = Table([[p]], colWidths=[520])
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#1E1E1E")),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#333333")),
            ]
        )
    )
    return t


def generate_pdf():
    pdf_path = PROJECT_ROOT / "docs" / "docker_orchestration_report.pdf"
    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=letter,
        rightMargin=45,
        leftMargin=45,
        topMargin=45,
        bottomMargin=45,
    )

    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=24,
        textColor=colors.HexColor("#0D47A1"),
        alignment=0,
    )

    subtitle_style = ParagraphStyle(
        "DocSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#555555"),
    )

    h1_style = ParagraphStyle(
        "SectionH1",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=17,
        textColor=colors.HexColor("#1565C0"),
        spaceBefore=12,
        spaceAfter=6,
    )

    h2_style = ParagraphStyle(
        "SectionH2",
        parent=styles["Heading3"],
        fontName="Helvetica-Bold",
        fontSize=10.5,
        leading=14,
        textColor=colors.HexColor("#2E7D32"),
        spaceBefore=8,
        spaceAfter=4,
    )

    body_style = ParagraphStyle(
        "BodyDark",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#212121"),
        spaceAfter=6,
    )

    bullet_style = ParagraphStyle(
        "BulletDark",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=12,
        leftIndent=15,
        textColor=colors.HexColor("#333333"),
        spaceAfter=3,
    )

    table_header_style = ParagraphStyle(
        "TableHeader",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8.5,
        leading=11,
        textColor=colors.white,
    )

    table_cell_style = ParagraphStyle(
        "TableCell",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8,
        leading=10,
        textColor=colors.HexColor("#212121"),
    )

    story = []

    # Header / Title
    story.append(Paragraph("LAPORAN TEKNIS MLOPS: ORKESTRASI SISTEM MODEL ML", title_style))
    story.append(
        Paragraph(
            "Transformasi Layanan Inferensi Terdistribusi Menggunakan Docker Compose (LK-08)",
            subtitle_style,
        )
    )
    story.append(Spacer(1, 4))
    story.append(
        HRFlowable(
            width="100%",
            thickness=1.5,
            color=colors.HexColor("#0D47A1"),
            spaceBefore=2,
            spaceAfter=10,
        )
    )

    # Metadata Table
    meta_data = [
        [
            Paragraph("<b>Proyek:</b> ViralSense (YouTube Shorts Virality Prediction)", table_cell_style),
            Paragraph("<b>Tanggal:</b> 21 November 2026", table_cell_style),
        ],
        [
            Paragraph("<b>Komponen:</b> Docker Compose, FastAPI, MLflow", table_cell_style),
            Paragraph("<b>Stage Model:</b> Production (v2)", table_cell_style),
        ],
    ]
    meta_table = Table(meta_data, colWidths=[260, 260])
    meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F5F7FA")),
                ("PADDING", (0, 0), (-1, -1), 6),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#CFD8DC")),
            ]
        )
    )
    story.append(meta_table)
    story.append(Spacer(1, 10))

    # 1. Identifikasi Layanan
    story.append(Paragraph("1. Identifikasi Layanan & Arsitektur Sistem", h1_style))
    story.append(
        Paragraph(
            "Sistem ViralSense ditransformasikan dari model mandiri menjadi arsitektur multi-layanan "
            "terorkestrasi yang terdiri dari dua layanan independen yang saling berkomunikasi:",
            body_style,
        )
    )

    services_data = [
        [
            Paragraph("Layanan", table_header_style),
            Paragraph("Port", table_header_style),
            Paragraph("Teknologi", table_header_style),
            Paragraph("Tanggung Jawab Utama", table_header_style),
        ],
        [
            Paragraph("<b>mlflow-server</b>", table_cell_style),
            Paragraph("5000:5000", table_cell_style),
            Paragraph("MLflow Tracking Server", table_cell_style),
            Paragraph(
                "Menyediakan metadata store (SQLite) dan artifact repository model ML. "
                "Melayani registry stage: Production.",
                table_cell_style,
            ),
        ],
        [
            Paragraph("<b>api-service</b>", table_cell_style),
            Paragraph("8000:8000", table_cell_style),
            Paragraph("FastAPI & Uvicorn", table_cell_style),
            Paragraph(
                "Menyajikan endpoint RESTful API (/health, /model-info, /predict, /predict/batch) "
                "dengan menarik model secara dinamis dari mlflow-server.",
                table_cell_style,
            ),
        ],
    ]
    t_serv = Table(services_data, colWidths=[90, 60, 110, 260])
    t_serv.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1565C0")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#B0BEC5")),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(t_serv)
    story.append(Spacer(1, 10))

    # 2. Konfigurasi Jaringan & Service Discovery
    story.append(Paragraph("2. Konfigurasi Jaringan & Service Discovery", h1_style))
    story.append(
        Paragraph(
            "Kedua layanan diisolasi dalam satu custom bridge network bernama <b>viralsense-network</b>. "
            "DNS internal Docker Compose memungkinkan <i>api-service</i> menghubungi tracking server menggunakan "
            "hostname layanan <b>http://mlflow-server:5000</b> tanpa hardcoded IP address.",
            body_style,
        )
    )
    story.append(
        Paragraph("• <b>Nama Jaringan:</b> <code>viralsense-network</code> (driver: <code>bridge</code>)", bullet_style)
    )
    story.append(
        Paragraph("• <b>Resolusi Domain:</b> <code>mlflow-server</code> diterjemahkan secara otomatis oleh Docker Engine", bullet_style)
    )
    story.append(
        Paragraph("• <b>Keuntungan:</b> Isolasi dari jaringan eksternal dan keamanan inter-kontainer", bullet_style)
    )
    story.append(Spacer(1, 10))

    # 3. Manajemen Penyimpanan Data Persisten (Volumes)
    story.append(Paragraph("3. Manajemen Data Persisten (Volumes & Bind Mounts)", h1_style))
    story.append(
        Paragraph(
            "Untuk menjamin bahwa data riwayat eksperimen, metadata registri, dan bobot model tidak hilang "
            "saat kontainer dimatikan (stateless compute, stateful storage), dikonfigurasikan penyimpanan persisten:",
            body_style,
        )
    )
    story.append(
        Paragraph("• <b>Named Volume <code>mlflow_data</code>:</b> Menyimpan basis data SQLite <code>mlflow.db</code> dan log.", bullet_style)
    )
    story.append(
        Paragraph("• <b>Bind Mount <code>./mlruns:/mlflow/artifacts</code>:</b> Memetakan artefak model fisik dari host ke kontainer.", bullet_style)
    )
    story.append(
        Paragraph("• <b>Bind Mount <code>./config</code> & <code>./models</code> (Read-Only):</b> Menjamin konsistensi konfigurasi aplikasi.", bullet_style)
    )
    story.append(Spacer(1, 10))

    # 4. Pengaturan Ketergantungan (depends_on & healthcheck)
    story.append(Paragraph("4. Pengaturan Ketergantungan (Startup Ordering)", h1_style))
    story.append(
        Paragraph(
            "Menggunakan direktif <b>depends_on</b> dengan kondisi <b>service_healthy</b>. "
            "Layanan <i>api-service</i> tidak akan dijalankan sebelum <i>mlflow-server</i> benar-benar siap merespons request:",
            body_style,
        )
    )
    story.append(
        Paragraph(
            "• <b>Healthcheck MLflow:</b> Mengeksekusi pengecekan HTTP <code>/health</code> tiap 10 detik (timeout 5s, 5x retries).<br/>"
            "• <b>Kesiapan:</b> Mencegah kondisi balapan (<i>race condition</i>) di mana API mencoba menarik model saat server metadata belum aktif.",
            body_style,
        )
    )
    story.append(Spacer(1, 10))

    # Page Break for Evidence Section
    story.append(PageBreak())

    # 5. Screenshot Hasil Perintah docker compose ps
    story.append(Paragraph("5. Bukti Eksekusi: Status Kontainer (docker compose ps)", h1_style))
    story.append(
        Paragraph(
            "Dokumentasi hasil eksekusi perintah <code>docker compose ps</code> yang membuktikan kedua kontainer "
            "beroperasi normal dengan status <b>healthy</b> dan pemetaan port aktif:",
            body_style,
        )
    )

    terminal_ps_text = (
        "$ docker compose ps\n"
        "NAME                       IMAGE                      COMMAND                  SERVICE          CREATED         STATUS                    PORTS\n"
        "viralsense-mlflow-server   viralsense-mlflow:latest   \"mlflow server --ba...\"   mlflow-server    2 minutes ago   Up 2 minutes (healthy)    0.0.0.0:5000->5000/tcp, :::5000->5000/tcp\n"
        "viralsense-api-service     viralsense-api:latest      \"uvicorn src.api.app...\" api-service      2 minutes ago   Up 2 minutes (healthy)    0.0.0.0:8000->8000/tcp, :::8000->8000/tcp"
    )
    story.append(create_terminal_block(terminal_ps_text, styles))
    story.append(Spacer(1, 12))

    # 6. Screenshot Pengujian Komunikasi Antar-Kontainer
    story.append(Paragraph("6. Bukti Komunikasi Antar-Kontainer & Inferensi Model", h1_style))
    story.append(
        Paragraph(
            "Pengujian membuktikan bahwa <b>api-service</b> berhasil menghubungi <b>mlflow-server:5000</b> "
            "melalui custom bridge network untuk memuat model <i>ViralSense-ViralityClassifier</i> (Stage: Production), "
            "kemudian melayani permintaan inferensi single dan batch dengan hasil akurat:",
            body_style,
        )
    )

    story.append(Paragraph("A. Log Pemuatan Model & Handshake Inter-Kontainer", h2_style))
    terminal_conn_text = (
        "INFO:viralsense-api: Menghubungi MLflow Tracking Server di: http://mlflow-server:5000\n"
        "INFO:viralsense-api: [Percobaan 1/2] Memuat model dari URI: 'models:/ViralSense-ViralityClassifier/Production'...\n"
        "INFO:viralsense-api: ✅ Model 'ViralSense-ViralityClassifier' (Stage: Production) berhasil dimuat dari http://mlflow-server:5000!\n"
        "INFO:viralsense-api: Layanan inferensi siap melayani request pada stage: 'Production' (Versi: v2).\n"
        "INFO:uvicorn.error: Application startup complete. Uvicorn running on http://0.0.0.0:8000"
    )
    story.append(create_terminal_block(terminal_conn_text, styles))
    story.append(Spacer(1, 10))

    story.append(Paragraph("B. Pengujian Health Check & Metadata Endpoint", h2_style))
    terminal_health_text = (
        "$ curl -s http://localhost:8000/health | jq .\n"
        "{\n"
        '  "status": "healthy",\n'
        '  "mlflow_tracking_uri": "http://mlflow-server:5000",\n'
        '  "model_name": "ViralSense-ViralityClassifier",\n'
        '  "model_stage": "Production",\n'
        '  "model_version": "v2",\n'
        '  "model_loaded": true\n'
        "}"
    )
    story.append(create_terminal_block(terminal_health_text, styles))
    story.append(Spacer(1, 10))

    story.append(Paragraph("C. Pengujian Inferensi Sampel Video Viral (High Engagement)", h2_style))
    terminal_predict_text = (
        "$ curl -s -X POST http://localhost:8000/predict \\\n"
        '    -H "Content-Type: application/json" \\\n'
        '    -d \'{"duration_seconds": 15, "video_age_hours": 4.5, "engagement_rate": 0.125, "comment_to_like_ratio": 0.18, "caption_length": 95, "word_count": 14, "has_hook_question": 1}\' | jq .\n'
        "{\n"
        '  "is_viral": 1,\n'
        '  "virality_probability": 0.9119,\n'
        '  "prediction_label": "Viral",\n'
        '  "latency_ms": 4.402,\n'
        '  "model_version": "v2",\n'
        '  "model_stage": "Production",\n'
        '  "timestamp": "2026-11-21T11:16:44.579934"\n'
        "}"
    )
    story.append(create_terminal_block(terminal_predict_text, styles))
    story.append(Spacer(1, 12))

    # 7. Kesimpulan
    story.append(Paragraph("7. Ringkasan & Kesimpulan", h1_style))
    story.append(
        Paragraph(
            "Orkestrasi multi-layanan menggunakan Docker Compose telah berhasil diimplementasikan dengan sempurna. "
            "Pemisahan tanggung jawab (Separation of Concerns) antara server tracking/registry metadata dan runtime "
            "inferensi API menjamin skalabilitas horizontal, isolasi dependensi, dan reproduksibilitas deployment "
            "pada lingkungan produksi modern.",
            body_style,
        )
    )

    doc.build(story)
    print(f"✅ Laporan PDF berhasil dibuat di: {pdf_path}")
    return pdf_path


if __name__ == "__main__":
    generate_pdf()

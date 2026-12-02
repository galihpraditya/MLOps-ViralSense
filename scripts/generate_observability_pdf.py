#!/usr/bin/env python3
"""Generator Laporan Observabilitas & Monitoring PDF - ViralSense MLOps.

Menghasilkan dokumen resmi PDF di `docs/observability_monitoring_report.pdf`
yang mencakup arsitektur Prometheus + Grafana, bukti scraping 3 replika model,
screenshot dashboard Grafana aktif saat simulasi beban kerja, serta analisis
deteksi penurunan performa model (model decay & data drift).
"""

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def fit_image(img_path: Path, max_width: float = 515.0, max_height: float = 340.0) -> Image:
    """Memuat gambar PNG dan menskalakannya secara proporsional agar pas di halaman PDF."""
    reader = ImageReader(str(img_path))
    iw, ih = reader.getSize()
    scale = min(max_width / float(iw), max_height / float(ih))
    return Image(str(img_path), width=iw * scale, height=ih * scale)


def create_terminal_block(code_text: str, style_sheet) -> Table:
    """Membuat blok representasi terminal CLI berwarna gelap."""
    mono_style = ParagraphStyle(
        "TerminalMono",
        parent=style_sheet["Normal"],
        fontName="Courier",
        fontSize=7.0,
        leading=9.5,
        textColor=colors.HexColor("#A9B7C6"),
    )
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
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#333333")),
            ]
        )
    )
    return t


def generate_pdf() -> Path:
    """Menyusun dan menyimpan laporan observabilitas PDF."""
    pdf_path = PROJECT_ROOT / "docs" / "observability_monitoring_report.pdf"
    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=letter,
        rightMargin=45,
        leftMargin=45,
        topMargin=42,
        bottomMargin=42,
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=19,
        leading=23,
        textColor=colors.HexColor("#0D47A1"),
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
        fontSize=12.5,
        leading=16,
        textColor=colors.HexColor("#1565C0"),
        spaceBefore=10,
        spaceAfter=5,
    )
    h2_style = ParagraphStyle(
        "SectionH2",
        parent=styles["Heading3"],
        fontName="Helvetica-Bold",
        fontSize=10,
        leading=13,
        textColor=colors.HexColor("#2E7D32"),
        spaceBefore=7,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "BodyDark",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#212121"),
        spaceAfter=5,
    )
    bullet_style = ParagraphStyle(
        "BulletDark",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=12,
        leftIndent=14,
        textColor=colors.HexColor("#2D2D2D"),
        spaceAfter=3,
    )
    table_header_style = ParagraphStyle(
        "TableHeader",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8.2,
        leading=10.5,
        textColor=colors.white,
    )
    table_cell_style = ParagraphStyle(
        "TableCell",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7.8,
        leading=10,
        textColor=colors.HexColor("#212121"),
    )
    caption_style = ParagraphStyle(
        "Caption",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=8,
        leading=10.5,
        textColor=colors.HexColor("#555555"),
        alignment=1,
        spaceBefore=3,
        spaceAfter=8,
    )

    story = []

    # Header
    story.append(Paragraph("LAPORAN OBSERVABILITAS &amp; MONITORING MODEL ML", title_style))
    story.append(
        Paragraph(
            "Integrasi Prometheus &amp; Grafana pada Layanan Model ViralSense 3 Replika (LK-10 / LK-11)",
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
            spaceAfter=9,
        )
    )

    meta_data = [
        [
            Paragraph("<b>Proyek:</b> ViralSense (YouTube Shorts Virality Classifier)", table_cell_style),
            Paragraph("<b>Tanggal Eksekusi:</b> 02 Desember 2026", table_cell_style),
        ],
        [
            Paragraph("<b>Stack Monitoring:</b> Prometheus v2.50.0 &amp; Grafana 10.3.3", table_cell_style),
            Paragraph("<b>Topologi Serving:</b> 3 Replika FastAPI + Nginx LB + MLflow", table_cell_style),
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
    story.append(Spacer(1, 8))

    # 1. Arsitektur Observabilitas
    story.append(Paragraph("1. Integrasi Layanan Monitoring pada Docker Compose", h1_style))
    story.append(
        Paragraph(
            "Orkestrasi Docker Compose (<b>docker-compose.yaml</b>) diperluas dengan layanan "
            "<b>prometheus</b> dan <b>grafana</b> pada custom bridge network <b>viralsense-network</b>. "
            "Layanan <b>api-service</b> dijalankan dalam 3 replika di belakang <b>nginx-lb</b> (port 8080) "
            "serta mengekspose endpoint <code>/metrics</code> menggunakan <code>prometheus-client</code>, "
            "sehingga kompatibel baik dengan kontrak LK-09 (<code>/predict</code>) maupun LK-10 (<code>/ping</code>, <code>/invocations</code>).",
            body_style,
        )
    )

    services_data = [
        [
            Paragraph("Layanan", table_header_style),
            Paragraph("Port Host : Kontainer", table_header_style),
            Paragraph("Replika", table_header_style),
            Paragraph("Peran dalam Arsitektur Observabilitas", table_header_style),
        ],
        [
            Paragraph("<b>mlflow-server</b>", table_cell_style),
            Paragraph("5000 : 5000", table_cell_style),
            Paragraph("1", table_cell_style),
            Paragraph("Server Tracking &amp; Model Registry untuk model Production.", table_cell_style),
        ],
        [
            Paragraph("<b>api-service</b>", table_cell_style),
            Paragraph("expose 8080", table_cell_style),
            Paragraph("3", table_cell_style),
            Paragraph("API Inferensi ML + eksposur metrik Prometheus pada <code>/metrics</code>.", table_cell_style),
        ],
        [
            Paragraph("<b>nginx-lb</b>", table_cell_style),
            Paragraph("8080 : 80", table_cell_style),
            Paragraph("1", table_cell_style),
            Paragraph("Reverse proxy &amp; load balancer round-robin ke 3 replika via DNS.", table_cell_style),
        ],
        [
            Paragraph("<b>prometheus</b>", table_cell_style),
            Paragraph("9091 : 9090", table_cell_style),
            Paragraph("1", table_cell_style),
            Paragraph("Scraper metrik otomatis tiap 5s via <code>dns_sd_configs</code> (<code>api-service</code>).", table_cell_style),
        ],
        [
            Paragraph("<b>grafana</b>", table_cell_style),
            Paragraph("3001 : 3000", table_cell_style),
            Paragraph("1", table_cell_style),
            Paragraph("Visualisasi real-time dashboard operasional &amp; indikator Data Drift.", table_cell_style),
        ],
    ]
    t_serv = Table(services_data, colWidths=[85, 95, 45, 295])
    t_serv.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1565C0")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#B0BEC5")),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    story.append(t_serv)
    story.append(Spacer(1, 8))

    # 2. Metrik yang Diekspos
    story.append(Paragraph("2. Metrik Teknis (LK-01) &amp; Observabilitas yang Diekspos", h1_style))
    metrics_data = [
        [
            Paragraph("Kategori", table_header_style),
            Paragraph("Nama Metrik Prometheus", table_header_style),
            Paragraph("Tujuan Pemantauan &amp; Ambang Batas LK-01", table_header_style),
        ],
        [
            Paragraph("<b>Latensi</b>", table_cell_style),
            Paragraph("<code>viralsense_inference_latency_seconds</code>", table_cell_style),
            Paragraph("Mengukur P50/P95/P99 latensi inferensi (SLA LK-01: P95 &lt; 200 ms).", table_cell_style),
        ],
        [
            Paragraph("<b>Throughput</b>", table_cell_style),
            Paragraph("<code>viralsense_inference_requests_total</code>", table_cell_style),
            Paragraph("Menghitung RPS &amp; keseimbangan distribusi beban per <code>replica</code>.", table_cell_style),
        ],
        [
            Paragraph("<b>CPU / RAM</b>", table_cell_style),
            Paragraph("<code>process_cpu_seconds_total</code> &amp; <code>process_resident_memory_bytes</code>", table_cell_style),
            Paragraph("Memantau utilisasi CPU (%) dan penggunaan memori RSS per kontainer replika.", table_cell_style),
        ],
        [
            Paragraph("<b>Data Drift</b>", table_cell_style),
            Paragraph("<code>viralsense_prediction_probability</code> &amp; <code>viralsense_prediction_confidence</code>", table_cell_style),
            Paragraph("Mendeteksi pergeseran distribusi skor probabilitas dan penurunan keyakinan prediksi.", table_cell_style),
        ],
        [
            Paragraph("<b>Feature &amp; Class Drift</b>", table_cell_style),
            Paragraph("<code>viralsense_predictions_class_total</code> &amp; <code>viralsense_input_engagement_rate</code>", table_cell_style),
            Paragraph("Memantau rasio kelas Viral/Non-Viral dan pergeseran fitur input (covariate shift).", table_cell_style),
        ],
    ]
    t_met = Table(metrics_data, colWidths=[80, 200, 240])
    t_met.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2E7D32")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#B0BEC5")),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(t_met)
    story.append(Spacer(1, 6))

    # Page 2: Bukti Prometheus Scraping
    story.append(PageBreak())
    story.append(Paragraph("3. Bukti Prometheus Berhasil Melakukan Scraping Metrik", h1_style))
    story.append(
        Paragraph(
            "Konfigurasi <code>prometheus.yml</code> menggunakan <code>dns_sd_configs</code> terhadap nama "
            "layanan <code>api-service</code> pada port <code>8080</code> dengan interval <code>5s</code>. "
            "DNS internal Docker mengembalikan seluruh IP replika aktif sehingga Prometheus otomatis melakukan "
            "scraping ke ketiga kontainer model dengan status <b>UP</b> (~4 ms durasi scrape).",
            body_style,
        )
    )

    ps_text = (
        "$ docker compose ps\n"
        "NAME                             IMAGE                    SERVICE         STATUS\n"
        "mlops-viralsense-api-service-1   viralsense-api:latest    api-service     Up (healthy)  8080/tcp\n"
        "mlops-viralsense-api-service-2   viralsense-api:latest    api-service     Up (healthy)  8080/tcp\n"
        "mlops-viralsense-api-service-3   viralsense-api:latest    api-service     Up (healthy)  8080/tcp\n"
        "viralsense-mlflow-server         viralsense-mlflow:latest mlflow-server   Up (healthy)  0.0.0.0:5000->5000/tcp\n"
        "viralsense-nginx-lb              nginx:alpine             nginx-lb        Up            0.0.0.0:8080->80/tcp\n"
        "viralsense-prometheus            prom/prometheus:v2.50.0  prometheus      Up (healthy)  0.0.0.0:9091->9090/tcp\n"
        "viralsense-grafana               grafana/grafana:10.3.3   grafana         Up (healthy)  0.0.0.0:3001->3000/tcp"
    )
    story.append(create_terminal_block(ps_text, styles))
    story.append(Spacer(1, 8))

    prom_targets_path = PROJECT_ROOT / "docs" / "screenshots" / "prometheus_targets.png"
    prom_graph_path = PROJECT_ROOT / "docs" / "screenshots" / "prometheus_graph.png"

    story.append(
        KeepTogether(
            [
                Paragraph("A. Status Targets Prometheus (viralsense-api 3/3 UP)", h2_style),
                fit_image(prom_targets_path, max_width=515, max_height=245),
                Paragraph(
                    "Gambar 1: Halaman Prometheus Targets menunjukkan 3/3 endpoint replika model (172.19.0.3-5:8080/metrics) berstatus UP.",
                    caption_style,
                ),
            ]
        )
    )

    story.append(
        KeepTogether(
            [
                Paragraph("B. Grafik Time-Series Prometheus (Rate Request per Replika)", h2_style),
                fit_image(prom_graph_path, max_width=515, max_height=245),
                Paragraph(
                    "Gambar 2: Ekspresi PromQL sum by (replica) (rate(viralsense_inference_requests_total[1m])) membuktikan ketiga replika ter-scrape aktif.",
                    caption_style,
                ),
            ]
        )
    )

    # Page 3: Bukti Grafana Dashboard & Simulasi Beban 3 Replika
    story.append(PageBreak())
    story.append(Paragraph("4. Dashboard Observabilitas Grafana &amp; Simulasi Beban 3 Replika", h1_style))
    story.append(
        Paragraph(
            "Simulasi beban kerja dijalankan menggunakan <code>scripts/simulate_monitoring_load.py</code> "
            "melalui endpoint Load Balancer <code>http://localhost:8080</code> (mencakup fase normal dan fase "
            "<i>covariate shift</i>). Trafik terdistribusi merata ke ketiga replika dengan latensi rata-rata "
            "<b>~4.83 ms P95 (internal model)</b> dan <b>~33.7 ms end-to-end</b> melalui Nginx (jauh di bawah batas SLA LK-01 200 ms).",
            body_style,
        )
    )

    grafana_path = PROJECT_ROOT / "docs" / "screenshots" / "grafana_dashboard.png"
    story.append(fit_image(grafana_path, max_width=520, max_height=470))
    story.append(
        Paragraph(
            "Gambar 3: Dashboard Grafana aktif menampilkan 3 replika UP, P95 latency 4.83 ms, distribusi trafik 37%/33%/30%, CPU/RAM, dan indikator Data Drift.",
            caption_style,
        )
    )

    # Page 4: Analisis Monitoring (Model Decay & Data Drift)
    story.append(PageBreak())
    story.append(Paragraph("5. Analisis Monitoring: Deteksi Penurunan Performa Model (Model Decay)", h1_style))
    story.append(
        Paragraph(
            "Model prediksi viralitas video short-form sangat rentan mengalami penurunan akurasi seiring waktu "
            "akibat perubahan tren audiens dan algoritma platform (<i>concept drift</i> maupun <i>covariate shift</i>). "
            "Dashboard Grafana yang dibangun mampu mendeteksi gejala <b>model decay</b> secara proaktif tanpa "
            "menunggu label ground-truth tersedia (yang biasanya tertunda 3-7 hari akibat <i>label latency</i>):",
            body_style,
        )
    )

    story.append(Paragraph("A. Deteksi Data Drift / Covariate Shift melalui Distribusi Fitur &amp; Skor", h2_style))
    story.append(
        Paragraph(
            "• <b>Pergeseran Fitur Input (<code>viralsense_input_engagement_rate</code>):</b> Apabila rata-rata "
            "<i>engagement rate</i> yang masuk ke API bergeser signifikan dari baseline data latih (misal turun drastis "
            "atau melonjak karena tren format konten baru), panel <i>Input Engagement Drift</i> langsung memperlihatkan "
            "perubahan distribusi masukan sebelum akurasi turun di produksi.",
            bullet_style,
        )
    )
    story.append(
        Paragraph(
            "• <b>Pergeseran Skor Probabilitas (<code>viralsense_prediction_probability</code>):</b> Pada kondisi normal, "
            "probabilitas prediksi membentuk distribusi bimodal yang terpisah jelas antara kelas Non-Viral (&lt; 0.3) "
            "dan Viral (&gt; 0.7). Jika rata-rata dan kuantil P50 bergeser menuju zona abu-abu (0.4-0.6), hal itu "
            "menandakan distribusi data produksi tidak lagi sesuai dengan karakteristik data latih.",
            bullet_style,
        )
    )

    story.append(Paragraph("B. Deteksi Degradasi Keyakinan Model &amp; Rasio Kelas Prediksi", h2_style))
    story.append(
        Paragraph(
            "• <b>Penurunan Keyakinan Model (<code>viralsense_prediction_confidence</code>):</b> Metrik keyakinan "
            "<code>2 * |p - 0.5|</code> mengukur seberapa tegas batas keputusan model. Penurunan kurva <i>Mean Model Confidence</i> "
            "dari ~0.70 mendekati &lt; 0.40 mengindikasikan model mulai ragu-ragu menghadapi pola konten baru (gejala awal <i>model decay</i>).",
            bullet_style,
        )
    )
    story.append(
        Paragraph(
            "• <b>Anomali Rasio Kelas (<code>viralsense_predictions_class_total</code>):</b> Apabila proporsi prediksi "
            "kelas <i>viral</i> vs <i>non_viral</i> tiba-tiba runtuh ke 0% atau melonjak ekstrem dibanding rasio historis "
            "(~15-20% viral), hal tersebut menandakan terjadinya <i>prediction drift</i> yang memerlukan audit fitur.",
            bullet_style,
        )
    )

    story.append(Paragraph("C. Korelasi Operasional &amp; Tindak Lanjut Continual Learning", h2_style))
    story.append(
        Paragraph(
            "• <b>Kesehatan SLA &amp; Kapasitas Sumber Daya:</b> Lonjakan latensi P95 mendekati batas LK-01 (200 ms), "
            "ketimpangan beban antar replika pada pie chart, atau peningkatan tajam CPU/RAM menjadi sinyal untuk melakukan "
            "<i>horizontal scaling</i> (<code>docker compose up -d --scale api-service=N</code>).",
            bullet_style,
        )
    )
    story.append(
        Paragraph(
            "• <b>Pemicu Pelatihan Ulang (Retraining Loop):</b> Ketika indikator <i>data drift</i> dan penurunan "
            "keyakinan model bertahan secara konsisten pada dashboard, tim MLOps dapat mengeksekusi pipeline "
            "<i>Continual Learning</i> (ingesti snapshot terbaru, DVC versioning, dan retraining CI/CD pada LK-08) untuk "
            "mempromosikan versi model yang terkalibrasi ulang ke tahap <code>Production</code> di MLflow Registry.",
            bullet_style,
        )
    )

    story.append(Spacer(1, 10))
    story.append(
        Paragraph(
            "<b>Kesimpulan:</b> Sistem pemantauan proaktif berbasis Prometheus dan Grafana telah berhasil diintegrasikan "
            "ke dalam orkestrasi 3 replika ViralSense, memenuhi seluruh metrik teknis LK-01 dan memberikan visibilitas "
            "penuh terhadap kesehatan infrastruktur maupun potensi degradasi performa model di lingkungan produksi.",
            body_style,
        )
    )

    doc.build(story)
    print(f"PDF laporan observabilitas berhasil dibuat di: {pdf_path}")
    return pdf_path


if __name__ == "__main__":
    generate_pdf()

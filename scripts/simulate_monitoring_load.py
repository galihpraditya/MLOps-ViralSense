#!/usr/bin/env python3
"""Simulasi Beban Kerja & Data Drift untuk Observabilitas 3 Replika ViralSense.

Mengirimkan lalu lintas inferensi terdistribusi ke endpoint Load Balancer Nginx
(http://localhost:8080) menggunakan endpoint /predict dan /invocations guna:
1. Memverifikasi distribusi trafik round-robin ke 3 replika api-service.
2. Menghasilkan data latensi, throughput (RPS), dan CPU/RAM pada Prometheus & Grafana.
3. Mensimulasikan pergeseran distribusi fitur (data drift) pada fase kedua.
"""

import argparse
import collections
import json
import random
import statistics
import time
import urllib.error
import urllib.request
from typing import Dict, List, Tuple


FEATURE_COLUMNS = [
    "duration_seconds",
    "video_age_hours",
    "engagement_rate",
    "comment_to_like_ratio",
    "caption_length",
    "word_count",
    "has_hook_question",
]


def post_json(url: str, payload: Dict, timeout: float = 5.0) -> Tuple[int, Dict, str, float]:
    """Mengirim HTTP POST JSON dan mengembalikan (status, body, replica_id, latency_ms)."""
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        replica_id = resp.headers.get("X-Replica-Id", "unknown")
        body = json.loads(resp.read().decode("utf-8"))
        return resp.status, body, replica_id, latency_ms


def build_normal_sample(rng: random.Random) -> Dict:
    """Membuat sampel video normal (campuran viral & non-viral)."""
    if rng.random() < 0.45:
        return {
            "duration_seconds": rng.randint(12, 26),
            "video_age_hours": round(rng.uniform(2.0, 12.0), 2),
            "engagement_rate": round(rng.uniform(0.085, 0.165), 4),
            "comment_to_like_ratio": round(rng.uniform(0.12, 0.25), 4),
            "caption_length": rng.randint(70, 120),
            "word_count": rng.randint(10, 18),
            "has_hook_question": 1,
        }
    return {
        "duration_seconds": rng.randint(42, 60),
        "video_age_hours": round(rng.uniform(48.0, 168.0), 2),
        "engagement_rate": round(rng.uniform(0.005, 0.025), 4),
        "comment_to_like_ratio": round(rng.uniform(0.008, 0.03), 4),
        "caption_length": rng.randint(160, 280),
        "word_count": rng.randint(24, 42),
        "has_hook_question": 0,
    }


def build_drifted_sample(rng: random.Random) -> Dict:
    """Membuat sampel simulasi covariate shift (durasi panjang & engagement menurun)."""
    return {
        "duration_seconds": rng.randint(48, 85),
        "video_age_hours": round(rng.uniform(18.0, 96.0), 2),
        "engagement_rate": round(rng.uniform(0.015, 0.048), 4),
        "comment_to_like_ratio": round(rng.uniform(0.02, 0.07), 4),
        "caption_length": rng.randint(140, 260),
        "word_count": rng.randint(20, 38),
        "has_hook_question": rng.choice([0, 1]),
    }


def run_simulation(
    base_url: str,
    normal_requests: int,
    drift_requests: int,
    interval_sec: float,
) -> Dict:
    """Menjalankan simulasi beban kerja multi-fase melalui Nginx Load Balancer."""
    rng = random.Random(42)
    replica_counts: collections.Counter = collections.Counter()
    class_counts: collections.Counter = collections.Counter()
    latencies: List[float] = []
    errors = 0

    total_reqs = normal_requests + drift_requests
    print(f"Memulai simulasi beban kerja ({total_reqs} requests) ke {base_url}...")

    for idx in range(total_reqs):
        is_drift_phase = idx >= normal_requests
        sample = build_drifted_sample(rng) if is_drift_phase else build_normal_sample(rng)

        # Kombinasikan /predict (80%) dan /invocations (20%) untuk menguji kedua kontrak API
        use_invocations = (idx % 5 == 0)
        try:
            if use_invocations:
                payload = {
                    "dataframe_split": {
                        "columns": FEATURE_COLUMNS,
                        "data": [[sample[c] for c in FEATURE_COLUMNS]],
                    }
                }
                _, body, replica_id, latency_ms = post_json(f"{base_url}/invocations", payload)
                pred_label = "viral" if body["predictions"][0] == 1 else "non_viral"
            else:
                _, body, replica_id, latency_ms = post_json(f"{base_url}/predict", sample)
                pred_label = "viral" if body["is_viral"] == 1 else "non_viral"

            replica_counts[replica_id] += 1
            class_counts[pred_label] += 1
            latencies.append(latency_ms)
        except Exception as exc:
            errors += 1
            print(f"[WARN] Request #{idx + 1} gagal: {exc}")

        if (idx + 1) % 30 == 0 or idx + 1 == total_reqs:
            phase = "DRIFT" if is_drift_phase else "NORMAL"
            print(
                f"  [{phase}] Progres {idx + 1}/{total_reqs} | "
                f"Sukses: {len(latencies)} | Replika aktif teramati: {len(replica_counts)}"
            )

        if interval_sec > 0:
            time.sleep(interval_sec)

    sorted_lat = sorted(latencies) if latencies else [0.0]
    p95_idx = min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))
    summary = {
        "total_requests": total_reqs,
        "successful_requests": len(latencies),
        "failed_requests": errors,
        "mean_latency_ms": round(statistics.mean(sorted_lat), 2),
        "p95_latency_ms": round(sorted_lat[p95_idx], 2),
        "max_latency_ms": round(max(sorted_lat), 2),
        "replica_distribution": dict(replica_counts),
        "prediction_class_distribution": dict(class_counts),
    }
    print("\n=== RINGKASAN SIMULASI BEBAN KERJA ===")
    print(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description="Simulasi Beban Kerja ViralSense Monitoring")
    parser.add_argument("--url", default="http://localhost:8080", help="Base URL Load Balancer")
    parser.add_argument("--normal", type=int, default=120, help="Jumlah request fase normal")
    parser.add_argument("--drift", type=int, default=60, help="Jumlah request fase drift")
    parser.add_argument("--interval", type=float, default=0.15, help="Jeda antar request (detik)")
    args = parser.parse_args()

    run_simulation(
        base_url=args.url.rstrip("/"),
        normal_requests=args.normal,
        drift_requests=args.drift,
        interval_sec=args.interval,
    )


if __name__ == "__main__":
    main()

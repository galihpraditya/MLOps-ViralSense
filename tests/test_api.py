"""Unit test suite untuk FastAPI Model Inference Service - ViralSense LK-08."""

import os
import unittest
from fastapi.testclient import TestClient

# Pastikan environment variable disetel sebelum import app
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
os.environ["MLFLOW_TRACKING_URI"] = "sqlite:///mlflow.db"
os.environ["MODEL_NAME"] = "ViralSense-ViralityClassifier"
os.environ["MODEL_STAGE"] = "Production"

from src.api.app import app


class TestViralSenseAPI(unittest.TestCase):
    """Test suite komprehensif untuk validasi endpoint FastAPI."""

    @classmethod
    def setUpClass(cls):
        """Inisialisasi TestClient dengan lifecycle context manager."""
        cls.client_cm = TestClient(app)
        cls.client = cls.client_cm.__enter__()

    @classmethod
    def tearDownClass(cls):
        """Membersihkan TestClient context."""
        cls.client_cm.__exit__(None, None, None)

    def test_root_endpoint(self):
        """Memastikan endpoint root (/) mengembalikan status online dan metadata layanan."""
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "online")
        self.assertIn("service", data)
        self.assertIn("active_model", data)

    def test_health_check_endpoint(self):
        """Memastikan endpoint /health mengembalikan status healthy dan info model."""
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "healthy")
        self.assertEqual(data["model_name"], "ViralSense-ViralityClassifier")
        self.assertEqual(data["model_stage"], "Production")
        self.assertTrue(data["model_loaded"])

    def test_model_info_endpoint(self):
        """Memastikan endpoint /model-info mengembalikan metadata dan feature signature."""
        response = self.client.get("/model-info")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["model_name"], "ViralSense-ViralityClassifier")
        self.assertIn("feature_signature", data)
        self.assertEqual(len(data["feature_signature"]), 7)

    def test_single_prediction_viral(self):
        """Memastikan endpoint /predict memprediksi sampel video ber-engagement tinggi sebagai Viral (1)."""
        payload = {
            "duration_seconds": 15,
            "video_age_hours": 4.5,
            "engagement_rate": 0.125,
            "comment_to_like_ratio": 0.18,
            "caption_length": 95,
            "word_count": 14,
            "has_hook_question": 1,
        }
        response = self.client.post("/predict", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["is_viral"], 1)
        self.assertEqual(data["prediction_label"], "Viral")
        self.assertIn("latency_ms", data)
        self.assertLess(data["latency_ms"], 50.0, "Latensi harus di bawah ambang 50ms")

    def test_single_prediction_non_viral(self):
        """Memastikan endpoint /predict memprediksi sampel video performa rendah sebagai Non-Viral (0)."""
        payload = {
            "duration_seconds": 58,
            "video_age_hours": 144.0,
            "engagement_rate": 0.008,
            "comment_to_like_ratio": 0.015,
            "caption_length": 210,
            "word_count": 32,
            "has_hook_question": 0,
        }
        response = self.client.post("/predict", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["is_viral"], 0)
        self.assertEqual(data["prediction_label"], "Non-Viral")
        self.assertIn("latency_ms", data)

    def test_batch_prediction(self):
        """Memastikan endpoint /predict/batch memproses kumpulan sampel sekaligus."""
        payload = {
            "items": [
                {
                    "duration_seconds": 15,
                    "video_age_hours": 4.5,
                    "engagement_rate": 0.125,
                    "comment_to_like_ratio": 0.18,
                    "caption_length": 95,
                    "word_count": 14,
                    "has_hook_question": 1,
                },
                {
                    "duration_seconds": 58,
                    "video_age_hours": 144.0,
                    "engagement_rate": 0.008,
                    "comment_to_like_ratio": 0.015,
                    "caption_length": 210,
                    "word_count": 32,
                    "has_hook_question": 0,
                },
            ]
        }
        response = self.client.post("/predict/batch", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["total_items"], 2)
        self.assertEqual(len(data["predictions"]), 2)
        self.assertEqual(data["predictions"][0]["is_viral"], 1)
        self.assertEqual(data["predictions"][1]["is_viral"], 0)

    def test_invalid_input_validation(self):
        """Memastikan input yang tidak sesuai skema ditolak dengan HTTP 422 Unprocessable Entity."""
        # duration_seconds di luar batas maksimum short-form (> 120s)
        payload = {
            "duration_seconds": 300,
            "video_age_hours": 4.5,
            "engagement_rate": 0.125,
            "comment_to_like_ratio": 0.18,
            "caption_length": 95,
            "word_count": 14,
            "has_hook_question": 1,
        }
        response = self.client.post("/predict", json=payload)
        self.assertEqual(response.status_code, 422)

    def test_ping_endpoint(self):
        """Memastikan endpoint /ping kompatibel MLflow Serving merespons 200 OK."""
        response = self.client.get("/ping")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "ok")
        self.assertIn("replica", data)

    def test_invocations_endpoint(self):
        """Memastikan endpoint /invocations memproses format dataframe_split MLflow."""
        payload = {
            "dataframe_split": {
                "columns": [
                    "duration_seconds",
                    "video_age_hours",
                    "engagement_rate",
                    "comment_to_like_ratio",
                    "caption_length",
                    "word_count",
                    "has_hook_question",
                ],
                "data": [
                    [15, 4.5, 0.125, 0.18, 95, 14, 1],
                    [58, 144.0, 0.008, 0.015, 210, 32, 0],
                ],
            }
        }
        response = self.client.post("/invocations", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["predictions"], [1, 0])

    def test_metrics_endpoint(self):
        """Memastikan endpoint /metrics mengekspos metrik Prometheus yang valid."""
        # Picu minimal satu inferensi agar histogram dan counter terisi
        self.client.post(
            "/predict",
            json={
                "duration_seconds": 15,
                "video_age_hours": 4.5,
                "engagement_rate": 0.125,
                "comment_to_like_ratio": 0.18,
                "caption_length": 95,
                "word_count": 14,
                "has_hook_question": 1,
            },
        )
        response = self.client.get("/metrics")
        self.assertEqual(response.status_code, 200)
        body = response.text
        self.assertIn("viralsense_inference_requests_total", body)
        self.assertIn("viralsense_inference_latency_seconds_bucket", body)
        self.assertIn("viralsense_prediction_probability_bucket", body)
        self.assertIn("viralsense_predictions_class_total", body)
        self.assertIn("viralsense_model_info", body)


if __name__ == "__main__":
    unittest.main()

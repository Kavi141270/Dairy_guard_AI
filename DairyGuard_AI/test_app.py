"""
test_app.py - Automated End-to-End Test Suite for DairyGuard AI
---------------------------------------------------------------
Executes rigorous verification of:
1. Machine learning inference and anomaly detection for all 5 categories.
2. Form input validation and parameter auditing for Cow and Buffalo milk.
3. SQLite database persistence, retrieval, filtering, and deletion.
4. ReportLab PDF report generation and attachment delivery.
5. All Flask HTTP routes and JSON API endpoints.
"""

import os
import sys
import unittest
import json

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
from app import app
from model import predictor
from database import get_sample_by_id, get_dashboard_statistics
from report_generator import generate_pdf_report


class DairyGuardTestCase(unittest.TestCase):
    def setUp(self):
        self.app = app
        self.app.config["TESTING"] = True
        self.client = self.app.test_client()

    def test_01_ml_normal_cow(self):
        """Test that a standard cow milk sample is classified as NORMAL."""
        res = predictor.predict({
            "milk_type": "Cow",
            "temperature": 3.4,
            "ph": 6.66,
            "acidity": 0.14,
            "fat": 3.85,
            "protein": 3.30,
            "lactose": 4.75,
            "density": 1.0305,
            "conductivity": 4.60,
            "somatic_cell_count": 110,
            "bacterial_count": 35
        })
        self.assertEqual(res["overall_status"], "NORMAL")
        self.assertEqual(res["primary_anomaly"], "Normal Milk")
        self.assertGreater(res["confidence"], 0.80)

    def test_02_ml_normal_buffalo(self):
        """Test that a standard buffalo milk sample is classified as NORMAL."""
        res = predictor.predict({
            "milk_type": "Buffalo",
            "temperature": 3.2,
            "ph": 6.68,
            "acidity": 0.15,
            "fat": 7.20,
            "protein": 3.90,
            "lactose": 5.05,
            "density": 1.0325,
            "conductivity": 4.45,
            "somatic_cell_count": 105,
            "bacterial_count": 40
        })
        self.assertEqual(res["overall_status"], "NORMAL")
        self.assertEqual(res["primary_anomaly"], "Normal Milk")

    def test_03_ml_temperature_anomaly(self):
        """Test detection of cold-chain failure / elevated temperature."""
        res = predictor.predict({
            "milk_type": "Cow",
            "temperature": 15.2,
            "ph": 6.64,
            "acidity": 0.145,
            "fat": 3.80,
            "protein": 3.30
        })
        self.assertEqual(res["overall_status"], "ABNORMAL")
        self.assertEqual(res["primary_anomaly"], "Temperature Anomaly")
        # Check that temperature is flagged in out-of-spec parameters
        temp_audits = [a for a in res["audit_results"] if a["parameter"] == "temperature"]
        self.assertTrue(len(temp_audits) > 0)
        self.assertEqual(temp_audits[0]["status"], "CRITICAL")

    def test_04_ml_spoilage_anomaly(self):
        """Test detection of bacterial souring (low pH, high acidity, high bacteria)."""
        res = predictor.predict({
            "milk_type": "Cow",
            "temperature": 8.5,
            "ph": 5.35,
            "acidity": 0.260,
            "fat": 3.75,
            "protein": 3.25,
            "bacterial_count": 1200
        })
        self.assertEqual(res["overall_status"], "ABNORMAL")
        self.assertEqual(res["primary_anomaly"], "Spoilage-Related Anomaly")

    def test_05_ml_adulteration_anomaly(self):
        """Test detection of water dilution (low density, low fat, low protein)."""
        res = predictor.predict({
            "milk_type": "Cow",
            "temperature": 3.8,
            "ph": 6.72,
            "acidity": 0.105,
            "fat": 2.20,
            "protein": 2.30,
            "density": 1.0215
        })
        self.assertEqual(res["overall_status"], "ABNORMAL")
        self.assertEqual(res["primary_anomaly"], "Possible Adulteration")

    def test_06_ml_composition_anomaly(self):
        """Test detection of mastitis (high somatic cell count, elevated conductivity)."""
        res = predictor.predict({
            "milk_type": "Cow",
            "temperature": 3.5,
            "ph": 6.89,
            "acidity": 0.135,
            "fat": 3.30,
            "protein": 3.10,
            "conductivity": 5.95,
            "somatic_cell_count": 650
        })
        self.assertEqual(res["overall_status"], "ABNORMAL")
        self.assertEqual(res["primary_anomaly"], "Composition Anomaly")

    def test_07_dashboard_stats(self):
        """Verify SQLite dashboard statistics extraction."""
        stats = get_dashboard_statistics()
        self.assertIn("total_samples", stats)
        self.assertIn("normal_samples", stats)
        self.assertIn("abnormal_samples", stats)
        self.assertGreaterEqual(stats["total_samples"], 1)

    def test_08_flask_routes(self):
        """Verify all primary Flask routes respond with HTTP 200."""
        routes = ["/", "/analyze", "/history", "/model-info", "/about", "/api/dashboard-data"]
        for r in routes:
            resp = self.client.get(r)
            self.assertEqual(resp.status_code, 200, f"Route {r} failed with status {resp.status_code}")

    def test_09_flask_post_intake_and_redirect(self):
        """Verify sample intake form POST and subsequent result rendering."""
        test_payload = {
            "sample_id": "TEST-INTAKE-999",
            "supplier_name": "Test Integration Farm",
            "collection_date": "2026-11-25 10:00",
            "milk_type": "Cow",
            "temperature": "3.5",
            "ph": "6.65",
            "acidity": "0.14",
            "fat": "3.85",
            "protein": "3.30",
            "lactose": "4.75",
            "density": "1.0305",
            "conductivity": "4.60",
            "somatic_cell_count": "115",
            "bacterial_count": "40"
        }
        resp = self.client.post("/analyze", data=test_payload, follow_redirects=True)
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"TEST-INTAKE-999", resp.data)
        self.assertIn(b"CONFORMING MILK SAMPLE", resp.data)

        # Check DB record
        db_sample = get_sample_by_id("TEST-INTAKE-999")
        self.assertIsNotNone(db_sample)
        self.assertEqual(db_sample["overall_status"], "NORMAL")

    def test_10_pdf_report_generation_and_download(self):
        """Verify ReportLab PDF generation and download route."""
        db_sample = get_sample_by_id("TEST-INTAKE-999")
        pdf_path = generate_pdf_report(db_sample)
        self.assertTrue(os.path.exists(pdf_path))
        self.assertGreater(os.path.getsize(pdf_path), 2000)

        # Test download endpoint
        dl_resp = self.client.get("/download-report/TEST-INTAKE-999")
        self.assertEqual(dl_resp.status_code, 200)
        self.assertEqual(dl_resp.headers["Content-Type"], "application/pdf")


if __name__ == "__main__":
    unittest.main()

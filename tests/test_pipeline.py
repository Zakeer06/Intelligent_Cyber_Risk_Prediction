"""
Intelligent Cyber Risk Prediction System
Unit and Integration Test Suite
"""

import os
import sys
import unittest
import pandas as pd
import numpy as np

# Add src and api to path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
API_DIR = os.path.join(PROJECT_ROOT, "api")

sys.path.insert(0, SRC_DIR)
sys.path.insert(0, DATA_DIR)
sys.path.insert(0, API_DIR)

from generate_dataset import generate_cyber_risk_dataset
from data_preprocessing import compute_engineered_features, get_preprocessor
from mitigation_engine import analyze_risk_drivers, generate_remediation_playbook
from predictor import CyberRiskPredictor

class TestCyberRiskPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        models_dir = os.path.join(PROJECT_ROOT, "models")
        cls.predictor = CyberRiskPredictor(models_dir)

    def setUp(self):
        self.sample_asset = {
            "asset_id": "AST-TEST-01",
            "asset_type": "Domain Controller",
            "criticality_tier": "Tier 1 - Mission Critical",
            "data_sensitivity": "Restricted / PII",
            "network_segment": "Corporate Internal",
            "has_public_ip": 0,
            "open_ports_count": 12,
            "vulnerability_cvss_max": 9.2,
            "vulnerability_cvss_mean": 6.8,
            "unpatched_vulnerabilities_count": 7,
            "patch_delay_days": 60,
            "failed_logins_24h": 150,
            "outbound_traffic_anomaly": 4.5,
            "threat_intel_feed_hits": 2,
            "past_security_incidents": 1,
            "endpoint_edr_status": "Outdated Signatures",
            "mfa_enforced": 0,
            "privilege_access_level": "Domain Admin"
        }

    def test_dataset_generation(self):
        """Verify synthetic data generator produces valid distributions."""
        df = generate_cyber_risk_dataset(num_samples=50)
        self.assertEqual(len(df), 50)
        self.assertIn("risk_score", df.columns)
        self.assertIn("risk_level", df.columns)
        self.assertTrue((df["risk_score"] >= 0.0).all() and (df["risk_score"] <= 100.0).all())
        self.assertTrue(set(df["risk_level"].unique()).issubset({"Low", "Medium", "High", "Critical"}))

    def test_feature_engineering(self):
        """Verify cybersecurity domain interaction features are created."""
        df = pd.DataFrame([self.sample_asset])
        df_eng = compute_engineered_features(df)
        self.assertIn("vuln_latency_index", df_eng.columns)
        self.assertIn("perimeter_attack_surface", df_eng.columns)
        self.assertIn("credential_abuse_risk", df_eng.columns)
        self.assertIn("exfiltration_threat_index", df_eng.columns)
        self.assertIn("defense_insecurity_gap", df_eng.columns)
        self.assertGreater(df_eng["credential_abuse_risk"].iloc[0], 0)

    def test_risk_drivers_analysis(self):
        """Verify risk driver categorization and CIS control mapping."""
        drivers = analyze_risk_drivers(self.sample_asset)
        self.assertGreater(len(drivers), 0)
        severities = [d["severity"] for d in drivers]
        self.assertIn("CRITICAL", severities)

    def test_remediation_playbook(self):
        """Verify mitigation engine generates prioritized actionable playbooks."""
        playbook = generate_remediation_playbook(self.sample_asset, current_risk_score=85.0)
        self.assertGreater(len(playbook), 0)
        reductions = [p["estimated_risk_reduction"] for p in playbook]
        self.assertTrue(all(r > 0 for r in reductions))
        self.assertTrue(any("P1" in p["priority"] for p in playbook))

    def test_predictor_single_and_batch(self):
        """Verify end-to-end ML inference for single and batch requests."""
        self.assertTrue(self.predictor.is_ready)
        res = self.predictor.predict_single(self.sample_asset)
        self.assertEqual(res["asset_id"], "AST-TEST-01")
        self.assertIn(res["risk_level"], ["Low", "Medium", "High", "Critical"])
        self.assertGreaterEqual(res["risk_score"], 0.0)
        self.assertLessEqual(res["risk_score"], 100.0)
        self.assertIn("likely_attack_vector", res)
        self.assertGreater(len(res["risk_drivers"]), 0)

        # Batch scoring test
        df_batch = pd.DataFrame([self.sample_asset, self.sample_asset])
        batch_res = self.predictor.predict_batch(df_batch)
        self.assertEqual(len(batch_res), 2)
        self.assertIn("predicted_risk_score", batch_res.columns)
        self.assertIn("predicted_risk_level", batch_res.columns)

    def test_mitigation_simulation(self):
        """Verify what-if counterfactual security mitigation engine."""
        mitigations = {
            "patch_critical_vulnerabilities": True,
            "enforce_mfa": True,
            "activate_update_edr": True,
            "contain_egress_anomaly": False,
            "isolate_perimeter_ports": False
        }
        sim_res = self.predictor.simulate_mitigation(self.sample_asset, mitigations)
        self.assertGreater(sim_res["initial_score"], sim_res["projected_score"])
        self.assertGreater(sim_res["score_reduction"], 0)
        self.assertGreater(sim_res["percentage_risk_reduction"], 0)

if __name__ == "__main__":
    unittest.main()

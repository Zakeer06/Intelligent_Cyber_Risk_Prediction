"""
Intelligent Cyber Risk Prediction System
Inference Engine & Real-time Risk Scoring Service
"""

import os
import json
import joblib
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Union

from data_preprocessing import compute_engineered_features, RISK_LEVEL_REV_MAP
from mitigation_engine import analyze_risk_drivers, generate_remediation_playbook

DEFAULT_MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")

class CyberRiskPredictor:
    def __init__(self, models_dir: str = DEFAULT_MODELS_DIR):
        self.models_dir = models_dir
        self.xgb_clf = None
        self.xgb_reg = None
        self.preprocessor = None
        self.metadata = None
        self.metrics = None
        self._load_artifacts()

    def _load_artifacts(self):
        """Load trained models, preprocessor pipelines, and metadata."""
        clf_path = os.path.join(self.models_dir, "xgb_classifier.joblib")
        reg_path = os.path.join(self.models_dir, "xgb_regressor.joblib")
        prep_path = os.path.join(self.models_dir, "preprocessor.joblib")
        meta_path = os.path.join(self.models_dir, "metadata.json")
        metrics_path = os.path.join(self.models_dir, "model_metrics.json")

        if os.path.exists(clf_path) and os.path.exists(reg_path) and os.path.exists(prep_path):
            self.xgb_clf = joblib.load(clf_path)
            self.xgb_reg = joblib.load(reg_path)
            self.preprocessor = joblib.load(prep_path)

            if os.path.exists(meta_path):
                with open(meta_path, "r") as f:
                    self.metadata = json.load(f)

            if os.path.exists(metrics_path):
                with open(metrics_path, "r") as f:
                    self.metrics = json.load(f)

    @property
    def is_ready(self) -> bool:
        return self.xgb_clf is not None and self.xgb_reg is not None and self.preprocessor is not None

    def predict_single(self, asset: Dict[str, Any]) -> Dict[str, Any]:
        """Generate full cyber risk assessment for a single enterprise asset."""
        if not self.is_ready:
            raise RuntimeError("CyberRiskPredictor models are not loaded. Train models first.")

        df = pd.DataFrame([asset])
        df_eng = compute_engineered_features(df)
        X_trans = self.preprocessor.transform(df_eng)

        # Regressor prediction (Continuous Risk Score: 0 to 100)
        risk_score = float(np.clip(self.xgb_reg.predict(X_trans)[0], 0.0, 100.0))
        risk_score = round(risk_score, 1)

        # Classifier prediction & probabilities (Risk Tier)
        clf_pred = int(self.xgb_clf.predict(X_trans)[0])
        clf_probs = self.xgb_clf.predict_proba(X_trans)[0]

        risk_level = RISK_LEVEL_REV_MAP.get(clf_pred, "Unknown")
        probabilities = {
            RISK_LEVEL_REV_MAP[i]: round(float(prob) * 100.0, 1)
            for i, prob in enumerate(clf_probs)
        }

        # Determine Likely Threat Vector
        likely_attack = self._infer_threat_vector(asset, risk_score)

        # Risk drivers & mitigation playbook
        drivers = analyze_risk_drivers(asset)
        playbook = generate_remediation_playbook(asset, risk_score)

        return {
            "asset_id": asset.get("asset_id", "AST-UNKNOWN"),
            "risk_score": risk_score,
            "risk_level": risk_level,
            "probabilities": probabilities,
            "likely_attack_vector": likely_attack,
            "risk_drivers": drivers,
            "remediation_playbook": playbook,
            "model_confidence": round(float(np.max(clf_probs)) * 100.0, 1)
        }

    def predict_batch(self, df_input: pd.DataFrame) -> pd.DataFrame:
        """Batch scoring for hundreds or thousands of enterprise endpoints."""
        if not self.is_ready:
            raise RuntimeError("CyberRiskPredictor models are not loaded. Train models first.")

        df = df_input.copy()
        df_eng = compute_engineered_features(df)
        X_trans = self.preprocessor.transform(df_eng)

        risk_scores = np.clip(self.xgb_reg.predict(X_trans), 0.0, 100.0)
        risk_scores = np.round(risk_scores, 1)

        clf_preds = self.xgb_clf.predict(X_trans)
        risk_levels = [RISK_LEVEL_REV_MAP.get(p, "Unknown") for p in clf_preds]

        df["predicted_risk_score"] = risk_scores
        df["predicted_risk_level"] = risk_levels
        return df

    def simulate_mitigation(self, asset: Dict[str, Any], mitigations: Dict[str, bool]) -> Dict[str, Any]:
        """Perform What-If counterfactual simulation of security mitigations."""
        initial_eval = self.predict_single(asset)
        modified_asset = asset.copy()

        # Apply simulated controls
        if mitigations.get("patch_critical_vulnerabilities"):
            modified_asset["vulnerability_cvss_max"] = 2.0
            modified_asset["vulnerability_cvss_mean"] = 1.5
            modified_asset["unpatched_vulnerabilities_count"] = 0
            modified_asset["patch_delay_days"] = 0

        if mitigations.get("enforce_mfa"):
            modified_asset["mfa_enforced"] = 1

        if mitigations.get("activate_update_edr"):
            modified_asset["endpoint_edr_status"] = "Active & Updated"

        if mitigations.get("contain_egress_anomaly"):
            modified_asset["outbound_traffic_anomaly"] = 0.5
            modified_asset["threat_intel_feed_hits"] = 0

        if mitigations.get("isolate_perimeter_ports"):
            modified_asset["open_ports_count"] = min(int(modified_asset.get("open_ports_count", 5)), 3)
            modified_asset["has_public_ip"] = 0

        mitigated_eval = self.predict_single(modified_asset)

        score_delta = round(initial_eval["risk_score"] - mitigated_eval["risk_score"], 1)
        pct_reduction = round((score_delta / max(initial_eval["risk_score"], 0.1)) * 100.0, 1)

        return {
            "initial_score": initial_eval["risk_score"],
            "initial_level": initial_eval["risk_level"],
            "projected_score": mitigated_eval["risk_score"],
            "projected_level": mitigated_eval["risk_level"],
            "score_reduction": score_delta,
            "percentage_risk_reduction": pct_reduction,
            "mitigations_applied": [k for k, v in mitigations.items() if v]
        }

    def _infer_threat_vector(self, asset: Dict[str, Any], score: float) -> str:
        failed_logins = int(asset.get("failed_logins_24h", 0))
        mfa = int(asset.get("mfa_enforced", 1))
        outbound = float(asset.get("outbound_traffic_anomaly", 0))
        cvss_max = float(asset.get("vulnerability_cvss_max", 0))
        privilege = asset.get("privilege_access_level", "Standard User")
        edr = asset.get("endpoint_edr_status", "Active & Updated")
        public_ip = int(asset.get("has_public_ip", 0))

        if score < 28.0:
            return "Low Threat / Routine Baseline"
        if failed_logins > 50 and mfa == 0:
            return "Credential Abuse / Brute Force"
        if outbound > 4.0:
            return "Data Exfiltration / C2 Beaconing"
        if cvss_max >= 7.5:
            return "Remote Code Execution (RCE) via CVE"
        if privilege in ["Domain Admin", "Local Admin"] and edr != "Active & Updated":
            return "Privilege Escalation & Lateral Movement"
        if public_ip == 1 and int(asset.get("open_ports_count", 0)) > 15:
            return "Perimeter Misconfiguration Exposure"
        return "Phishing / Social Engineering"

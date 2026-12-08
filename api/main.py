"""
Intelligent Cyber Risk Prediction System
FastAPI Enterprise REST API Server
"""

import os
import sys
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from typing import Dict, Any

# Ensure project root and src are on python path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from predictor import CyberRiskPredictor
from schemas import (
    AssetRiskRequest,
    RiskPredictionResponse,
    BatchRiskRequest,
    BatchRiskResponse,
    BatchRiskSummaryItem,
    MitigationSimulationRequest,
    MitigationSimulationResponse
)

app = FastAPI(
    title="Intelligent Cyber Risk Prediction API",
    description="Machine Learning-Powered Cyber Risk Prediction, Attack Vector Inference, and Prescriptive Mitigation Engine.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Enable CORS for Streamlit dashboard and external SOC integrations
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Predictor Engine
predictor = CyberRiskPredictor()

@app.get("/")
def root():
    return {
        "service": "Intelligent Cyber Risk Prediction API",
        "status": "online",
        "version": "1.0.0",
        "models_ready": predictor.is_ready,
        "docs_url": "/docs"
    }

@app.get("/health")
def health_check():
    return {
        "status": "healthy" if predictor.is_ready else "degraded",
        "models_loaded": predictor.is_ready,
        "model_version": predictor.metadata.get("model_version", "unknown") if predictor.metadata else None
    }

@app.post("/api/v1/predict/single", response_model=RiskPredictionResponse)
def predict_single_asset(request: AssetRiskRequest):
    """Predict continuous risk score, categorical tier, attack vector, and prescriptive mitigations for an asset."""
    if not predictor.is_ready:
        raise HTTPException(status_code=503, detail="Machine Learning models are not loaded. Run model training first.")
    
    asset_dict = request.model_dump()
    try:
        result = predictor.predict_single(asset_dict)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@app.post("/api/v1/predict/batch", response_model=BatchRiskResponse)
def predict_batch_assets(request: BatchRiskRequest):
    """Process high-throughput batch risk assessments across an enterprise fleet."""
    if not predictor.is_ready:
        raise HTTPException(status_code=503, detail="Machine Learning models are not loaded. Run model training first.")
    
    if not request.assets:
        raise HTTPException(status_code=400, detail="Asset list cannot be empty.")

    records = [a.model_dump() for a in request.assets]
    df_input = pd.DataFrame(records)

    try:
        df_scored = predictor.predict_batch(df_input)
        
        scores = df_scored["predicted_risk_score"]
        levels = df_scored["predicted_risk_level"]

        summaries = [
            BatchRiskSummaryItem(
                asset_id=row.get("asset_id", f"AST-{idx:04d}"),
                predicted_risk_score=row["predicted_risk_score"],
                predicted_risk_level=row["predicted_risk_level"]
            )
            for idx, row in df_scored.iterrows()
        ]

        return BatchRiskResponse(
            total_assets_scanned=len(df_scored),
            mean_risk_score=round(float(scores.mean()), 1),
            critical_risk_count=int((levels == "Critical").sum()),
            high_risk_count=int((levels == "High").sum()),
            medium_risk_count=int((levels == "Medium").sum()),
            low_risk_count=int((levels == "Low").sum()),
            results=summaries
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch scoring error: {str(e)}")

@app.post("/api/v1/simulate/mitigation", response_model=MitigationSimulationResponse)
def simulate_mitigation_impact(request: MitigationSimulationRequest):
    """Simulate the risk reduction ROI of applying specific cybersecurity defenses."""
    if not predictor.is_ready:
        raise HTTPException(status_code=503, detail="Machine Learning models are not loaded. Run model training first.")
    
    asset_dict = request.asset.model_dump()
    mitigations = {
        "patch_critical_vulnerabilities": request.patch_critical_vulnerabilities,
        "enforce_mfa": request.enforce_mfa,
        "activate_update_edr": request.activate_update_edr,
        "contain_egress_anomaly": request.contain_egress_anomaly,
        "isolate_perimeter_ports": request.isolate_perimeter_ports,
    }

    try:
        sim_result = predictor.simulate_mitigation(asset_dict, mitigations)
        return MitigationSimulationResponse(**sim_result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Mitigation simulation error: {str(e)}")

@app.get("/api/v1/model/metrics")
def get_model_metrics():
    """Retrieve full evaluation metrics, comparative benchmarks, and feature importances."""
    if not predictor.is_ready or not predictor.metrics:
        raise HTTPException(status_code=503, detail="Model metrics unavailable. Run training pipeline first.")
    
    return {
        "metadata": predictor.metadata,
        "metrics": predictor.metrics
    }

@app.get("/api/v1/threat-intel/summary")
def get_threat_intel_summary():
    """Simulated enterprise telemetry and active threat surface statistics."""
    return {
        "active_cve_threat_campaigns": 14,
        "monitored_endpoints": 4820,
        "active_high_severity_alerts": 29,
        "top_threat_actors_detected": [
            {"group": "APT29 (Cozy Bear)", "vector": "Password Spray / Cloud Token Abuse", "risk_index": 88.5},
            {"group": "LockBit 3.0 Ransomware Affiliate", "vector": "RCE Exploit on Edge Gateway", "risk_index": 94.2},
            {"group": "Lazarus Subgroup", "vector": "C2 Beaconing / Outbound Tunneling", "risk_index": 91.0}
        ],
        "vulnerable_segments_ranking": [
            {"segment": "DMZ", "average_risk": 74.8, "critical_assets": 19},
            {"segment": "Cloud VPC", "average_risk": 58.2, "critical_assets": 8},
            {"segment": "PCI-DSS Enclave", "average_risk": 41.5, "critical_assets": 2},
            {"segment": "Corporate Internal", "average_risk": 36.1, "critical_assets": 5}
        ]
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)

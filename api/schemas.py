"""
Intelligent Cyber Risk Prediction System
FastAPI Pydantic Data Models & Validation Schemas
"""

from typing import List, Dict, Optional, Any
from pydantic import BaseModel, Field

class AssetRiskRequest(BaseModel):
    asset_id: Optional[str] = Field(default="AST-09142", description="Enterprise asset unique identifier")
    asset_type: str = Field(default="Database Server", description="Asset type (Domain Controller, Database Server, Web Application, etc.)")
    criticality_tier: str = Field(default="Tier 1 - Mission Critical", description="Asset criticality (Tier 1 to Tier 4)")
    data_sensitivity: str = Field(default="Restricted / PII", description="Data sensitivity level")
    network_segment: str = Field(default="PCI-DSS Enclave", description="Network placement zone")
    has_public_ip: int = Field(default=0, ge=0, le=1, description="1 if directly exposed to internet, 0 if internal")
    open_ports_count: int = Field(default=6, ge=1, le=100, description="Total listening network ports")
    vulnerability_cvss_max: float = Field(default=8.8, ge=0.0, le=10.0, description="Maximum CVSS score among detected vulnerabilities")
    vulnerability_cvss_mean: float = Field(default=6.2, ge=0.0, le=10.0, description="Mean CVSS score")
    unpatched_vulnerabilities_count: int = Field(default=5, ge=0, le=200, description="Total count of unpatched CVEs")
    patch_delay_days: int = Field(default=48, ge=0, le=1000, description="Days since security patch was made available")
    failed_logins_24h: int = Field(default=34, ge=0, description="Failed authentication attempts in last 24h")
    outbound_traffic_anomaly: float = Field(default=2.4, ge=0.0, le=10.0, description="Anomaly score of egress network telemetry (0 to 10)")
    threat_intel_feed_hits: int = Field(default=1, ge=0, description="Number of IOC hits against threat intelligence feeds")
    past_security_incidents: int = Field(default=1, ge=0, description="Historical security incidents on this asset")
    endpoint_edr_status: str = Field(default="Active & Updated", description="EDR status (Active & Updated, Outdated Signatures, Service Disabled, Not Installed)")
    mfa_enforced: int = Field(default=1, ge=0, le=1, description="1 if Multi-Factor Authentication is enforced, 0 otherwise")
    privilege_access_level: str = Field(default="Local Admin", description="Highest privilege account bound to this asset")

    model_config = {
        "json_schema_extra": {
            "example": {
                "asset_id": "AST-09142",
                "asset_type": "Database Server",
                "criticality_tier": "Tier 1 - Mission Critical",
                "data_sensitivity": "Restricted / PII",
                "network_segment": "PCI-DSS Enclave",
                "has_public_ip": 0,
                "open_ports_count": 6,
                "vulnerability_cvss_max": 8.8,
                "vulnerability_cvss_mean": 6.2,
                "unpatched_vulnerabilities_count": 5,
                "patch_delay_days": 48,
                "failed_logins_24h": 34,
                "outbound_traffic_anomaly": 2.4,
                "threat_intel_feed_hits": 1,
                "past_security_incidents": 1,
                "endpoint_edr_status": "Active & Updated",
                "mfa_enforced": 1,
                "privilege_access_level": "Local Admin"
            }
        }
    }

class RiskDriverItem(BaseModel):
    category: str
    severity: str
    driver: str
    impact_detail: str
    cis_control: str

class RemediationPlaybookItem(BaseModel):
    priority: str
    action: str
    estimated_risk_reduction: float
    timeframe: str
    soc_playbook: str
    guidance: str

class RiskPredictionResponse(BaseModel):
    asset_id: str
    risk_score: float
    risk_level: str
    probabilities: Dict[str, float]
    likely_attack_vector: str
    risk_drivers: List[RiskDriverItem]
    remediation_playbook: List[RemediationPlaybookItem]
    model_confidence: float

class BatchRiskRequest(BaseModel):
    assets: List[AssetRiskRequest]

class BatchRiskSummaryItem(BaseModel):
    asset_id: str
    predicted_risk_score: float
    predicted_risk_level: str

class BatchRiskResponse(BaseModel):
    total_assets_scanned: int
    mean_risk_score: float
    critical_risk_count: int
    high_risk_count: int
    medium_risk_count: int
    low_risk_count: int
    results: List[BatchRiskSummaryItem]

class MitigationSimulationRequest(BaseModel):
    asset: AssetRiskRequest
    patch_critical_vulnerabilities: bool = True
    enforce_mfa: bool = True
    activate_update_edr: bool = True
    contain_egress_anomaly: bool = False
    isolate_perimeter_ports: bool = False

class MitigationSimulationResponse(BaseModel):
    initial_score: float
    initial_level: str
    projected_score: float
    projected_level: str
    score_reduction: float
    percentage_risk_reduction: float
    mitigations_applied: List[str]

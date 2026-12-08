"""
Intelligent Cyber Risk Prediction System
Prescriptive Mitigation Engine & Security Remediation Advisor

Translates machine learning risk predictions and asset telemetry into
actionable, prioritized defensive playbooks mapped to CIS Critical Security Controls.
"""

from typing import Dict, List, Any

def analyze_risk_drivers(asset: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Identify the primary factors driving cyber risk for the asset."""
    drivers = []

    # 1. Critical Vulnerability & Patch Latency
    cvss_max = float(asset.get("vulnerability_cvss_max", 0))
    patch_delay = int(asset.get("patch_delay_days", 0))
    unpatched_count = int(asset.get("unpatched_vulnerabilities_count", 0))

    if cvss_max >= 8.5:
        drivers.append({
            "category": "Vulnerability",
            "severity": "CRITICAL",
            "driver": f"Active Critical CVE (CVSS {cvss_max}/10.0)",
            "impact_detail": f"{unpatched_count} unpatched vulnerabilities with {patch_delay} days patch delay.",
            "cis_control": "CIS Control 7: Vulnerability Management"
        })
    elif cvss_max >= 7.0:
        drivers.append({
            "category": "Vulnerability",
            "severity": "HIGH",
            "driver": f"Active High Severity CVE (CVSS {cvss_max}/10.0)",
            "impact_detail": f"Unpatched for {patch_delay} days.",
            "cis_control": "CIS Control 7: Vulnerability Management"
        })

    # 2. Authentication & Identity Controls
    mfa_enforced = int(asset.get("mfa_enforced", 1))
    failed_logins = int(asset.get("failed_logins_24h", 0))
    privilege = asset.get("privilege_access_level", "Standard User")

    if mfa_enforced == 0 and privilege in ["Domain Admin", "Local Admin", "Service Account"]:
        drivers.append({
            "category": "Identity & Access",
            "severity": "CRITICAL",
            "driver": f"MFA Not Enforced on Privileged Account ({privilege})",
            "impact_detail": f"Account has elevated privileges without multi-factor protection. {failed_logins} failed logins in 24h.",
            "cis_control": "CIS Control 6: Access Control Management"
        })
    elif mfa_enforced == 0:
        drivers.append({
            "category": "Identity & Access",
            "severity": "HIGH",
            "driver": "MFA Not Enforced",
            "impact_detail": "Susceptible to credential stuffing and password spraying attacks.",
            "cis_control": "CIS Control 6: Access Control Management"
        })
    elif failed_logins > 50:
        drivers.append({
            "category": "Identity & Access",
            "severity": "MEDIUM",
            "driver": f"High Authentication Failure Rate ({failed_logins} attempts/24h)",
            "impact_detail": "Indicates active brute-force or credential spraying activity.",
            "cis_control": "CIS Control 8: Audit Log Management"
        })

    # 3. Endpoint Defense Status
    edr_status = asset.get("endpoint_edr_status", "Active & Updated")
    if edr_status in ["Service Disabled", "Not Installed"]:
        drivers.append({
            "category": "Endpoint Defense",
            "severity": "CRITICAL",
            "driver": f"EDR Protection Inactive ({edr_status})",
            "impact_detail": "Zero real-time telemetry, host intrusion detection, or automated containment capability.",
            "cis_control": "CIS Control 10: Malware Defenses"
        })
    elif edr_status == "Outdated Signatures":
        drivers.append({
            "category": "Endpoint Defense",
            "severity": "HIGH",
            "driver": "Outdated EDR Signatures / Heuristics",
            "impact_detail": "Host defense engine lacks latest threat definitions for emerging zero-day strains.",
            "cis_control": "CIS Control 10: Malware Defenses"
        })

    # 4. Network Exposure & Anomaly
    has_public_ip = int(asset.get("has_public_ip", 0))
    open_ports = int(asset.get("open_ports_count", 0))
    outbound_anomaly = float(asset.get("outbound_traffic_anomaly", 0))
    threat_intel_hits = int(asset.get("threat_intel_feed_hits", 0))

    if outbound_anomaly >= 4.5 or threat_intel_hits >= 2:
        drivers.append({
            "category": "Network & Threat Intel",
            "severity": "CRITICAL",
            "driver": f"Suspicious C2 / Data Egress Anomaly ({outbound_anomaly}/10.0)",
            "impact_detail": f"{threat_intel_hits} IOC matches against known malicious threat intelligence feeds.",
            "cis_control": "CIS Control 13: Network Monitoring & Defense"
        })

    if has_public_ip == 1 and open_ports > 15:
        drivers.append({
            "category": "Perimeter Exposure",
            "severity": "HIGH",
            "driver": f"High Perimeter Attack Surface ({open_ports} exposed ports)",
            "impact_detail": "Asset directly exposed to internet scanning and exploitation.",
            "cis_control": "CIS Control 12: Network Infrastructure Management"
        })

    # Fallback if baseline is healthy
    if not drivers:
        drivers.append({
            "category": "General Hygiene",
            "severity": "INFO",
            "driver": "Standard Operational Risk Baseline",
            "impact_detail": "Asset maintains healthy defensive controls and low exposure indicators.",
            "cis_control": "CIS Control 1: Inventory & Control of Enterprise Assets"
        })

    return drivers

def generate_remediation_playbook(asset: Dict[str, Any], current_risk_score: float) -> List[Dict[str, Any]]:
    """Produce prioritized, actionable defensive recommendations with estimated risk reduction."""
    recommendations = []

    # Priority 1: Patch Vulnerabilities
    cvss_max = float(asset.get("vulnerability_cvss_max", 0))
    if cvss_max >= 7.0:
        est_reduction = round(min(25.0, cvss_max * 2.2), 1)
        recommendations.append({
            "priority": "P1 - Immediate",
            "action": f"Apply Emergency Virtual Patch / Upgrade for CVSS {cvss_max} CVEs",
            "estimated_risk_reduction": est_reduction,
            "timeframe": "< 24 Hours",
            "soc_playbook": "SOAR-PLAYBOOK-VULN-PATCH-04",
            "guidance": "Deploy vendor security hotfix or isolate service behind WAF virtual patch rule immediately."
        })

    # Priority 2: MFA Enforcement
    if int(asset.get("mfa_enforced", 1)) == 0:
        recommendations.append({
            "priority": "P1 - Immediate" if "Admin" in asset.get("privilege_access_level", "") else "P2 - High",
            "action": "Enforce FIDO2 / Phishing-Resistant Multi-Factor Authentication",
            "estimated_risk_reduction": 14.5,
            "timeframe": "< 12 Hours",
            "soc_playbook": "IAM-PLAYBOOK-ENFORCE-MFA-01",
            "guidance": "Activate conditional access policy requiring hardware-bound MFA tokens for all sessions."
        })

    # Priority 3: Endpoint EDR Remediation
    edr_status = asset.get("endpoint_edr_status", "Active & Updated")
    if edr_status != "Active & Updated":
        recommendations.append({
            "priority": "P1 - Immediate" if edr_status in ["Service Disabled", "Not Installed"] else "P2 - High",
            "action": f"Restore Endpoint Agent Telemetry ({edr_status})",
            "estimated_risk_reduction": 12.0,
            "timeframe": "< 6 Hours",
            "soc_playbook": "EDR-PLAYBOOK-HOST-ISOLATE-REINSTALL",
            "guidance": "Remotely push agent signature update and verify health status in centralized EDR console."
        })

    # Priority 4: C2 / Egress Anomaly Containment
    outbound_anomaly = float(asset.get("outbound_traffic_anomaly", 0))
    threat_intel = int(asset.get("threat_intel_feed_hits", 0))
    if outbound_anomaly >= 4.0 or threat_intel > 0:
        recommendations.append({
            "priority": "P1 - Immediate",
            "action": "Quarantine Host & Sever Suspicious Egress Connections",
            "estimated_risk_reduction": 18.0,
            "timeframe": "< 1 Hour",
            "soc_playbook": "IR-PLAYBOOK-HOST-ISOLATION-09",
            "guidance": "Execute firewall layer-7 egress block on suspicious IP destinations and initiate memory dump for forensic analysis."
        })

    # Priority 5: Attack Surface Reduction
    if int(asset.get("has_public_ip", 0)) == 1 and int(asset.get("open_ports_count", 0)) > 10:
        recommendations.append({
            "priority": "P3 - Medium",
            "action": "Harden Perimeter Ingress Rules & Close Non-Essential Ports",
            "estimated_risk_reduction": 8.0,
            "timeframe": "< 3 Days",
            "soc_playbook": "NET-PLAYBOOK-FIREWALL-HARDEN-03",
            "guidance": "Place management ports behind zero-trust network access (ZTNA) or corporate VPN gateway."
        })

    if not recommendations:
        recommendations.append({
            "priority": "P4 - Routine",
            "action": "Maintain Continuous Threat Surface Monitoring",
            "estimated_risk_reduction": 2.0,
            "timeframe": "Ongoing",
            "soc_playbook": "SEC-OPS-MONITOR-01",
            "guidance": "Asset is currently well-controlled. Continue automated daily vulnerability and behavioral scanning."
        })

    return recommendations

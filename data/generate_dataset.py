"""
Intelligent Cyber Risk Prediction System
Synthetic Historical & Real-time Telemetry Dataset Generator

Generates realistic enterprise cybersecurity telemetry and historical incident data
featuring non-linear attack interactions, defense controls, and stochastic variations.
"""

import numpy as np
import pandas as pd
import os
import argparse

np.random.seed(42)

ASSET_TYPES = [
    "Domain Controller",
    "Database Server",
    "Web Application",
    "Cloud Compute",
    "User Workstation",
    "API Gateway",
    "VPN Concentrator",
]

CRITICALITY_TIERS = [
    "Tier 1 - Mission Critical",
    "Tier 2 - High",
    "Tier 3 - Medium",
    "Tier 4 - Low",
]

DATA_SENSITIVITIES = [
    "Restricted / PII",
    "Confidential",
    "Internal Only",
    "Public",
]

EDR_STATUSES = [
    "Active & Updated",
    "Outdated Signatures",
    "Service Disabled",
    "Not Installed",
]

PRIVILEGE_LEVELS = [
    "Domain Admin",
    "Local Admin",
    "Service Account",
    "Standard User",
]

NETWORK_SEGMENTS = [
    "DMZ",
    "Corporate Internal",
    "PCI-DSS Enclave",
    "Cloud VPC",
    "Guest / Branch",
]

def generate_cyber_risk_dataset(num_samples: int = 10000) -> pd.DataFrame:
    """Generate a realistic dataset for cyber risk prediction."""
    asset_ids = [f"AST-{i:05d}" for i in range(1001, 1001 + num_samples)]
    
    asset_types = np.random.choice(
        ASSET_TYPES, size=num_samples, p=[0.08, 0.15, 0.20, 0.22, 0.25, 0.05, 0.05]
    )
    
    criticality = []
    for at in asset_types:
        if at in ["Domain Controller", "Database Server"]:
            criticality.append(np.random.choice(CRITICALITY_TIERS, p=[0.70, 0.25, 0.05, 0.00]))
        elif at in ["Web Application", "API Gateway"]:
            criticality.append(np.random.choice(CRITICALITY_TIERS, p=[0.30, 0.50, 0.15, 0.05]))
        elif at == "VPN Concentrator":
            criticality.append(np.random.choice(CRITICALITY_TIERS, p=[0.40, 0.40, 0.15, 0.05]))
        else: # Workstation, Cloud Compute
            criticality.append(np.random.choice(CRITICALITY_TIERS, p=[0.05, 0.20, 0.45, 0.30]))

    data_sens = []
    for c in criticality:
        if "Tier 1" in c:
            data_sens.append(np.random.choice(DATA_SENSITIVITIES, p=[0.65, 0.25, 0.10, 0.00]))
        elif "Tier 2" in c:
            data_sens.append(np.random.choice(DATA_SENSITIVITIES, p=[0.30, 0.45, 0.20, 0.05]))
        elif "Tier 3" in c:
            data_sens.append(np.random.choice(DATA_SENSITIVITIES, p=[0.10, 0.30, 0.50, 0.10]))
        else:
            data_sens.append(np.random.choice(DATA_SENSITIVITIES, p=[0.02, 0.08, 0.40, 0.50]))

    # Network features
    has_public_ip = []
    open_ports = []
    network_segment = []
    for at in asset_types:
        if at in ["Web Application", "API Gateway", "VPN Concentrator"]:
            has_public_ip.append(np.random.choice([1, 0], p=[0.85, 0.15]))
            open_ports.append(int(np.random.gamma(shape=3.0, scale=3.0) + 2))
            network_segment.append(np.random.choice(NETWORK_SEGMENTS, p=[0.75, 0.05, 0.05, 0.15, 0.00]))
        elif at == "Domain Controller":
            has_public_ip.append(0)
            open_ports.append(int(np.random.gamma(shape=2.5, scale=2.5) + 3))
            network_segment.append(np.random.choice(NETWORK_SEGMENTS, p=[0.0, 0.90, 0.10, 0.0, 0.0]))
        elif at == "Database Server":
            has_public_ip.append(np.random.choice([1, 0], p=[0.05, 0.95]))
            open_ports.append(int(np.random.gamma(shape=2.0, scale=2.0) + 1))
            network_segment.append(np.random.choice(NETWORK_SEGMENTS, p=[0.05, 0.45, 0.40, 0.10, 0.0]))
        else: # Workstation, Cloud
            has_public_ip.append(np.random.choice([1, 0], p=[0.15, 0.85]))
            open_ports.append(int(np.random.gamma(shape=1.5, scale=2.0) + 1))
            network_segment.append(np.random.choice(NETWORK_SEGMENTS, p=[0.05, 0.55, 0.05, 0.25, 0.10]))

    open_ports = [min(max(p, 1), 60) for p in open_ports]

    # Vulnerability metrics
    vulnerability_cvss_max = np.round(np.random.beta(a=2.5, b=2.2, size=num_samples) * 10.0, 1)
    vulnerability_cvss_mean = np.round(np.clip(vulnerability_cvss_max - np.random.uniform(0.5, 3.5, size=num_samples), 0.0, 10.0), 1)
    unpatched_vulnerabilities_count = np.random.poisson(lam=4.5, size=num_samples)
    patch_delay_days = np.random.exponential(scale=35.0, size=num_samples).astype(int)
    patch_delay_days = np.clip(patch_delay_days, 0, 365)

    # Real-time Telemetry & Behavioral signals
    failed_logins_24h = np.random.negative_binomial(n=1, p=0.08, size=num_samples)
    # inject targeted brute force spikes in 6% of assets
    spike_indices = np.random.choice(num_samples, size=int(num_samples * 0.06), replace=False)
    failed_logins_24h[spike_indices] += np.random.randint(150, 800, size=len(spike_indices))

    outbound_traffic_anomaly = np.round(np.random.exponential(scale=1.2, size=num_samples), 2)
    # inject data exfiltration / beaconing anomalies in 4% of assets
    anomaly_indices = np.random.choice(num_samples, size=int(num_samples * 0.04), replace=False)
    outbound_traffic_anomaly[anomaly_indices] += np.random.uniform(4.0, 9.5, size=len(anomaly_indices))
    outbound_traffic_anomaly = np.clip(outbound_traffic_anomaly, 0.0, 10.0)

    # Defenses & Controls
    edr_status = np.random.choice(
        EDR_STATUSES, size=num_samples, p=[0.72, 0.14, 0.08, 0.06]
    )
    mfa_enforced = np.random.choice([1, 0], size=num_samples, p=[0.78, 0.22])
    threat_intel_feed_hits = np.random.poisson(lam=0.8, size=num_samples)
    past_security_incidents = np.random.poisson(lam=0.5, size=num_samples)
    privilege_level = np.random.choice(
        PRIVILEGE_LEVELS, size=num_samples, p=[0.10, 0.18, 0.22, 0.50]
    )

    # ------------------ Compute Ground Truth Cyber Risk Score ------------------
    # Baseline vulnerability exploitation risk (0 to 35)
    vuln_risk = (
        (vulnerability_cvss_max / 10.0) * 22.0 +
        (vulnerability_cvss_mean / 10.0) * 8.0 +
        np.clip(unpatched_vulnerabilities_count / 10.0, 0, 1.0) * 8.0 +
        np.clip(patch_delay_days / 60.0, 0, 1.0) * 7.0
    )

    # Exposure & Attack Surface risk (0 to 25)
    exposure_risk = (
        np.array(has_public_ip) * 12.0 +
        np.clip(np.array(open_ports) / 25.0, 0, 1.0) * 8.0 +
        np.array([5.0 if s == "DMZ" else 2.0 for s in network_segment])
    )

    # Behavioral & Threat Telemetry risk (0 to 30)
    telemetry_risk = (
        np.clip(failed_logins_24h / 60.0, 0, 1.0) * 12.0 +
        (outbound_traffic_anomaly / 10.0) * 12.0 +
        np.clip(threat_intel_feed_hits / 3.0, 0, 1.0) * 6.0
    )

    # Asset Impact & Criticality Multiplier (0.85x to 1.35x)
    impact_multipliers = {
        "Tier 1 - Mission Critical": 1.25,
        "Tier 2 - High": 1.10,
        "Tier 3 - Medium": 0.95,
        "Tier 4 - Low": 0.85,
    }
    crit_mult = np.array([impact_multipliers[c] for c in criticality])

    # Defensive Mitigation Discount / Penalty (-12 to +16)
    defense_impact = np.zeros(num_samples)
    for i in range(num_samples):
        penalty = 0.0
        # MFA bonus or penalty
        if mfa_enforced[i] == 1:
            penalty -= 8.0
        else:
            penalty += 10.0

        # EDR Status
        if edr_status[i] == "Active & Updated":
            penalty -= 6.0
        elif edr_status[i] == "Outdated Signatures":
            penalty += 5.0
        elif edr_status[i] == "Service Disabled":
            penalty += 12.0
        elif edr_status[i] == "Not Installed":
            penalty += 14.0

        # High privilege penalty
        if privilege_level[i] == "Domain Admin":
            penalty += 6.0
        elif privilege_level[i] == "Local Admin":
            penalty += 3.0

        defense_impact[i] = penalty

    # Compound Non-linear interaction: (Critical CVSS > 8.0 AND Public IP AND MFA disabled)
    compound_attack_scenario = (
        (vulnerability_cvss_max >= 8.0) &
        (np.array(has_public_ip) == 1) &
        (mfa_enforced == 0)
    ).astype(float) * 16.0

    # Total Raw Risk Score Calculation (baseline normalized to ~45)
    raw_risk = (vuln_risk * 0.5 + exposure_risk * 0.5 + telemetry_risk * 0.5 + defense_impact + compound_attack_scenario + 15.0) * crit_mult
    
    # Add realistic stochastic noise (sensor jitter / zero-day uncertainty)
    noise = np.random.normal(0, 3.0, size=num_samples)
    total_risk = np.clip(np.round(raw_risk + noise, 1), 0.0, 100.0)

    # Categorize Risk Level
    risk_level = []
    for r in total_risk:
        if r < 28.0:
            risk_level.append("Low")
        elif r < 48.0:
            risk_level.append("Medium")
        elif r < 68.0:
            risk_level.append("High")
        else:
            risk_level.append("Critical")

    # Determine Likely Attack Vector
    likely_attack_vector = []
    for i in range(num_samples):
        if total_risk[i] < 28.0:
            likely_attack_vector.append("Low Threat / Routine")
        elif failed_logins_24h[i] > 60 and mfa_enforced[i] == 0:
            likely_attack_vector.append("Credential Abuse / Brute Force")
        elif outbound_traffic_anomaly[i] > 4.5 or threat_intel_feed_hits[i] >= 3:
            likely_attack_vector.append("Data Exfiltration / C2")
        elif vulnerability_cvss_max[i] >= 7.5 and unpatched_vulnerabilities_count[i] >= 3:
            likely_attack_vector.append("Vulnerability Exploitation (RCE)")
        elif privilege_level[i] in ["Domain Admin", "Local Admin"] and edr_status[i] != "Active & Updated":
            likely_attack_vector.append("Privilege Escalation")
        elif has_public_ip[i] == 1 and open_ports[i] > 15:
            likely_attack_vector.append("Perimeter Misconfiguration")
        else:
            likely_attack_vector.append("Phishing / Lateral Movement")

    df = pd.DataFrame({
        "asset_id": asset_ids,
        "asset_type": asset_types,
        "criticality_tier": criticality,
        "data_sensitivity": data_sens,
        "network_segment": network_segment,
        "has_public_ip": has_public_ip,
        "open_ports_count": open_ports,
        "vulnerability_cvss_max": vulnerability_cvss_max,
        "vulnerability_cvss_mean": vulnerability_cvss_mean,
        "unpatched_vulnerabilities_count": unpatched_vulnerabilities_count,
        "patch_delay_days": patch_delay_days,
        "failed_logins_24h": failed_logins_24h,
        "outbound_traffic_anomaly": outbound_traffic_anomaly,
        "threat_intel_feed_hits": threat_intel_feed_hits,
        "past_security_incidents": past_security_incidents,
        "endpoint_edr_status": edr_status,
        "mfa_enforced": mfa_enforced,
        "privilege_access_level": privilege_level,
        "risk_score": total_risk,
        "risk_level": risk_level,
        "likely_attack_vector": likely_attack_vector
    })

    return df

def main():
    parser = argparse.ArgumentParser(description="Generate Cyber Risk Telemetry Dataset")
    parser.add_argument("--samples", type=int, default=10000, help="Number of records to generate")
    parser.add_argument("--output", type=str, default=None, help="Output CSV path")
    args = parser.parse_args()

    curr_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = args.output or os.path.join(curr_dir, "historical_cyber_risk_data.csv")

    print(f"[*] Generating {args.samples} synthetic cybersecurity risk records...")
    df = generate_cyber_risk_dataset(args.samples)
    df.to_csv(output_path, index=False)
    print(f"[+] Dataset successfully created at: {output_path}")
    print(f"[+] Risk Level Distribution:\n{df['risk_level'].value_counts(normalize=True).round(3)}")
    print(f"[+] Mean Risk Score: {df['risk_score'].mean():.2f} (Min: {df['risk_score'].min():.1f}, Max: {df['risk_score'].max():.1f})")

if __name__ == "__main__":
    main()

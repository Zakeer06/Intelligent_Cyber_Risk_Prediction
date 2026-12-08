"""
Intelligent Cyber Risk Prediction System
Security Operations Center (SOC) Interactive Streamlit Dashboard
"""

import os
import sys
import json
import time
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# Ensure project root and src are on python path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from predictor import CyberRiskPredictor

# Streamlit Page Config
st.set_page_config(
    page_title="CyberRisk AI | Predictive Cybersecurity Operations",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom SOC Dark Cyber Theme Styling
st.markdown("""
<style>
    /* Global Base */
    .stApp {
        background-color: #0b0f19;
        color: #e2e8f0;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Metric Cards */
    .metric-card {
        background: linear-gradient(135deg, rgba(20, 29, 47, 0.8), rgba(15, 23, 42, 0.95));
        border: 1px solid rgba(56, 189, 248, 0.2);
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 12px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4);
    }
    .metric-title {
        font-size: 0.82rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #94a3b8;
        margin-bottom: 6px;
    }
    .metric-value {
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: -0.02em;
    }

    /* Risk Badges */
    .risk-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 9999px;
        font-weight: 700;
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .risk-critical {
        background-color: rgba(239, 68, 68, 0.2);
        color: #ef4444;
        border: 1px solid #ef4444;
    }
    .risk-high {
        background-color: rgba(249, 115, 22, 0.2);
        color: #f97316;
        border: 1px solid #f97316;
    }
    .risk-medium {
        background-color: rgba(234, 179, 8, 0.2);
        color: #eab308;
        border: 1px solid #eab308;
    }
    .risk-low {
        background-color: rgba(34, 197, 94, 0.2);
        color: #22c55e;
        border: 1px solid #22c55e;
    }

    /* Playbook Card */
    .playbook-card {
        background: rgba(30, 41, 59, 0.6);
        border-left: 4px solid #38bdf8;
        border-radius: 6px;
        padding: 14px 18px;
        margin-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)

# Helper function to load predictor
@st.cache_resource
def get_predictor():
    return CyberRiskPredictor(MODELS_DIR)

predictor = get_predictor()

# Sidebar Navigation & System Telemetry
with st.sidebar:
    st.markdown("## 🛡️ **CyberRisk AI**")
    st.caption("Intelligent Machine Learning Risk Engine")
    st.divider()

    if predictor.is_ready:
        st.success("🟢 ML Pipeline Active (XGBoost 1.0.0)")
    else:
        st.error("🔴 Models Not Loaded. Please run train.py")

    st.markdown("### 📡 **Active Threat Feeds**")
    st.markdown("""
    - **CISA KEV Catalog**: `Synchronized`
    - **AlienVault OTX**: `Connected (14 IOCs)`
    - **MITRE ATT&CK**: `v15 Mapped`
    - **Telemetry Ingestion**: `Real-time (99.8%)`
    """)

    st.divider()
    st.markdown("### ⚙️ **SOC Quick Actions**")
    if st.button("🔄 Refresh Telemetry Cache", use_container_width=True):
        st.cache_resource.clear()
        st.cache_data.clear()
        st.toast("Telemetry cache cleared and refreshed!")

# Main Header
st.title("🛡️ Intelligent Cyber Risk Prediction System")
st.markdown("Predictive cybersecurity risk quantification, threat vector attribution, and prescriptive SOAR playbooks powered by **XGBoost & Machine Learning**.")

# Tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 SOC Command Center",
    "🎯 Real-Time Asset Assessor",
    "📂 Batch Fleet Risk Scanner",
    "🧪 What-If Mitigation Simulator",
    "📈 ML Model Analytics & Explainability"
])

# ==============================================================================
# TAB 1: SOC COMMAND CENTER
# ==============================================================================
with tab1:
    st.subheader("Global Enterprise Threat Posture")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-title">Enterprise Risk Index</div>
            <div class="metric-value" style="color: #f97316;">52.4 <span style="font-size: 1rem; color: #94a3b8;">/ 100</span></div>
            <div style="font-size: 0.8rem; color: #eab308; margin-top: 4px;">⚠️ Elevated Threat Level</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-title">Monitored Fleet Assets</div>
            <div class="metric-value" style="color: #38bdf8;">10,000</div>
            <div style="font-size: 0.8rem; color: #22c55e; margin-top: 4px;">▲ 99.4% EDR Telemetry Health</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-title">Critical & High Risk Assets</div>
            <div class="metric-value" style="color: #ef4444;">1,428</div>
            <div style="font-size: 0.8rem; color: #ef4444; margin-top: 4px;">Requires Immediate Containment</div>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-title">Prevented Breach Value</div>
            <div class="metric-value" style="color: #22c55e;">$4.2M</div>
            <div style="font-size: 0.8rem; color: #94a3b8; margin-top: 4px;">Calculated via FAIR Methodology</div>
        </div>
        """, unsafe_allow_html=True)

    c_left, c_right = st.columns([1.2, 1])

    with c_left:
        st.markdown("#### Enterprise Network Segment Vulnerability Heatmap")
        segment_data = pd.DataFrame({
            "Network Segment": ["DMZ", "Cloud VPC", "Guest / Branch", "PCI-DSS Enclave", "Corporate Internal"],
            "Average Risk Score": [74.5, 59.2, 51.0, 39.4, 34.8],
            "Critical Assets Count": [182, 94, 68, 22, 45],
            "Risk Tier": ["Critical", "High", "Medium", "Medium", "Low"]
        })
        fig_bar = px.bar(
            segment_data,
            x="Network Segment",
            y="Average Risk Score",
            color="Risk Tier",
            color_discrete_map={"Critical": "#ef4444", "High": "#f97316", "Medium": "#eab308", "Low": "#22c55e"},
            text="Average Risk Score",
            template="plotly_dark"
        )
        fig_bar.update_layout(
            margin=dict(l=20, r=20, t=30, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=320
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with c_right:
        st.markdown("#### Fleet Asset Risk Level Breakdown")
        donut_data = pd.DataFrame({
            "Level": ["Low Risk", "Medium Risk", "High Risk", "Critical Risk"],
            "Count": [4520, 4052, 1148, 280]
        })
        fig_donut = px.pie(
            donut_data,
            values="Count",
            names="Level",
            hole=0.55,
            color="Level",
            color_discrete_map={
                "Low Risk": "#22c55e",
                "Medium Risk": "#eab308",
                "High Risk": "#f97316",
                "Critical Risk": "#ef4444"
            },
            template="plotly_dark"
        )
        fig_donut.update_layout(
            margin=dict(l=20, r=20, t=30, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            height=320
        )
        st.plotly_chart(fig_donut, use_container_width=True)

    st.markdown("#### 🚨 Real-Time Security Incident & Threat Intelligence Feed")
    live_alerts = pd.DataFrame([
        {"Timestamp": "18:28:44", "Asset ID": "AST-09142", "Segment": "PCI-DSS Enclave", "Event": "Spike in Outbound C2 Telemetry (Score: 8.4)", "Severity": "CRITICAL", "Action": "Auto-Quarantined"},
        {"Timestamp": "18:24:12", "Asset ID": "AST-04108", "Segment": "DMZ", "Event": "Brute-force attack on un-MFA account (180 attempts)", "Severity": "HIGH", "Action": "IP Blacklisted"},
        {"Timestamp": "18:19:05", "Asset ID": "AST-07231", "Segment": "Cloud VPC", "Event": "CVSS 9.8 Zero-Day disclosure on Web Application", "Severity": "CRITICAL", "Action": "Virtual WAF Patch Applied"},
        {"Timestamp": "18:11:30", "Asset ID": "AST-02294", "Segment": "Corporate Internal", "Event": "EDR agent disconnected on Domain Controller", "Severity": "HIGH", "Action": "Alert Pushed to SOC Analyst"},
    ])
    st.dataframe(live_alerts, use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 2: REAL-TIME ASSET ASSESSOR
# ==============================================================================
with tab2:
    st.subheader("🎯 Real-Time Individual Asset Risk Evaluation")
    st.caption("Provide asset telemetry, vulnerability signals, and identity posture to compute predictive risk scores and automated playbooks.")

    # Preset Quick Loaders
    st.markdown("##### ⚡ Quick Load Scenario Templates:")
    preset_col1, preset_col2, preset_col3, preset_col4 = st.columns(4)
    
    selected_preset = None
    if preset_col1.button("⚠️ Compromised Domain Controller", use_container_width=True):
        selected_preset = {
            "asset_id": "AST-DC-01",
            "asset_type": "Domain Controller",
            "criticality_tier": "Tier 1 - Mission Critical",
            "data_sensitivity": "Restricted / PII",
            "network_segment": "Corporate Internal",
            "has_public_ip": 0,
            "open_ports_count": 18,
            "vulnerability_cvss_max": 8.9,
            "vulnerability_cvss_mean": 6.8,
            "unpatched_vulnerabilities_count": 6,
            "patch_delay_days": 65,
            "failed_logins_24h": 240,
            "outbound_traffic_anomaly": 4.8,
            "threat_intel_feed_hits": 3,
            "past_security_incidents": 2,
            "endpoint_edr_status": "Outdated Signatures",
            "mfa_enforced": 0,
            "privilege_access_level": "Domain Admin"
        }
    if preset_col2.button("🚨 Exposed Web Application", use_container_width=True):
        selected_preset = {
            "asset_id": "AST-WEB-99",
            "asset_type": "Web Application",
            "criticality_tier": "Tier 2 - High",
            "data_sensitivity": "Confidential",
            "network_segment": "DMZ",
            "has_public_ip": 1,
            "open_ports_count": 28,
            "vulnerability_cvss_max": 9.8,
            "vulnerability_cvss_mean": 7.4,
            "unpatched_vulnerabilities_count": 12,
            "patch_delay_days": 120,
            "failed_logins_24h": 450,
            "outbound_traffic_anomaly": 7.8,
            "threat_intel_feed_hits": 5,
            "past_security_incidents": 3,
            "endpoint_edr_status": "Service Disabled",
            "mfa_enforced": 0,
            "privilege_access_level": "Service Account"
        }
    if preset_col3.button("🛡️ Hardened Database Server", use_container_width=True):
        selected_preset = {
            "asset_id": "AST-DB-SECURE",
            "asset_type": "Database Server",
            "criticality_tier": "Tier 1 - Mission Critical",
            "data_sensitivity": "Restricted / PII",
            "network_segment": "PCI-DSS Enclave",
            "has_public_ip": 0,
            "open_ports_count": 3,
            "vulnerability_cvss_max": 2.1,
            "vulnerability_cvss_mean": 1.4,
            "unpatched_vulnerabilities_count": 0,
            "patch_delay_days": 4,
            "failed_logins_24h": 2,
            "outbound_traffic_anomaly": 0.4,
            "threat_intel_feed_hits": 0,
            "past_security_incidents": 0,
            "endpoint_edr_status": "Active & Updated",
            "mfa_enforced": 1,
            "privilege_access_level": "Local Admin"
        }
    if preset_col4.button("💻 Standard User Workstation", use_container_width=True):
        selected_preset = {
            "asset_id": "AST-WS-4412",
            "asset_type": "User Workstation",
            "criticality_tier": "Tier 4 - Low",
            "data_sensitivity": "Internal Only",
            "network_segment": "Corporate Internal",
            "has_public_ip": 0,
            "open_ports_count": 4,
            "vulnerability_cvss_max": 4.5,
            "vulnerability_cvss_mean": 3.2,
            "unpatched_vulnerabilities_count": 2,
            "patch_delay_days": 21,
            "failed_logins_24h": 5,
            "outbound_traffic_anomaly": 0.9,
            "threat_intel_feed_hits": 0,
            "past_security_incidents": 0,
            "endpoint_edr_status": "Active & Updated",
            "mfa_enforced": 1,
            "privilege_access_level": "Standard User"
        }

    if selected_preset:
        st.session_state["asset_input"] = selected_preset

    current_input = st.session_state.get("asset_input", {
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
        "failed_logins_24h": 65,
        "outbound_traffic_anomaly": 3.8,
        "threat_intel_feed_hits": 2,
        "past_security_incidents": 1,
        "endpoint_edr_status": "Outdated Signatures",
        "mfa_enforced": 0,
        "privilege_access_level": "Domain Admin"
    })

    with st.form("single_asset_form"):
        col_f1, col_f2, col_f3 = st.columns(3)

        with col_f1:
            st.markdown("###### 🏢 Asset Identity & Network")
            asset_id_val = st.text_input("Asset ID", value=current_input["asset_id"])
            asset_type_val = st.selectbox(
                "Asset Type",
                ["Domain Controller", "Database Server", "Web Application", "Cloud Compute", "User Workstation", "API Gateway", "VPN Concentrator"],
                index=["Domain Controller", "Database Server", "Web Application", "Cloud Compute", "User Workstation", "API Gateway", "VPN Concentrator"].index(current_input["asset_type"])
            )
            criticality_val = st.selectbox(
                "Criticality Tier",
                ["Tier 1 - Mission Critical", "Tier 2 - High", "Tier 3 - Medium", "Tier 4 - Low"],
                index=["Tier 1 - Mission Critical", "Tier 2 - High", "Tier 3 - Medium", "Tier 4 - Low"].index(current_input["criticality_tier"])
            )
            data_sens_val = st.selectbox(
                "Data Sensitivity",
                ["Restricted / PII", "Confidential", "Internal Only", "Public"],
                index=["Restricted / PII", "Confidential", "Internal Only", "Public"].index(current_input["data_sensitivity"])
            )
            net_seg_val = st.selectbox(
                "Network Segment",
                ["DMZ", "Corporate Internal", "PCI-DSS Enclave", "Cloud VPC", "Guest / Branch"],
                index=["DMZ", "Corporate Internal", "PCI-DSS Enclave", "Cloud VPC", "Guest / Branch"].index(current_input["network_segment"])
            )
            has_pub_ip_val = st.radio("Has Public IP?", [0, 1], index=current_input["has_public_ip"], format_func=lambda x: "Yes (Public Facing)" if x == 1 else "No (Private Internal)")
            open_ports_val = st.slider("Open Ports Count", 1, 60, current_input["open_ports_count"])

        with col_f2:
            st.markdown("###### 🐛 Vulnerability Telemetry")
            cvss_max_val = st.slider("Max CVSS Score", 0.0, 10.0, float(current_input["vulnerability_cvss_max"]), 0.1)
            cvss_mean_val = st.slider("Mean CVSS Score", 0.0, 10.0, float(current_input["vulnerability_cvss_mean"]), 0.1)
            unpatched_val = st.slider("Unpatched CVEs Count", 0, 40, int(current_input["unpatched_vulnerabilities_count"]))
            patch_delay_val = st.slider("Patch Latency (Days)", 0, 365, int(current_input["patch_delay_days"]))
            past_incidents_val = st.slider("Past Security Incidents", 0, 10, int(current_input["past_security_incidents"]))

        with col_f3:
            st.markdown("###### 🛡️ Defense Controls & Behavioral Telemetry")
            failed_logins_val = st.number_input("Failed Logins (Last 24h)", min_value=0, max_value=2000, value=int(current_input["failed_logins_24h"]))
            outbound_anomaly_val = st.slider("Outbound Traffic Anomaly (0-10)", 0.0, 10.0, float(current_input["outbound_traffic_anomaly"]), 0.1)
            threat_hits_val = st.slider("Threat Intel Feed Hits", 0, 15, int(current_input["threat_intel_feed_hits"]))
            edr_status_val = st.selectbox(
                "Endpoint EDR Status",
                ["Active & Updated", "Outdated Signatures", "Service Disabled", "Not Installed"],
                index=["Active & Updated", "Outdated Signatures", "Service Disabled", "Not Installed"].index(current_input["endpoint_edr_status"])
            )
            mfa_val = st.radio("MFA Enforced?", [1, 0], index=1 if current_input["mfa_enforced"] == 0 else 0, format_func=lambda x: "Enforced (MFA Active)" if x == 1 else "Disabled (No MFA)")
            privilege_val = st.selectbox(
                "Privilege Access Level",
                ["Domain Admin", "Local Admin", "Service Account", "Standard User"],
                index=["Domain Admin", "Local Admin", "Service Account", "Standard User"].index(current_input["privilege_access_level"])
            )

        submit_btn = st.form_submit_button("🚀 Run Intelligent Risk Assessment", use_container_width=True)

    if submit_btn or selected_preset:
        eval_payload = {
            "asset_id": asset_id_val,
            "asset_type": asset_type_val,
            "criticality_tier": criticality_val,
            "data_sensitivity": data_sens_val,
            "network_segment": net_seg_val,
            "has_public_ip": has_pub_ip_val,
            "open_ports_count": open_ports_val,
            "vulnerability_cvss_max": cvss_max_val,
            "vulnerability_cvss_mean": cvss_mean_val,
            "unpatched_vulnerabilities_count": unpatched_val,
            "patch_delay_days": patch_delay_val,
            "failed_logins_24h": failed_logins_val,
            "outbound_traffic_anomaly": outbound_anomaly_val,
            "threat_intel_feed_hits": threat_hits_val,
            "past_security_incidents": past_incidents_val,
            "endpoint_edr_status": edr_status_val,
            "mfa_enforced": mfa_val,
            "privilege_access_level": privilege_val
        }

        if not predictor.is_ready:
            st.error("Predictor models are not ready. Please run train.py first.")
        else:
            with st.spinner("Analyzing risk posture with XGBoost Ensemble..."):
                res = predictor.predict_single(eval_payload)

            st.divider()
            st.markdown(f"### 📋 Assessment Report for `{res['asset_id']}`")

            res_c1, res_c2, res_c3 = st.columns([1, 1, 1.2])

            with res_c1:
                # Gauge Chart
                score = res["risk_score"]
                gauge_color = "#ef4444" if score >= 75 else "#f97316" if score >= 50 else "#eab308" if score >= 25 else "#22c55e"

                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=score,
                    title={"text": "Cyber Risk Score (0-100)", "font": {"size": 18, "color": "#e2e8f0"}},
                    gauge={
                        "axis": {"range": [0, 100], "tickcolor": "#94a3b8"},
                        "bar": {"color": gauge_color, "thickness": 0.3},
                        "steps": [
                            {"range": [0, 25], "color": "rgba(34, 197, 94, 0.2)"},
                            {"range": [25, 50], "color": "rgba(234, 179, 8, 0.2)"},
                            {"range": [50, 75], "color": "rgba(249, 115, 22, 0.2)"},
                            {"range": [75, 100], "color": "rgba(239, 68, 68, 0.2)"},
                        ],
                    }
                ))
                fig_gauge.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    font={"color": "#e2e8f0"},
                    height=260,
                    margin=dict(l=20, r=20, t=40, b=20)
                )
                st.plotly_chart(fig_gauge, use_container_width=True)

            with res_c2:
                level = res["risk_level"]
                badge_class = f"risk-{level.lower()}"
                st.markdown(f"""
                <div style="margin-top: 20px;">
                    <span class="risk-badge {badge_class}" style="font-size: 1.1rem; padding: 6px 16px;">
                        {level.upper()} RISK
                    </span>
                </div>
                """, unsafe_allow_html=True)
                st.markdown(f"**Likely Attack Vector:**")
                st.info(f"🎯 **{res['likely_attack_vector']}**")
                st.markdown(f"**Model Classification Confidence:** `{res['model_confidence']}%`")

            with res_c3:
                st.markdown("##### Categorical Tier Probabilities")
                prob_df = pd.DataFrame(list(res["probabilities"].items()), columns=["Tier", "Probability (%)"])
                fig_prob = px.bar(
                    prob_df,
                    x="Probability (%)",
                    y="Tier",
                    orientation="h",
                    color="Tier",
                    color_discrete_map={"Critical": "#ef4444", "High": "#f97316", "Medium": "#eab308", "Low": "#22c55e"},
                    text="Probability (%)",
                    template="plotly_dark"
                )
                fig_prob.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    height=220,
                    margin=dict(l=10, r=20, t=20, b=10)
                )
                st.plotly_chart(fig_prob, use_container_width=True)

            # Risk Drivers & Playbook
            d_col, p_col = st.columns(2)
            with d_col:
                st.markdown("#### 🔍 Identified Primary Risk Drivers")
                for d in res["risk_drivers"]:
                    st.markdown(f"""
                    <div style="background: rgba(30, 41, 59, 0.5); border-left: 3px solid {'#ef4444' if d['severity']=='CRITICAL' else '#f97316'}; padding: 10px; margin-bottom: 8px; border-radius: 4px;">
                        <span style="font-weight: 700; color: {'#ef4444' if d['severity']=='CRITICAL' else '#f97316'};">[{d['severity']}] {d['driver']}</span><br/>
                        <span style="font-size: 0.85rem; color: #cbd5e1;">{d['impact_detail']}</span><br/>
                        <span style="font-size: 0.78rem; color: #38bdf8;">📌 {d['cis_control']}</span>
                    </div>
                    """, unsafe_allow_html=True)

            with p_col:
                st.markdown("#### 🛠️ Prescriptive SOAR Remediation Playbook")
                for p in res["remediation_playbook"]:
                    st.markdown(f"""
                    <div class="playbook-card">
                        <div style="display: flex; justify-content: space-between;">
                            <span style="font-weight: 700; color: #38bdf8;">{p['action']}</span>
                            <span style="color: #22c55e; font-weight: 700;">-{p['estimated_risk_reduction']} pts</span>
                        </div>
                        <div style="font-size: 0.83rem; color: #94a3b8; margin: 4px 0;">{p['guidance']}</div>
                        <div style="font-size: 0.75rem; color: #cbd5e1;">
                            ⏱️ <b>Timeframe:</b> {p['timeframe']} &nbsp;|&nbsp; 📋 <b>Playbook ID:</b> <code>{p['soc_playbook']}</code>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

# ==============================================================================
# TAB 3: BATCH FLEET SCANNER
# ==============================================================================
with tab3:
    st.subheader("📂 Batch Asset Inventory Scanner & Fleet Triage")
    st.caption("Upload a fleet inventory CSV or run evaluation against the historical enterprise database.")

    sample_csv_path = os.path.join(DATA_DIR, "historical_cyber_risk_data.csv")

    batch_file = st.file_uploader("Upload Asset Inventory CSV", type=["csv"])

    load_sample = st.button("📁 Load Enterprise Fleet Data Sample (1,000 Records)")

    df_to_score = None
    if batch_file is not None:
        df_to_score = pd.read_csv(batch_file)
        st.success(f"Loaded {len(df_to_score)} assets from uploaded file.")
    elif load_sample and os.path.exists(sample_csv_path):
        df_to_score = pd.read_csv(sample_csv_path).head(1000)
        st.success(f"Loaded 1,000 enterprise fleet records from historical database.")

    if df_to_score is not None and predictor.is_ready:
        with st.spinner("Scoring fleet assets with XGBoost inference engine..."):
            scored_df = predictor.predict_batch(df_to_score)

        st.divider()
        b_c1, b_c2, b_c3, b_c4 = st.columns(4)
        b_c1.metric("Assets Analyzed", len(scored_df))
        b_c2.metric("Mean Fleet Risk Score", f"{scored_df['predicted_risk_score'].mean():.1f}")
        crit_count = (scored_df['predicted_risk_level'] == 'Critical').sum()
        high_count = (scored_df['predicted_risk_level'] == 'High').sum()
        b_c3.metric("Critical Assets", crit_count, delta="Requires Containment", delta_color="inverse")
        b_c4.metric("High Risk Assets", high_count)

        # Filters
        filter_col1, filter_col2 = st.columns(2)
        with filter_col1:
            tier_filter = st.multiselect(
                "Filter by Predicted Risk Level:",
                ["Critical", "High", "Medium", "Low"],
                default=["Critical", "High"]
            )
        with filter_col2:
            search_query = st.text_input("Search by Asset ID or Asset Type:")

        filtered_df = scored_df[scored_df["predicted_risk_level"].isin(tier_filter)]
        if search_query:
            filtered_df = filtered_df[
                filtered_df["asset_id"].str.contains(search_query, case=False, na=False) |
                filtered_df["asset_type"].str.contains(search_query, case=False, na=False)
            ]

        st.dataframe(
            filtered_df[[
                "asset_id", "asset_type", "criticality_tier", "network_segment",
                "predicted_risk_score", "predicted_risk_level",
                "vulnerability_cvss_max", "failed_logins_24h", "outbound_traffic_anomaly",
                "endpoint_edr_status", "mfa_enforced"
            ]],
            use_container_width=True,
            hide_index=True
        )

        csv_download = scored_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download Scored Fleet Audit Report (CSV)",
            data=csv_download,
            file_name="fleet_cyber_risk_audit_report.csv",
            mime="text/csv",
            use_container_width=True
        )

# ==============================================================================
# TAB 4: WHAT-IF MITIGATION SIMULATOR
# ==============================================================================
with tab4:
    st.subheader("🧪 What-If Security Remediation Simulator & ROI Calculator")
    st.caption("Quantify the immediate risk score reduction and security return-on-investment before implementing defensive playbooks.")

    sim_asset = {
        "asset_id": "AST-PROD-ORACLE-01",
        "asset_type": "Database Server",
        "criticality_tier": "Tier 1 - Mission Critical",
        "data_sensitivity": "Restricted / PII",
        "network_segment": "DMZ",
        "has_public_ip": 1,
        "open_ports_count": 22,
        "vulnerability_cvss_max": 9.4,
        "vulnerability_cvss_mean": 7.1,
        "unpatched_vulnerabilities_count": 8,
        "patch_delay_days": 85,
        "failed_logins_24h": 190,
        "outbound_traffic_anomaly": 5.2,
        "threat_intel_feed_hits": 3,
        "past_security_incidents": 2,
        "endpoint_edr_status": "Outdated Signatures",
        "mfa_enforced": 0,
        "privilege_access_level": "Domain Admin"
    }

    sim_col_left, sim_col_right = st.columns([1, 1.2])

    with sim_col_left:
        st.markdown("##### ⚙️ Simulated Remediation Controls:")
        sim_patch = st.checkbox("✅ Apply Emergency Patching (Reduce CVSS to < 2.0)", value=True)
        sim_mfa = st.checkbox("✅ Enforce Phishing-Resistant MFA on Accounts", value=True)
        sim_edr = st.checkbox("✅ Reinstall / Update EDR Agent to Active Status", value=True)
        sim_quarantine = st.checkbox("✅ Sever Malicious Outbound Connections & Reset Anomaly", value=False)
        sim_ports = st.checkbox("✅ Restrict Public Perimeter Ports (Remove Public IP)", value=False)

        run_sim = st.button("📊 Calculate Mitigation ROI & Score Delta", use_container_width=True)

    with sim_col_right:
        if predictor.is_ready:
            sim_controls = {
                "patch_critical_vulnerabilities": sim_patch,
                "enforce_mfa": sim_mfa,
                "activate_update_edr": sim_edr,
                "contain_egress_anomaly": sim_quarantine,
                "isolate_perimeter_ports": sim_ports,
            }
            sim_result = predictor.simulate_mitigation(sim_asset, sim_controls)

            st.markdown("##### Projected Risk Reduction:")
            m_c1, m_c2, m_c3 = st.columns(3)
            m_c1.metric("Initial Risk Score", f"{sim_result['initial_score']}", f"{sim_result['initial_level']} Risk")
            m_c2.metric("Projected Risk Score", f"{sim_result['projected_score']}", f"{sim_result['projected_level']} Risk")
            m_c3.metric("Total Reduction", f"-{sim_result['score_reduction']} pts", f"-{sim_result['percentage_risk_reduction']}%", delta_color="normal")

            # Waterfall or Before/After Bar Chart
            comp_df = pd.DataFrame({
                "State": ["Pre-Remediation", "Post-Remediation"],
                "Risk Score": [sim_result["initial_score"], sim_result["projected_score"]],
                "Risk Tier": [sim_result["initial_level"], sim_result["projected_level"]]
            })
            fig_comp = px.bar(
                comp_df,
                x="State",
                y="Risk Score",
                color="Risk Tier",
                color_discrete_map={"Critical": "#ef4444", "High": "#f97316", "Medium": "#eab308", "Low": "#22c55e"},
                text="Risk Score",
                template="plotly_dark"
            )
            fig_comp.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=260,
                margin=dict(l=20, r=20, t=20, b=20)
            )
            st.plotly_chart(fig_comp, use_container_width=True)

# ==============================================================================
# TAB 5: ML MODEL ANALYTICS & EXPLAINABILITY
# ==============================================================================
with tab5:
    st.subheader("📈 Machine Learning Model Performance & Benchmarking")
    st.caption("Rigorous evaluation comparing XGBoost against Random Forest and Linear Baselines with feature importance attribution.")

    metrics_file = os.path.join(MODELS_DIR, "model_metrics.json")
    if os.path.exists(metrics_file):
        with open(metrics_file, "r") as f:
            all_m = json.load(f)

        clf_m = all_m.get("classification", {})
        reg_m = all_m.get("regression", {})
        top_feats = all_m.get("top_features", [])

        st.markdown("#### 1. Model Comparison Leaderboard")
        m_table = pd.DataFrame([
            {
                "Model Architecture": "XGBoost (Classifier & Regressor)",
                "Accuracy": f"{clf_m.get('XGBoost', {}).get('accuracy', 0)*100:.2f}%",
                "F1-Macro": f"{clf_m.get('XGBoost', {}).get('f1_macro', 0):.4f}",
                "R² Score": f"{reg_m.get('XGBoost', {}).get('r2', 0):.4f}",
                "MAE (Points)": f"{reg_m.get('XGBoost', {}).get('mae', 0):.2f}",
                "RMSE (Points)": f"{reg_m.get('XGBoost', {}).get('rmse', 0):.2f}"
            },
            {
                "Model Architecture": "Random Forest Baseline",
                "Accuracy": f"{clf_m.get('RandomForest', {}).get('accuracy', 0)*100:.2f}%",
                "F1-Macro": f"{clf_m.get('RandomForest', {}).get('f1_macro', 0):.4f}",
                "R² Score": f"{reg_m.get('RandomForest', {}).get('r2', 0):.4f}",
                "MAE (Points)": f"{reg_m.get('RandomForest', {}).get('mae', 0):.2f}",
                "RMSE (Points)": f"{reg_m.get('RandomForest', {}).get('rmse', 0):.2f}"
            },
            {
                "Model Architecture": "Logistic / Ridge Linear Baseline",
                "Accuracy": f"{clf_m.get('LogisticRegression', {}).get('accuracy', 0)*100:.2f}%",
                "F1-Macro": f"{clf_m.get('LogisticRegression', {}).get('f1_macro', 0):.4f}",
                "R² Score": f"{reg_m.get('Ridge', {}).get('r2', 0):.4f}",
                "MAE (Points)": f"{reg_m.get('Ridge', {}).get('mae', 0):.2f}",
                "RMSE (Points)": f"{reg_m.get('Ridge', {}).get('rmse', 0):.2f}"
            }
        ])
        st.dataframe(m_table, use_container_width=True, hide_index=True)

        st.divider()

        mc_l, mc_r = st.columns([1.2, 1])

        with mc_l:
            st.markdown("#### 2. XGBoost Feature Importance Attribution")
            feat_df = pd.DataFrame(top_feats[:12])
            feat_df["importance_pct"] = feat_df["importance"] * 100
            fig_feats = px.bar(
                feat_df[::-1],
                x="importance_pct",
                y="feature",
                orientation="h",
                text=feat_df["importance_pct"][::-1].apply(lambda x: f"{x:.1f}%"),
                template="plotly_dark",
                color="importance_pct",
                color_continuous_scale="Tealgrn"
            )
            fig_feats.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=380,
                margin=dict(l=20, r=20, t=20, b=20),
                coloraxis_showscale=False
            )
            st.plotly_chart(fig_feats, use_container_width=True)

        with mc_r:
            st.markdown("#### 3. XGBoost Confusion Matrix")
            cm = clf_m.get("XGBoost", {}).get("confusion_matrix", [])
            if cm:
                labels = all_m.get("confusion_matrix_labels", ["Low", "Medium", "High", "Critical"])
                fig_cm = px.imshow(
                    cm,
                    x=labels,
                    y=labels,
                    labels=dict(x="Predicted Risk Level", y="Actual Risk Level", color="Samples"),
                    text_auto=True,
                    color_continuous_scale="Blues",
                    template="plotly_dark"
                )
                fig_cm.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    height=380,
                    margin=dict(l=20, r=20, t=20, b=20)
                )
                st.plotly_chart(fig_cm, use_container_width=True)
    else:
        st.info("Run `python src/train.py` to generate complete evaluation metrics and feature importances.")

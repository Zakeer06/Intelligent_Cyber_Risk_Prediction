"""
Intelligent Cyber Risk Prediction System
Data Preprocessing & Feature Engineering Pipeline
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib
import os

# Categorical hierarchy for ordinal features
CRITICALITY_ORDER = [
    "Tier 4 - Low",
    "Tier 3 - Medium",
    "Tier 2 - High",
    "Tier 1 - Mission Critical",
]

SENSITIVITY_ORDER = [
    "Public",
    "Internal Only",
    "Confidential",
    "Restricted / PII",
]

PRIVILEGE_ORDER = [
    "Standard User",
    "Service Account",
    "Local Admin",
    "Domain Admin",
]

RISK_LEVEL_MAP = {
    "Low": 0,
    "Medium": 1,
    "High": 2,
    "Critical": 3
}
RISK_LEVEL_REV_MAP = {v: k for k, v in RISK_LEVEL_MAP.items()}

def compute_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive domain-specific cybersecurity threat and exposure metrics."""
    df = df.copy()

    # Threat Exposure Index (Interaction between CVSS severity, unpatched CVEs, and patch latency)
    df["vuln_latency_index"] = (
        df["vulnerability_cvss_max"] *
        (1.0 + df["unpatched_vulnerabilities_count"] / 10.0) *
        (1.0 + df["patch_delay_days"] / 60.0)
    )

    # Perimeter Attack Surface Score
    df["perimeter_attack_surface"] = df["open_ports_count"] * (df["has_public_ip"] * 2.5 + 1.0)

    # Credential Brute Force Exposure
    # If MFA is not enforced, failed logins pose vastly higher credential stuffing risk
    mfa_multiplier = np.where(df["mfa_enforced"] == 0, 3.0, 0.4)
    df["credential_abuse_risk"] = df["failed_logins_24h"] * mfa_multiplier

    # Active Compromise Telemetry Index (outbound anomaly correlated with threat intel hits)
    df["exfiltration_threat_index"] = df["outbound_traffic_anomaly"] * (df["threat_intel_feed_hits"] + 1.0)

    # Defense Insecurity Gap (unpatched + no MFA + outdated/disabled EDR)
    edr_gap = df["endpoint_edr_status"].map({
        "Active & Updated": 0.0,
        "Outdated Signatures": 1.5,
        "Service Disabled": 3.0,
        "Not Installed": 4.0
    }).fillna(1.0)
    df["defense_insecurity_gap"] = (1 - df["mfa_enforced"]) * 2.5 + edr_gap

    return df

def get_preprocessor():
    """Create scikit-learn ColumnTransformer for preprocessing all feature types."""
    numeric_features = [
        "open_ports_count",
        "has_public_ip",
        "vulnerability_cvss_max",
        "vulnerability_cvss_mean",
        "unpatched_vulnerabilities_count",
        "patch_delay_days",
        "failed_logins_24h",
        "outbound_traffic_anomaly",
        "threat_intel_feed_hits",
        "past_security_incidents",
        "mfa_enforced",
        "vuln_latency_index",
        "perimeter_attack_surface",
        "credential_abuse_risk",
        "exfiltration_threat_index",
        "defense_insecurity_gap"
    ]

    ordinal_features = ["criticality_tier", "data_sensitivity", "privilege_access_level"]
    nominal_features = ["asset_type", "network_segment", "endpoint_edr_status"]

    ordinal_transformer = OrdinalEncoder(categories=[
        CRITICALITY_ORDER,
        SENSITIVITY_ORDER,
        PRIVILEGE_ORDER
    ], handle_unknown="use_encoded_value", unknown_value=-1)

    nominal_transformer = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    numeric_transformer = StandardScaler()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("ord", ordinal_transformer, ordinal_features),
            ("nom", nominal_transformer, nominal_features),
        ],
        remainder="drop"
    )

    return preprocessor, numeric_features, ordinal_features, nominal_features

def prepare_data(data_path: str, test_size: float = 0.2, random_state: int = 42):
    """Load, engineer features, fit preprocessor, and return train/test sets."""
    df = pd.read_csv(data_path)
    df = compute_engineered_features(df)

    preprocessor, num_cols, ord_cols, nom_cols = get_preprocessor()

    feature_cols = num_cols + ord_cols + nom_cols
    X = df[feature_cols]
    y_reg = df["risk_score"]
    y_clf = df["risk_level"].map(RISK_LEVEL_MAP)
    y_attack = df["likely_attack_vector"]

    X_train, X_test, y_reg_train, y_reg_test, y_clf_train, y_clf_test, y_att_train, y_att_test = train_test_split(
        X, y_reg, y_clf, y_attack, test_size=test_size, random_state=random_state, stratify=y_clf
    )

    # Fit preprocessor on training features
    preprocessor.fit(X_train)
    X_train_trans = preprocessor.transform(X_train)
    X_test_trans = preprocessor.transform(X_test)

    # Get feature names after transformation
    nom_encoded_names = list(preprocessor.named_transformers_["nom"].get_feature_names_out(nom_cols))
    all_feature_names = num_cols + ord_cols + nom_encoded_names

    return {
        "preprocessor": preprocessor,
        "feature_names": all_feature_names,
        "raw_features": feature_cols,
        "X_train_raw": X_train,
        "X_test_raw": X_test,
        "X_train": X_train_trans,
        "X_test": X_test_trans,
        "y_reg_train": y_reg_train.values,
        "y_reg_test": y_reg_test.values,
        "y_clf_train": y_clf_train.values,
        "y_clf_test": y_clf_test.values,
        "y_att_train": y_att_train.values,
        "y_att_test": y_att_test.values,
    }

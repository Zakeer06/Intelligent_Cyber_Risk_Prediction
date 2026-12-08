"""
Intelligent Cyber Risk Prediction System
Model Training & Comparative Evaluation Pipeline
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from datetime import datetime

from xgboost import XGBClassifier, XGBRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
    mean_absolute_error, mean_squared_error, r2_score
)

from data_preprocessing import prepare_data, RISK_LEVEL_REV_MAP

def train_and_evaluate(data_path: str, models_dir: str):
    """Train XGBoost, baseline models, evaluate performance, and persist artifacts."""
    os.makedirs(models_dir, exist_ok=True)
    print(f"[*] Loading and engineering features from: {data_path}")
    
    data = prepare_data(data_path)
    X_train = data["X_train"]
    X_test = data["X_test"]
    y_reg_train = data["y_reg_train"]
    y_reg_test = data["y_reg_test"]
    y_clf_train = data["y_clf_train"]
    y_clf_test = data["y_clf_test"]
    feature_names = data["feature_names"]

    print(f"[+] Processed feature matrix shape: {X_train.shape} (Features: {len(feature_names)})")

    # ==========================================================
    # 1. RISK LEVEL CLASSIFIER (XGBoost vs Baselines)
    # ==========================================================
    print("\n[+] Training Risk Level Classifiers (Low, Medium, High, Critical)...")

    # XGBoost Classifier
    xgb_clf = XGBClassifier(
        n_estimators=180,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=42,
        eval_metric="mlogloss"
    )
    xgb_clf.fit(X_train, y_clf_train)
    y_clf_pred_xgb = xgb_clf.predict(X_test)

    # Random Forest Baseline
    rf_clf = RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42)
    rf_clf.fit(X_train, y_clf_train)
    y_clf_pred_rf = rf_clf.predict(X_test)

    # Logistic Regression Baseline
    lr_clf = LogisticRegression(max_iter=1000, random_state=42)
    lr_clf.fit(X_train, y_clf_train)
    y_clf_pred_lr = lr_clf.predict(X_test)

    clf_metrics = {
        "XGBoost": {
            "accuracy": float(accuracy_score(y_clf_test, y_clf_pred_xgb)),
            "precision_macro": float(precision_score(y_clf_test, y_clf_pred_xgb, average="macro")),
            "recall_macro": float(recall_score(y_clf_test, y_clf_pred_xgb, average="macro")),
            "f1_macro": float(f1_score(y_clf_test, y_clf_pred_xgb, average="macro")),
            "f1_weighted": float(f1_score(y_clf_test, y_clf_pred_xgb, average="weighted")),
            "confusion_matrix": confusion_matrix(y_clf_test, y_clf_pred_xgb).tolist(),
        },
        "RandomForest": {
            "accuracy": float(accuracy_score(y_clf_test, y_clf_pred_rf)),
            "precision_macro": float(precision_score(y_clf_test, y_clf_pred_rf, average="macro")),
            "recall_macro": float(recall_score(y_clf_test, y_clf_pred_rf, average="macro")),
            "f1_macro": float(f1_score(y_clf_test, y_clf_pred_rf, average="macro")),
            "f1_weighted": float(f1_score(y_clf_test, y_clf_pred_rf, average="weighted")),
        },
        "LogisticRegression": {
            "accuracy": float(accuracy_score(y_clf_test, y_clf_pred_lr)),
            "precision_macro": float(precision_score(y_clf_test, y_clf_pred_lr, average="macro")),
            "recall_macro": float(recall_score(y_clf_test, y_clf_pred_lr, average="macro")),
            "f1_macro": float(f1_score(y_clf_test, y_clf_pred_lr, average="macro")),
            "f1_weighted": float(f1_score(y_clf_test, y_clf_pred_lr, average="weighted")),
        }
    }

    print(f"    --> XGBoost Classifier Accuracy: {clf_metrics['XGBoost']['accuracy']:.4f} | F1-Macro: {clf_metrics['XGBoost']['f1_macro']:.4f}")
    print(f"    --> Random Forest Accuracy:      {clf_metrics['RandomForest']['accuracy']:.4f} | F1-Macro: {clf_metrics['RandomForest']['f1_macro']:.4f}")
    print(f"    --> Logistic Regression Accuracy:{clf_metrics['LogisticRegression']['accuracy']:.4f} | F1-Macro: {clf_metrics['LogisticRegression']['f1_macro']:.4f}")

    # ==========================================================
    # 2. CONTINUOUS RISK SCORE REGRESSOR (XGBoost vs Baselines)
    # ==========================================================
    print("\n[+] Training Continuous Risk Score Regressors (0 to 100)...")

    # XGBoost Regressor
    xgb_reg = XGBRegressor(
        n_estimators=220,
        max_depth=5,
        learning_rate=0.07,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=42
    )
    xgb_reg.fit(X_train, y_reg_train)
    y_reg_pred_xgb = xgb_reg.predict(X_test)

    # Random Forest Regressor
    rf_reg = RandomForestRegressor(n_estimators=150, max_depth=8, random_state=42)
    rf_reg.fit(X_train, y_reg_train)
    y_reg_pred_rf = rf_reg.predict(X_test)

    # Ridge Regression Baseline
    ridge_reg = Ridge(alpha=1.0)
    ridge_reg.fit(X_train, y_reg_train)
    y_reg_pred_ridge = ridge_reg.predict(X_test)

    reg_metrics = {
        "XGBoost": {
            "mae": float(mean_absolute_error(y_reg_test, y_reg_pred_xgb)),
            "rmse": float(np.sqrt(mean_squared_error(y_reg_test, y_reg_pred_xgb))),
            "r2": float(r2_score(y_reg_test, y_reg_pred_xgb))
        },
        "RandomForest": {
            "mae": float(mean_absolute_error(y_reg_test, y_reg_pred_rf)),
            "rmse": float(np.sqrt(mean_squared_error(y_reg_test, y_reg_pred_rf))),
            "r2": float(r2_score(y_reg_test, y_reg_pred_rf))
        },
        "Ridge": {
            "mae": float(mean_absolute_error(y_reg_test, y_reg_pred_ridge)),
            "rmse": float(np.sqrt(mean_squared_error(y_reg_test, y_reg_pred_ridge))),
            "r2": float(r2_score(y_reg_test, y_reg_pred_ridge))
        }
    }

    print(f"    --> XGBoost Regressor R2: {reg_metrics['XGBoost']['r2']:.4f} | MAE: {reg_metrics['XGBoost']['mae']:.2f} | RMSE: {reg_metrics['XGBoost']['rmse']:.2f}")
    print(f"    --> Random Forest R2:     {reg_metrics['RandomForest']['r2']:.4f} | MAE: {reg_metrics['RandomForest']['mae']:.2f} | RMSE: {reg_metrics['RandomForest']['rmse']:.2f}")
    print(f"    --> Ridge Regression R2: {reg_metrics['Ridge']['r2']:.4f} | MAE: {reg_metrics['Ridge']['mae']:.2f} | RMSE: {reg_metrics['Ridge']['rmse']:.2f}")

    # ==========================================================
    # 3. FEATURE IMPORTANCE ANALYSIS
    # ==========================================================
    raw_importances = xgb_reg.feature_importances_
    sorted_idx = np.argsort(raw_importances)[::-1]
    feature_importances = [
        {"feature": feature_names[i], "importance": float(raw_importances[i])}
        for i in sorted_idx
    ]

    print("\n[+] Top 8 Most Critical Cyber Risk Predictors (XGBoost):")
    for item in feature_importances[:8]:
        print(f"    - {item['feature']:<30}: {item['importance']*100:.2f}%")

    # ==========================================================
    # 4. SAVE MODELS & METRIC ARTIFACTS
    # ==========================================================
    print(f"\n[*] Saving trained models and preprocessor to: {models_dir}")
    joblib.dump(xgb_clf, os.path.join(models_dir, "xgb_classifier.joblib"))
    joblib.dump(xgb_reg, os.path.join(models_dir, "xgb_regressor.joblib"))
    joblib.dump(data["preprocessor"], os.path.join(models_dir, "preprocessor.joblib"))

    metadata = {
        "model_version": "1.0.0",
        "trained_at": datetime.now().isoformat(),
        "algorithm": "XGBoost (Classifier & Regressor)",
        "features": feature_names,
        "raw_features": data["raw_features"],
        "class_mapping": RISK_LEVEL_REV_MAP,
        "sample_counts": {
            "train": int(X_train.shape[0]),
            "test": int(X_test.shape[0])
        }
    }

    with open(os.path.join(models_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    all_metrics = {
        "classification": clf_metrics,
        "regression": reg_metrics,
        "top_features": feature_importances,
        "confusion_matrix_labels": ["Low", "Medium", "High", "Critical"]
    }

    with open(os.path.join(models_dir, "model_metrics.json"), "w") as f:
        json.dump(all_metrics, f, indent=2)

    print("[+] All models, transformers, and evaluation metrics successfully saved!")
    return all_metrics

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_file = os.path.join(base_dir, "data", "historical_cyber_risk_data.csv")
    models_path = os.path.join(base_dir, "models")
    train_and_evaluate(data_file, models_path)

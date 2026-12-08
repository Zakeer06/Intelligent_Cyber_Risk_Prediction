"""
Intelligent Cyber Risk Prediction System
Unified Orchestration & Execution CLI
"""

import os
import sys
import argparse
import subprocess

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
API_DIR = os.path.join(PROJECT_ROOT, "api")
DASHBOARD_DIR = os.path.join(PROJECT_ROOT, "dashboard")

def run_generate_data(samples: int = 10000):
    print("=" * 65)
    print(f"[*] STEP 1: Generating {samples} Synthetic Cyber Telemetry Records...")
    print("=" * 65)
    script = os.path.join(DATA_DIR, "generate_dataset.py")
    subprocess.check_call([sys.executable, script, "--samples", str(samples)])

def run_train():
    print("=" * 65)
    print("[*] STEP 2: Training XGBoost Ensemble & Model Benchmarking...")
    print("=" * 65)
    data_csv = os.path.join(DATA_DIR, "historical_cyber_risk_data.csv")
    if not os.path.exists(data_csv):
        run_generate_data()
    script = os.path.join(SRC_DIR, "train.py")
    subprocess.check_call([sys.executable, script])

def run_tests():
    print("=" * 65)
    print("[*] STEP 3: Running Pipeline Test Suite...")
    print("=" * 65)
    script = os.path.join(PROJECT_ROOT, "tests", "test_pipeline.py")
    subprocess.check_call([sys.executable, "-m", "unittest", script])

def run_api(host: str = "127.0.0.1", port: int = 8000):
    print("=" * 65)
    print(f"[*] STEP 4: Starting FastAPI Server at http://{host}:{port}...")
    print(f"[*] Interactive Swagger API Docs: http://{host}:{port}/docs")
    print("=" * 65)
    subprocess.call([
        sys.executable, "-m", "uvicorn", "main:app",
        "--app-dir", API_DIR,
        "--host", host,
        "--port", str(port),
        "--reload"
    ])

def run_dashboard(port: int = 8501):
    print("=" * 65)
    print(f"[*] STEP 5: Launching Streamlit SOC Dashboard at http://localhost:{port}...")
    print("=" * 65)
    script = os.path.join(DASHBOARD_DIR, "app.py")
    subprocess.call([
        sys.executable, "-m", "streamlit", "run", script,
        "--server.port", str(port)
    ])

def main():
    parser = argparse.ArgumentParser(description="Intelligent Cyber Risk Prediction System CLI")
    parser.add_argument("--generate-data", action="store_true", help="Generate synthetic cyber risk dataset")
    parser.add_argument("--samples", type=int, default=10000, help="Number of records to generate")
    parser.add_argument("--train", action="store_true", help="Train XGBoost models and evaluate metrics")
    parser.add_argument("--test", action="store_true", help="Run automated test suite")
    parser.add_argument("--api", action="store_true", help="Launch FastAPI server")
    parser.add_argument("--dashboard", action="store_true", help="Launch Streamlit SOC dashboard")
    parser.add_argument("--setup-all", action="store_true", help="Run data generation, model training, and tests")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="API Host")
    parser.add_argument("--port", type=int, default=8000, help="API Port")

    args = parser.parse_args()

    if args.generate_data:
        run_generate_data(args.samples)
    elif args.train:
        run_train()
    elif args.test:
        run_tests()
    elif args.api:
        run_api(args.host, args.port)
    elif args.dashboard:
        run_dashboard()
    elif args.setup_all:
        run_generate_data(args.samples)
        run_train()
        run_tests()
        print("\n" + "=" * 65)
        print("[+] SUCCESS! All data, models, and tests completed successfully.")
        print("[+] To start FastAPI:          python run_system.py --api")
        print("[+] To start Streamlit SOC UI: python run_system.py --dashboard")
        print("=" * 65)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()

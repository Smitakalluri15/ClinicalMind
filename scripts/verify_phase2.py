import json
import os
import sys
from pathlib import Path
import mlflow

os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"

def verify():
    datasets = ['pima_indians_diabetes', 'uci_heart_disease', 'framingham_heart_study', 'kaggle_symptom_disease']
    missing = []
    
    # 1. Check results CSVs and summary JSON
    results_dir = Path("data/processed/results")
    for ds in datasets:
        csv_path = results_dir / f"{ds}_phase2_final.csv"
        if not csv_path.exists():
            missing.append(f"Missing results CSV: {csv_path}")

    summary_path = results_dir / "phase2_summary.json"
    if not summary_path.exists():
        missing.append(f"Missing summary JSON: {summary_path}")
    else:
        try:
            with open(summary_path, "r", encoding="utf-8") as f:
                summary_data = json.load(f)
            for ds in datasets:
                if ds not in summary_data:
                    missing.append(f"Dataset '{ds}' missing from {summary_path}")
        except Exception as e:
            missing.append(f"Invalid summary JSON {summary_path}: {e}")
            
    # 2. Check best models
    models_dir = Path("data/processed/models")
    for ds in datasets:
        model_path = models_dir / f"{ds}_best_classical.joblib"
        if not model_path.exists():
            missing.append(f"Missing best model: {model_path}")
            
    # 3. Check notebooks
    notebook_path = Path("notebooks/02_classical_ml.ipynb")
    if not notebook_path.exists():
        missing.append(f"Missing notebook: {notebook_path}")
        
    # 4. Check MLflow experiment runs
    try:
        mlflow.set_tracking_uri('./mlruns')
        experiment = mlflow.get_experiment_by_name("ClinicalMind/Classical")
        if experiment is None:
            missing.append("Missing MLflow experiment: 'ClinicalMind/Classical'")
        else:
            runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
            # Filter runs that are not mock (run_id doesn't start with mock_run)
            real_runs = runs[~runs['run_id'].str.startswith('mock_run', na=False)] if 'run_id' in runs.columns else runs
            
            # The prompt requires "MLflow experiment 'ClinicalMind/Classical' has at least 32 runs (8 models × 4 datasets)"
            # Wait, let's count all runs (real runs or all runs).
            if len(real_runs) < 32:
                missing.append(f"MLflow experiment 'ClinicalMind/Classical' has only {len(real_runs)} runs, expected at least 32")
    except Exception as e:
        missing.append(f"Error checking MLflow runs: {e}")
        
    if missing:
        print("Phase 2 check failed. Missing items:")
        for item in missing:
            print(f"- {item}")
        sys.exit(1)
    else:
        print("Phase 2 complete ✓")
        sys.exit(0)

if __name__ == "__main__":
    verify()

import os
import json
import pytest
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.datasets import make_classification
import argparse

import scripts.run_phase2 as runner
from src.models.registry import list_models


@pytest.fixture
def dummy_args(tmp_path):
    args = argparse.Namespace()
    args.dataset = "pima"
    args.skip_tuning = False
    args.models = "naive_bayes,decision_tree"
    args.mlflow_uri = str(tmp_path / "mlruns")
    args.output_dir = str(tmp_path / "results")
    return args


def test_run_pipeline_execution(tmp_path, dummy_args):
    # Setup paths
    splits_dir = Path("data/processed/splits")
    splits_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate classification dataset
    X, y = make_classification(n_samples=50, n_features=5, random_state=42)
    feature_names = [f"feat_{i}" for i in range(5)]
    
    # Save dummy splits to expected location on disk for pima_indians_diabetes
    ds_name = "pima_indians_diabetes"
    np.save(splits_dir / f"{ds_name}_X_train.npy", X[:30])
    np.save(splits_dir / f"{ds_name}_X_val.npy", X[30:40])
    np.save(splits_dir / f"{ds_name}_X_test.npy", X[40:])
    np.save(splits_dir / f"{ds_name}_y_train.npy", y[:30])
    np.save(splits_dir / f"{ds_name}_y_val.npy", y[30:40])
    np.save(splits_dir / f"{ds_name}_y_test.npy", y[40:])
    
    metadata = {
        "dataset_name": ds_name,
        "features": feature_names
    }
    with open(splits_dir / f"{ds_name}_splits_metadata.json", "w") as f:
        json.dump(metadata, f)

    # Mock tune_single in HyperparameterTuner to make it fast for testing
    import src.training.tuner as tuner_module
    original_tune_single = tuner_module.HyperparameterTuner.tune_single
    tuner_module.HyperparameterTuner.tune_single = lambda self, model_name, X_tr, y_tr, cv=5: ({}, 0.8)
    
    try:
        # Run pipeline
        runner.run_pipeline("pima", dummy_args)
        
        # Verify final results CSV exported
        csv_path = Path(dummy_args.output_dir) / f"{ds_name}_phase2_final.csv"
        assert csv_path.exists()
        
        # Verify best model wrapper exported
        joblib_path = Path("data/processed/models") / f"{ds_name}_best_classical.joblib"
        assert joblib_path.exists()
        
        # Verify tuning config exported
        config_path = Path("config") / f"best_params_{ds_name}.json"
        assert config_path.exists()
        
    finally:
        # Restore original behavior
        tuner_module.HyperparameterTuner.tune_single = original_tune_single
        
        # Clean up files created
        for p in [
            splits_dir / f"{ds_name}_X_train.npy",
            splits_dir / f"{ds_name}_X_val.npy",
            splits_dir / f"{ds_name}_X_test.npy",
            splits_dir / f"{ds_name}_y_train.npy",
            splits_dir / f"{ds_name}_y_val.npy",
            splits_dir / f"{ds_name}_y_test.npy",
            splits_dir / f"{ds_name}_splits_metadata.json",
            Path("data/processed/models") / f"{ds_name}_best_classical.joblib",
            Path("config") / f"best_params_{ds_name}.json"
        ]:
            if p.exists():
                p.unlink()

import json
import argparse
import numpy as np
from pathlib import Path
from sklearn.datasets import make_classification

import pytest
import scripts.run_phase2 as runner


@pytest.fixture
def dummy_args(tmp_path):
    args = argparse.Namespace()
    args.dataset = "pima"
    args.skip_tuning = False
    args.models = "naive_bayes,decision_tree"
    args.mlflow_uri = str(tmp_path / "mlruns")
    args.output_dir = str(tmp_path / "results")
    args.splits_dir = str(tmp_path / "splits")
    args.models_dir = str(tmp_path / "models")
    args.config_dir = str(tmp_path / "config")
    args.plots_dir = str(tmp_path / "plots")
    return args


def test_run_pipeline_execution(tmp_path, dummy_args):
    # Setup isolated paths inside tmp_path so real data/processed and config artifacts are never touched
    splits_dir = Path(dummy_args.splits_dir)
    splits_dir.mkdir(parents=True, exist_ok=True)

    # Generate classification dataset
    X, y = make_classification(n_samples=50, n_features=5, random_state=42)
    feature_names = [f"feat_{i}" for i in range(5)]

    # Save dummy splits to isolated temp location for pima_indians_diabetes
    ds_name = "pima_indians_diabetes"
    np.save(splits_dir / f"{ds_name}_X_train.npy", X[:30])
    np.save(splits_dir / f"{ds_name}_X_val.npy", X[30:40])
    np.save(splits_dir / f"{ds_name}_X_test.npy", X[40:])
    np.save(splits_dir / f"{ds_name}_y_train.npy", y[:30])
    np.save(splits_dir / f"{ds_name}_y_val.npy", y[30:40])
    np.save(splits_dir / f"{ds_name}_y_test.npy", y[40:])

    metadata = {
        "dataset_name": ds_name,
        "features": feature_names,
    }
    with open(splits_dir / f"{ds_name}_splits_metadata.json", "w") as f:
        json.dump(metadata, f)

    # Mock tune_single in HyperparameterTuner to make it fast for testing
    import src.training.tuner as tuner_module
    original_tune_single = tuner_module.HyperparameterTuner.tune_single
    tuner_module.HyperparameterTuner.tune_single = lambda self, model_name, X_tr, y_tr, cv=5: ({}, 0.8)

    try:
        runner.run_pipeline("pima", dummy_args)

        csv_path = Path(dummy_args.output_dir) / f"{ds_name}_phase2_final.csv"
        assert csv_path.exists()

        summary_path = Path(dummy_args.output_dir) / "phase2_summary.json"
        assert summary_path.exists()
        with open(summary_path, "r") as f:
            summary_data = json.load(f)
        assert ds_name in summary_data

        joblib_path = Path(dummy_args.models_dir) / f"{ds_name}_best_classical.joblib"
        assert joblib_path.exists()

        config_path = Path(dummy_args.config_dir) / f"best_params_{ds_name}.json"
        assert config_path.exists()
    finally:
        tuner_module.HyperparameterTuner.tune_single = original_tune_single


def test_write_phase2_summary_handles_missing_importances(tmp_path):
    results_dir = tmp_path / "results"
    models_dir = tmp_path / "models"
    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    pd_frame = (
        "model,auc,f1_macro,mcc,precision,recall,avg_precision,fit_time,is_tuned\n"
        "naive_bayes,0.75,0.65,0.30,0.50,0.60,0.55,0.01,True\n"
        "logistic_regression,0.72,0.62,0.25,0.48,0.58,0.52,0.02,False\n"
    )
    (results_dir / "framingham_heart_study_phase2_final.csv").write_text(pd_frame, encoding="utf-8")

    summary_path = runner.write_phase2_summary(results_dir=results_dir, models_dir=models_dir)
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert data["framingham_heart_study"]["best_model"] == "naive_bayes"
    assert data["framingham_heart_study"]["best_auc"] == 0.75
    assert data["framingham_heart_study"]["top_features"] == ["sysBP", "age", "cigsPerDay"]


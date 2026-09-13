import os
import json
import pytest
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.datasets import make_classification
import mlflow

from src.training.trainer import ClassicalTrainer, load_dataset_splits, run_all_datasets
from src.models.registry import list_models


@pytest.fixture
def dummy_splits():
    # Generate binary dataset splits
    X, y = make_classification(n_samples=60, n_features=5, random_state=42)
    feature_names = [f"feat_{i}" for i in range(5)]
    X_df = pd.DataFrame(X, columns=feature_names)
    y_series = pd.Series(y, name="target")

    # Split: Train (40), Val (10), Test (10)
    X_train, y_train = X_df.iloc[:40], y_series.iloc[:40]
    X_val, y_val = X_df.iloc[40:50], y_series.iloc[40:50]
    X_test, y_test = X_df.iloc[50:], y_series.iloc[50:]

    return X_train, y_train, X_val, y_val, X_test, y_test


def test_trainer_init(dummy_splits):
    X_train, y_train, X_val, y_val, X_test, y_test = dummy_splits
    trainer = ClassicalTrainer(
        dataset_name="dummy_ds",
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        mlflow_experiment_name="Test/ClinicalMind"
    )
    
    assert trainer.dataset_name == "dummy_ds"
    assert trainer.results == {}
    assert trainer.results_df is None
    
    # MLflow experiment should be created/set
    exp = mlflow.get_experiment_by_name("Test/ClinicalMind")
    assert exp is not None


def test_trainer_fit_single(dummy_splits):
    X_train, y_train, X_val, y_val, X_test, y_test = dummy_splits
    trainer = ClassicalTrainer(
        dataset_name="dummy_ds",
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        mlflow_experiment_name="Test/ClinicalMind"
    )
    
    # Fit logistic regression
    res = trainer.fit_single("logistic_regression", log_to_mlflow=True)
    
    assert res["model_name"] == "logistic_regression"
    assert "auc" in res["val_metrics"]
    assert res["fit_time"] > 0
    
    # Result stored in trainer.results
    assert "logistic_regression" in trainer.results
    assert "val_metrics" in trainer.results["logistic_regression"]
    assert "test_metrics" in trainer.results["logistic_regression"]
    assert "fit_time" in trainer.results["logistic_regression"]


def test_trainer_cross_validate_single(dummy_splits):
    X_train, y_train, X_val, y_val, X_test, y_test = dummy_splits
    trainer = ClassicalTrainer(
        dataset_name="dummy_ds",
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        mlflow_experiment_name="Test/ClinicalMind"
    )
    
    # Test CV with 3 folds for speed
    cv_res = trainer.cross_validate_single("decision_tree", cv=3)
    
    assert "cv_mean_auc" in cv_res
    assert "cv_std_auc" in cv_res
    assert "cv_mean_f1_macro" in cv_res
    assert "cv_std_f1_macro" in cv_res
    
    assert "decision_tree" in trainer.results
    assert "cv_metrics" in trainer.results["decision_tree"]


def test_trainer_fit_all(dummy_splits):
    X_train, y_train, X_val, y_val, X_test, y_test = dummy_splits
    trainer = ClassicalTrainer(
        dataset_name="dummy_ds",
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        mlflow_experiment_name="Test/ClinicalMind"
    )
    
    # Mock list_models to return a subset to keep test runs fast
    import src.training.trainer as tr_module
    original_list_models = tr_module.list_models
    tr_module.list_models = lambda: ["logistic_regression", "decision_tree"]
    
    try:
        results_df = trainer.fit_all(run_cv=True)
        
        assert isinstance(results_df, pd.DataFrame)
        assert len(results_df) == 2
        assert "model" in results_df.columns
        assert "val_auc" in results_df.columns
        assert "cv_mean_auc" in results_df.columns
        
        csv_path = Path("data/processed/results/dummy_ds_classical_results.csv")
        assert csv_path.exists()
        
        if csv_path.exists():
            csv_path.unlink()
    finally:
        tr_module.list_models = original_list_models


def test_run_all_datasets_pipeline(tmp_path, dummy_splits):
    splits_dir = tmp_path / "splits"
    splits_dir.mkdir()
    
    X_train, y_train, X_val, y_val, X_test, y_test = dummy_splits
    features = list(X_train.columns)
    
    datasets = ["uci_heart_disease", "pima_indians_diabetes", "framingham_heart_study", "kaggle_symptom_disease"]
    
    for name in datasets:
        np.save(splits_dir / f"{name}_X_train.npy", X_train.to_numpy())
        np.save(splits_dir / f"{name}_X_val.npy", X_val.to_numpy())
        np.save(splits_dir / f"{name}_X_test.npy", X_test.to_numpy())
        np.save(splits_dir / f"{name}_y_train.npy", y_train.to_numpy())
        np.save(splits_dir / f"{name}_y_val.npy", y_val.to_numpy())
        np.save(splits_dir / f"{name}_y_test.npy", y_test.to_numpy())
        
        metadata = {
            "dataset_name": name,
            "features": features
        }
        with open(splits_dir / f"{name}_splits_metadata.json", "w") as f:
            json.dump(metadata, f)
            
    import src.training.trainer as tr_module
    original_list_models = tr_module.list_models
    tr_module.list_models = lambda: ["naive_bayes", "decision_tree"]
    
    try:
        results_map = run_all_datasets(str(tmp_path))
        
        assert len(results_map) == 4
        for name in datasets:
            assert name in results_map
            assert isinstance(results_map[name], pd.DataFrame)
            assert len(results_map[name]) == 2
            
            csv_path = Path(f"data/processed/results/{name}_classical_results.csv")
            if csv_path.exists():
                csv_path.unlink()
    finally:
        tr_module.list_models = original_list_models

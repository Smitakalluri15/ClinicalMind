import os
import json
import pytest
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.datasets import make_classification
import mlflow

from src.training.tuner import HyperparameterTuner, HYPERPARAMETER_GRIDS


@pytest.fixture
def dummy_data():
    X, y = make_classification(n_samples=50, n_features=5, random_state=42)
    feature_names = [f"feat_{i}" for i in range(5)]
    X_df = pd.DataFrame(X, columns=feature_names)
    y_series = pd.Series(y, name="target")
    return X_df, y_series


def test_tuner_init():
    tuner = HyperparameterTuner(mlflow_experiment_name="Test/Tuning")
    assert tuner.experiment_name == "Test/Tuning"
    
    exp = mlflow.get_experiment_by_name("Test/Tuning")
    assert exp is not None


def test_tune_single_grid(dummy_data):
    X, y = dummy_data
    tuner = HyperparameterTuner(mlflow_experiment_name="Test/Tuning")
    
    # Test tune_single with a fast grid Search model: naive_bayes
    best_params, best_score = tuner.tune_single(
        "naive_bayes", X, y, cv=3, n_jobs=1
    )
    
    assert isinstance(best_params, dict)
    assert "var_smoothing" in best_params
    assert isinstance(best_score, float)
    assert 0.0 <= best_score <= 1.0


def test_tune_single_random(dummy_data):
    X, y = dummy_data
    tuner = HyperparameterTuner(mlflow_experiment_name="Test/Tuning")
    
    # Test tune_single with a RandomizedSearch model: svm (mocking n_iter=2 for speed)
    import src.training.tuner as tuner_module
    
    # We temporarily monkeypatch RandomizedSearchCV to run with n_iter=2 inside tune_single
    original_randomized_search = tuner_module.RandomizedSearchCV
    
    def mock_randomized_search(*args, **kwargs):
        kwargs["n_iter"] = 2
        return original_randomized_search(*args, **kwargs)
        
    tuner_module.RandomizedSearchCV = mock_randomized_search
    
    try:
        best_params, best_score = tuner.tune_single(
            "svm", X, y, cv=3, n_jobs=1
        )
        assert isinstance(best_params, dict)
        assert "C" in best_params
        assert "gamma" in best_params
        assert "kernel" in best_params
        assert isinstance(best_score, float)
    finally:
        tuner_module.RandomizedSearchCV = original_randomized_search


def test_tune_all_and_retrieve(dummy_data, tmp_path):
    X, y = dummy_data
    tuner = HyperparameterTuner(mlflow_experiment_name="Test/Tuning")
    
    # Mock HYPERPARAMETER_GRIDS to only tune one fast model to speed up test execution
    import src.training.tuner as tuner_module
    original_grids = tuner_module.HYPERPARAMETER_GRIDS
    tuner_module.HYPERPARAMETER_GRIDS = {"naive_bayes": original_grids["naive_bayes"]}
    
    # Temporarily redirect config path write to check outputs
    # We can write to config/, test it, and then clean it up.
    try:
        best_params_map = tuner.tune_all(X, y, dataset_name="test_dataset_dummy")
        
        assert "naive_bayes" in best_params_map
        assert "var_smoothing" in best_params_map["naive_bayes"]
        
        # Verify JSON config exists
        config_path = Path("config") / "best_params_test_dataset_dummy.json"
        assert config_path.exists()
        
        # Verify get_best_params returns the written config parameters
        retrieved_params = tuner.get_best_params("naive_bayes", "test_dataset_dummy")
        assert retrieved_params == best_params_map["naive_bayes"]
        
        # Clean up config file
        if config_path.exists():
            config_path.unlink()
            
    finally:
        tuner_module.HYPERPARAMETER_GRIDS = original_grids


def test_get_best_params_defaults():
    tuner = HyperparameterTuner(mlflow_experiment_name="Test/Tuning")
    # Returns empty dict if no config file is present
    retrieved_params = tuner.get_best_params("knn", "nonexistent_dataset_random")
    assert retrieved_params == {}

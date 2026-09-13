import os
import shutil
import pytest
import numpy as np
import pandas as pd
import optuna

from src.training.optuna_tuner import OptunaTuner


@pytest.fixture
def mock_dataset_splits():
    np.random.seed(42)
    X_train = pd.DataFrame(np.random.randn(30, 4), columns=[f"f_{i}" for i in range(4)])
    X_val = pd.DataFrame(np.random.randn(10, 4), columns=[f"f_{i}" for i in range(4)])
    y_train = np.random.choice([0, 1], size=30)
    y_val = np.random.choice([0, 1], size=10)
    
    y_train[0], y_train[1] = 0, 1
    y_val[0], y_val[1] = 0, 1
    
    return X_train, y_train, X_val, y_val


def test_optuna_tuner_xgboost(mock_dataset_splits, tmp_path):
    X_train, y_train, X_val, y_val = mock_dataset_splits
    
    db_file = tmp_path / "clinicalmind.db"
    storage_path = f"sqlite:///{db_file}"
    
    tuner = OptunaTuner(
        dataset_name="test_pima",
        storage_path=storage_path
    )
    
    study = tuner.run_study(
        model_name="xgboost",
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        n_trials=2
    )
    
    assert isinstance(study, optuna.Study)
    assert len(study.trials) == 2
    
    # Retrieve best parameters
    best_params = OptunaTuner.get_best_params(
        model_name="xgboost",
        dataset_name="test_pima",
        storage_path=storage_path
    )
    assert isinstance(best_params, dict)
    assert "n_estimators" in best_params
    
    # Generate plots
    plot_dir = tmp_path / "plots"
    OptunaTuner.generate_optuna_plots(
        study=study,
        dataset_name="test_pima",
        model_name="xgboost",
        output_dir=str(plot_dir)
    )
    
    # Optimization history, importances, and parallel coordinates plots should be saved
    # Note: Importances plot might fail if fewer than 2 parameters or trials are completed,
    # but other plots (like history) will be created. Let's assert at least one plot file.
    history_file = plot_dir / "test_pima_xgboost_optuna_history.png"
    assert history_file.exists()


def test_optuna_tuner_lightgbm(mock_dataset_splits, tmp_path):
    X_train, y_train, X_val, y_val = mock_dataset_splits
    db_file = tmp_path / "clinicalmind_lgb.db"
    storage_path = f"sqlite:///{db_file}"
    
    tuner = OptunaTuner(
        dataset_name="test_uci",
        storage_path=storage_path
    )
    
    study = tuner.run_study(
        model_name="lightgbm",
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        n_trials=2
    )
    
    assert isinstance(study, optuna.Study)
    assert len(study.trials) == 2
    
    best_params = OptunaTuner.get_best_params(
        model_name="lightgbm",
        dataset_name="test_uci",
        storage_path=storage_path
    )
    assert isinstance(best_params, dict)
    assert "num_leaves" in best_params


def test_optuna_tuner_mlp(mock_dataset_splits, tmp_path):
    X_train, y_train, X_val, y_val = mock_dataset_splits
    db_file = tmp_path / "clinicalmind_mlp.db"
    storage_path = f"sqlite:///{db_file}"
    
    tuner = OptunaTuner(
        dataset_name="test_mlp_ds",
        storage_path=storage_path
    )
    
    study = tuner.run_study(
        model_name="mlp",
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        n_trials=2
    )
    
    assert isinstance(study, optuna.Study)
    assert len(study.trials) == 2
    
    best_params = OptunaTuner.get_best_params(
        model_name="mlp",
        dataset_name="test_mlp_ds",
        storage_path=storage_path
    )
    assert isinstance(best_params, dict)
    assert "preset_idx" in best_params

import os
import json
import pytest
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path

from src.training.oof_generator import OOFGenerator
from src.models.classical import ClinicalRandomForest, ClinicalXGBoost
from src.models.tabnet_model import ClinicalTabNet
from src.models.lstm_model import ClinicalLSTM


def test_oof_generator_classical_binary(tmp_path):
    # Setup mock binary tabular dataset (20 samples, 5 features)
    np.random.seed(42)
    X = pd.DataFrame(np.random.randn(20, 5), columns=[f"feat_{i}" for i in range(5)])
    y = np.random.choice([0, 1], size=20)
    
    # Ensure both classes are present to prevent StratifiedKFold or metrics error
    y[0] = 0
    y[1] = 1
    
    # Level-0 model setup
    level0_models = {
        "RandomForest": (ClinicalRandomForest, {"n_estimators": 5}),
        "XGBoost": (ClinicalXGBoost, {"n_estimators": 5, "n_jobs": 1})
    }
    
    X_test = pd.DataFrame(np.random.randn(5, 5), columns=[f"feat_{i}" for i in range(5)])
    y_test = np.random.choice([0, 1], size=5)
    
    generator = OOFGenerator("test_binary", X, y, n_splits=3, random_state=42)
    results = generator.generate_all_oof(level0_models, X_test, y_test)
    
    assert "oof_train" in results
    assert "test_preds" in results
    assert "oof_auc_per_model" in results
    assert "fitted_models" in results
    
    # Output shapes
    assert results["oof_train"].shape == (20, 2)
    assert results["test_preds"].shape == (5, 2)
    assert "RandomForest" in results["oof_train"].columns
    assert "XGBoost" in results["oof_train"].columns
    
    # Verify file exports
    assert os.path.exists("data/processed/ensemble/test_binary_oof_train.csv")
    assert os.path.exists("data/processed/ensemble/test_binary_test_preds.csv")
    assert os.path.exists("data/processed/ensemble/test_binary_oof_auc_report.json")
    
    # Read output and check
    oof_df = pd.read_csv("data/processed/ensemble/test_binary_oof_train.csv")
    assert oof_df.shape == (20, 2)


def test_oof_generator_tabnet(tmp_path):
    np.random.seed(42)
    X = pd.DataFrame(np.random.randn(30, 8), columns=[f"feat_{i}" for i in range(8)])
    y = np.random.choice([0, 1], size=30)
    y[0] = 0
    y[1] = 1
    
    level0_models = {
        "TabNet": (ClinicalTabNet, {"n_features": 8, "n_classes": 2, "task": "binary"})
    }
    
    X_test = pd.DataFrame(np.random.randn(6, 8), columns=[f"feat_{i}" for i in range(8)])
    y_test = np.random.choice([0, 1], size=6)
    
    generator = OOFGenerator("test_tabnet_ds", X, y, n_splits=3, random_state=42)
    results = generator.generate_all_oof(level0_models, X_test, y_test)
    
    assert "TabNet" in results["oof_train"].columns
    assert results["oof_train"].shape == (30, 1)
    assert results["test_preds"].shape == (6, 1)


def test_oof_generator_multiclass():
    # Setup mock multiclass tabular dataset (30 samples, 5 features, 3 classes)
    np.random.seed(42)
    X = pd.DataFrame(np.random.randn(30, 5), columns=[f"feat_{i}" for i in range(5)])
    y = np.random.choice([0, 1, 2], size=30)
    # Ensure all 3 classes are present
    y[0], y[1], y[2] = 0, 1, 2
    
    level0_models = {
        "XGBoost": (ClinicalXGBoost, {"n_estimators": 5, "n_jobs": 1})
    }
    
    X_test = pd.DataFrame(np.random.randn(8, 5), columns=[f"feat_{i}" for i in range(5)])
    y_test = np.random.choice([0, 1, 2], size=8)
    
    generator = OOFGenerator("test_multiclass", X, y, n_splits=3, random_state=42)
    results = generator.generate_all_oof(level0_models, X_test, y_test)
    
    assert results["oof_train"].shape == (30, 1)
    assert results["test_preds"].shape == (8, 1)
    
    # Since it is multiclass, the predictions should be saved as lists of 3 class probabilities
    sample_val = results["oof_train"]["XGBoost"].iloc[0]
    assert isinstance(sample_val, list)
    assert len(sample_val) == 3


def test_oof_generator_pytorch_lstm():
    # Setup mock sequence dataset: shape (20 samples, 48 timesteps, 6 vital features)
    np.random.seed(42)
    X_seq = np.random.randn(20, 48, 6)
    y = np.random.choice([0, 1], size=20)
    y[0] = 0
    y[1] = 1
    
    # PyTorch LSTM Level-0 setup
    level0_models = {
        "LSTM": (
            ClinicalLSTM,
            {
                "input_size": 6,
                "hidden_size": 16,
                "num_layers": 1,
                "dropout": 0.0,
                "bidirectional": False,
                "n_classes": 1
            }
        )
    }
    
    X_test_seq = np.random.randn(5, 48, 6)
    y_test = np.random.choice([0, 1], size=5)
    
    generator = OOFGenerator("test_lstm_ds", X_seq, y, n_splits=3, random_state=42)
    results = generator.generate_all_oof(level0_models, X_test_seq, y_test)
    
    assert "LSTM" in results["oof_train"].columns
    assert results["oof_train"].shape == (20, 1)
    assert results["test_preds"].shape == (5, 1)


def test_oof_quality_warning():
    # Setup extremely poor predictions to trigger quality warning
    X = pd.DataFrame(np.random.randn(20, 2), columns=["a", "b"])
    y = np.array([0, 1] * 10)
    
    # OOF predictions with negative correlation (AUC < 0.5)
    oof_train = pd.DataFrame({
        "BrokenModel": [1.0 if yi == 0 else 0.0 for yi in y]
    })
    
    generator = OOFGenerator("test_warning", X, y, n_splits=2, random_state=42)
    
    with pytest.warns(UserWarning, match="poor"):
        generator.validate_oof_quality(oof_train, y, {"BrokenModel": (None, {})})

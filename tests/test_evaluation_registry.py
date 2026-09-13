import os
import pytest
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path
import mlflow

from src.training.evaluator import ClinicalEvaluator, delong_roc_test
from src.training.model_registry import MLflowModelRegistry

def test_delong_roc_test():
    y_true = np.array([1, 1, 0, 0, 1, 0, 1, 0, 1, 0])
    # Model A is quite good
    y_pred_A = np.array([0.9, 0.8, 0.1, 0.2, 0.85, 0.15, 0.7, 0.3, 0.9, 0.05])
    # Model B is slightly worse
    y_pred_B = np.array([0.7, 0.6, 0.3, 0.4, 0.65, 0.35, 0.6, 0.5, 0.8, 0.2])
    
    p_value = delong_roc_test(y_true, y_pred_A, y_pred_B)
    assert isinstance(p_value, float)
    assert 0.0 <= p_value <= 1.0


def test_clinical_evaluator_plots(tmp_path):
    evaluator = ClinicalEvaluator()
    
    # 1. Test compare_all_models heatmap
    results = {
        "XGBoost": {"auc": 0.82, "f1_macro": 0.76, "mcc": 0.68, "precision": 0.77, "recall": 0.75},
        "TabNet": {"auc": 0.85, "f1_macro": 0.80, "mcc": 0.72, "precision": 0.81, "recall": 0.79}
    }
    heatmap_path = tmp_path / "heatmap.png"
    evaluator.compare_all_models(results, "test_dataset", str(heatmap_path))
    assert heatmap_path.exists()
    assert heatmap_path.stat().st_size > 0
    
    # 2. Test generate_roc_curves plotting
    roc_path = tmp_path / "roc.png"
    y_true = np.array([1, 0, 1, 0])
    X_test = np.zeros((4, 2))
    models_dict = {
        "Model_1": np.array([0.9, 0.1, 0.8, 0.2]),
        "Model_2": np.array([0.7, 0.3, 0.6, 0.4])
    }
    evaluator.generate_roc_curves(models_dict, X_test, y_true, "test_dataset", str(roc_path))
    assert roc_path.exists()
    assert roc_path.stat().st_size > 0
    
    # 3. Test generate_ablation_table
    df = evaluator.generate_ablation_table(
        results_dict=results,
        y_true=y_true,
        predictions_dict=models_dict
    )
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 4
    assert "AUC" in df.columns
    assert "Delta AUC" in df.columns


def test_mlflow_model_registry(tmp_path):
    # Set localized MLflow tracking URI to prevent workspace contamination
    mlflow.set_tracking_uri(str(tmp_path / "mlruns"))
    mlflow.set_experiment("Default")
    
    # Mock model
    class MockModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(10, 2)
        def forward(self, x):
            return self.linear(x)
            
    model = MockModel()
    metrics = {"val_auc": 0.88, "test_auc": 0.89}
    
    # Register model in MLflow
    model_version = MLflowModelRegistry.register_model(
        model_name="MockModel",
        model_obj=model,
        metrics=metrics,
        dataset_name="test_dataset"
    )
    
    assert model_version is not None
    assert model_version.name == "ClinicalMind_test_dataset_MockModel"
    
    # Retrieve best models registry mapping
    best_models = MLflowModelRegistry.get_best_models("test_dataset")
    assert "MockModel" in best_models
    
    # Load model using fallback loading chain
    loaded = MLflowModelRegistry.load_model(best_models["MockModel"])
    assert isinstance(loaded, nn.Module)

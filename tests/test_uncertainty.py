import os
import shutil
from pathlib import Path
import pytest
import numpy as np
import torch
import torch.nn as nn
from src.models.mlp import ClinicalMLP
from src.models.uncertainty import MCDropoutEstimator
from src.training.train_uncertainty import run_mc_dropout_analysis


class SimpleModelWithoutDropout(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(10, 2)
    def forward(self, x):
        return self.fc(x)


def test_mc_dropout_estimator_init():
    """Tests model instantiation and dropout verification checks."""
    model_with_dropout = ClinicalMLP(n_features=10, n_classes=2)
    
    # Initialization should pass
    estimator = MCDropoutEstimator(model=model_with_dropout, n_samples=10)
    assert estimator.n_samples == 10
    
    # Initialization should raise warning or work for models without dropout
    model_without_dropout = SimpleModelWithoutDropout()
    with pytest.warns(UserWarning):
        MCDropoutEstimator(model=model_without_dropout)


def test_mc_dropout_predict_binary(tmp_path):
    """Tests uncertainty metric computations for binary tasks."""
    model = ClinicalMLP(n_features=5, n_classes=1)
    estimator = MCDropoutEstimator(model=model, n_samples=5)
    
    X = torch.randn(20, 5)
    res = estimator.predict_with_uncertainty(X)
    
    assert "mean_prediction" in res
    assert "std_prediction" in res
    assert "predictive_entropy" in res
    assert "mutual_information" in res
    assert "confidence_interval_95" in res
    assert "predictions_all" in res
    
    # Check shape constraints
    assert res["mean_prediction"].shape == (20,)
    assert res["std_prediction"].shape == (20,)
    assert res["predictive_entropy"].shape == (20,)
    assert res["mutual_information"].shape == (20,)
    assert res["confidence_interval_95"].shape == (20, 2)
    assert res["predictions_all"].shape == (5, 20, 1)
    
    # Test level classifications
    levels = estimator.classify_uncertainty_level(res["std_prediction"])
    assert len(levels) == 20
    assert all(lvl in ["low", "medium", "high"] for lvl in levels)

    # Test plotting
    dist_path = tmp_path / "dist.png"
    calib_path = tmp_path / "calib.png"
    y_true = np.random.choice([0, 1], size=20)
    
    estimator.plot_uncertainty_distribution(res, "test_pima", str(dist_path), y_true=y_true)
    assert dist_path.exists()
    
    estimator.evaluate_uncertainty_calibration(res, y_true, str(calib_path))
    assert calib_path.exists()


def test_mc_dropout_predict_multiclass():
    """Tests uncertainty metric computations for multiclass tasks."""
    model = ClinicalMLP(n_features=5, n_classes=3)
    estimator = MCDropoutEstimator(model=model, n_samples=5)
    
    X = torch.randn(15, 5)
    res = estimator.predict_with_uncertainty(X)
    
    # Check shape constraints for multiclass
    assert res["mean_prediction"].shape == (15, 3)
    assert res["std_prediction"].shape == (15, 3)
    assert res["predictive_entropy"].shape == (15,)
    assert res["mutual_information"].shape == (15,)
    assert res["confidence_interval_95"].shape == (15, 3, 2)
    assert res["predictions_all"].shape == (5, 15, 3)


def test_mc_dropout_analysis_runner(tmp_path):
    """Tests the full run_mc_dropout_analysis workflow."""
    # Create test model checkpoints
    model = ClinicalMLP(n_features=4, n_classes=1)
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    checkpoint_path = models_dir / "test_mlp_best.pt"
    torch.save(model.state_dict(), checkpoint_path)
    
    # Create mock inputs
    X_test = np.random.randn(25, 4)
    y_test = np.random.choice([0, 1], size=25)
    
    # Override standard save directories inside test using patch
    plots_dir = Path("data/processed/plots")
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    res = run_mc_dropout_analysis("test_dataset", str(checkpoint_path), X_test, y_test)
    
    assert "mean_prediction" in res
    assert os.path.exists("data/processed/plots/test_dataset_uncertainty_distribution.png")
    assert os.path.exists("data/processed/plots/test_dataset_uncertainty_calibration.png")
    assert os.path.exists("data/processed/uncertainty/test_dataset_mc_dropout_results.npz")
    
    # Clean up created files
    if os.path.exists("data/processed/plots/test_dataset_uncertainty_distribution.png"):
        os.remove("data/processed/plots/test_dataset_uncertainty_distribution.png")
    if os.path.exists("data/processed/plots/test_dataset_uncertainty_calibration.png"):
        os.remove("data/processed/plots/test_dataset_uncertainty_calibration.png")
    if os.path.exists("data/processed/uncertainty/test_dataset_mc_dropout_results.npz"):
        os.remove("data/processed/uncertainty/test_dataset_mc_dropout_results.npz")

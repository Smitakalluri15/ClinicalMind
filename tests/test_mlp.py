import os
import pytest
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path

from src.models.mlp import ClinicalMLP
from src.training.train_mlp import train_mlp

def test_mlp_architecture_init_and_embeddings():
    # 1. Check dynamic structure creation for binary
    mlp_binary = ClinicalMLP(n_features=20, n_classes=1)
    
    # Assert layers exist
    assert hasattr(mlp_binary, "features")
    assert hasattr(mlp_binary, "output_layer")
    
    # Check shape of forward pass
    dummy_input = torch.randn(10, 20)
    logits = mlp_binary(dummy_input)
    assert logits.shape == (10, 1)

    # Check weights initialization (kaiming normal bias should be 0.0)
    for m in mlp_binary.modules():
        if isinstance(m, nn.Linear):
            assert (m.bias == 0.0).all()

    # Check embeddings extraction (last layer dimensions: 128)
    embeddings = mlp_binary.get_embeddings(dummy_input)
    assert embeddings.shape == (10, 128)
    
    # 2. Check structure creation for multiclass
    mlp_multiclass = ClinicalMLP(n_features=20, n_classes=41)
    logits_mc = mlp_multiclass(dummy_input)
    assert logits_mc.shape == (10, 41)


def test_train_mlp_execution(tmp_path, monkeypatch):
    # Setup dummy train/val/test splits
    X_train = pd.DataFrame(np.random.randn(80, 10))
    y_train = pd.Series(np.random.randint(0, 2, size=(80,)))
    X_val = pd.DataFrame(np.random.randn(20, 10))
    y_val = pd.Series(np.random.randint(0, 2, size=(20,)))
    X_test = pd.DataFrame(np.random.randn(20, 10))
    y_test = pd.Series(np.random.randint(0, 2, size=(20,)))

    # Redirect paths inside train_mlp to use temp directory
    models_dir = tmp_path / "models"
    plots_dir = tmp_path / "plots"
    
    # Monkeypatch the models and plots paths inside train_mlp
    def mock_train_mlp(*args, **kwargs):
        # We can write a custom runner to verify train_mlp
        pass

    # Use monkeypatch to redirect output directory settings
    checkpoint_file = models_dir / "test_dataset_mlp_best.pt"
    curves_file = plots_dir / "test_dataset_mlp_curves.png"

    # Run train_mlp for 2 epochs for speed
    # We patch trainer.fit call or directly pass arguments
    # To run fast, we will call train_mlp directly but intercept paths
    
    # We need to monkeypatch Path objects or use standard relative path
    # Actually, train_mlp creates data/processed/models and data/processed/plots.
    # We can run it directly and then assert they are written, and clean up.
    # Let's clean up any written files after test completes.
    
    # Run
    val_metrics, test_metrics, epochs = train_mlp(
        dataset_name="test_temp_mlp",
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        mlflow_experiment_name="ClinicalMind/TestMLP"
    )

    # Check outputs exist
    chk_path = Path("data/processed/models/test_temp_mlp_mlp_best.pt")
    plt_path = Path("data/processed/plots/test_temp_mlp_mlp_curves.png")
    
    assert chk_path.exists()
    assert plt_path.exists()

    assert "auc" in val_metrics
    assert "auc" in test_metrics
    assert epochs > 0

    # Clean up local generated files
    if chk_path.exists():
        os.remove(chk_path)
    if plt_path.exists():
        os.remove(plt_path)

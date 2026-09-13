import os
import pytest
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path

from src.models.node_model import Sparsemax, ObliviousDecisionTree, NODELayer, ClinicalNODE
from src.training.train_node import train_node

def test_sparsemax():
    # Initialize Sparsemax
    s = Sparsemax(dim=-1)
    
    # 1. Forward check
    # We pass values where one is much larger, it should output a one-hot representation
    x1 = torch.tensor([[10.0, -1.0, 0.0, -5.0]])
    y1 = s(x1)
    assert torch.allclose(y1, torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
    
    # 2. Check sum of rows is exactly 1.0
    x2 = torch.randn(5, 10, requires_grad=True)
    y2 = s(x2)
    assert y2.shape == (5, 10)
    assert torch.allclose(y2.sum(dim=-1), torch.ones(5))
    
    # 3. Differentiability check
    y2.sum().backward()
    assert x2.grad is not None
    assert not torch.isnan(x2.grad).any()


def test_oblivious_decision_tree():
    n_features = 10
    depth = 3
    n_trees = 8
    n_outputs = 2
    
    tree = ObliviousDecisionTree(
        n_features=n_features,
        depth=depth,
        n_trees=n_trees,
        n_outputs=n_outputs
    )
    
    x = torch.randn(5, n_features)
    out = tree(x)
    
    # Expected output shape: (batch_size, n_trees, n_outputs)
    assert out.shape == (5, n_trees, n_outputs)


def test_node_layer_and_model():
    n_features = 10
    n_trees = 8
    depth = 3
    
    layer = NODELayer(n_features=n_features, n_trees=n_trees, depth=depth)
    x = torch.randn(5, n_features)
    
    layer_out, tree_outs = layer(x)
    assert layer_out.shape == (5, n_features)
    assert tree_outs.shape == (5, n_trees, n_features)

    # Test full ClinicalNODE model
    model = ClinicalNODE(
        n_features=n_features,
        n_classes=1,
        n_layers=2,
        n_trees=n_trees,
        depth=depth
    )
    logits = model(x)
    assert logits.shape == (5, 1)

    # Test multiclass ClinicalNODE model
    model_mc = ClinicalNODE(
        n_features=n_features,
        n_classes=5,
        n_layers=2,
        n_trees=n_trees,
        depth=depth
    )
    logits_mc = model_mc(x)
    assert logits_mc.shape == (5, 5)


def test_train_node_runner(tmp_path):
    # Setup dummy train/val/test splits
    X_train = pd.DataFrame(np.random.randn(50, 6))
    y_train = pd.Series(np.random.randint(0, 2, size=(50,)))
    X_val = pd.DataFrame(np.random.randn(20, 6))
    y_val = pd.Series(np.random.randint(0, 2, size=(20,)))
    X_test = pd.DataFrame(np.random.randn(20, 6))
    y_test = pd.Series(np.random.randint(0, 2, size=(20,)))

    # Run train_node (will run with scaled down parameters if running on CPU)
    val_metrics, test_metrics, epochs = train_node(
        dataset_name="test_temp_node",
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        mlflow_experiment_name="ClinicalMind/TestNODE"
    )

    # Check outputs exist
    chk_path = Path("data/processed/models/test_temp_node_node_best.pt")
    plt_path = Path("data/processed/plots/test_temp_node_node_curves.png")
    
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

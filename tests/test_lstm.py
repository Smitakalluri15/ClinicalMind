import os
import pytest
import numpy as np
import pandas as pd
import torch
from pathlib import Path

from src.training.data_loaders import SequenceDataset
from src.models.lstm_model import ClinicalLSTM
from src.training.train_lstm import train_lstm, create_mock_mimic_data


def test_sequence_dataset_padding():
    # 1. Test passing a list of variable-length sequences
    X_list = [
        np.ones((10, 6)),  # length 10
        np.ones((20, 6)),  # length 20
        np.ones((50, 6)),  # length 50 (should cap at 48)
    ]
    y = np.array([0, 1, 0])
    
    dataset = SequenceDataset(X_list, y)
    assert len(dataset) == 3
    
    # Assert shape of padded features: (n_samples, 48, n_features)
    assert dataset.X.shape == (3, 48, 6)
    
    # Assert lengths tensor is stored correctly
    assert torch.equal(dataset.lengths, torch.tensor([10, 20, 48], dtype=torch.long))
    
    # 2. Test passing a 3D numpy array
    X_3d = np.zeros((4, 48, 6), dtype=np.float32)
    # Give different actual lengths by placing non-zero features
    X_3d[0, :5, :] = 1.0   # length 5
    X_3d[1, :15, :] = 1.0  # length 15
    X_3d[2, :48, :] = 1.0  # length 48
    X_3d[3, :1, :] = 1.0   # length 1 (all zeros gets length 1 too)
    
    dataset_3d = SequenceDataset(X_3d, y=np.array([0, 1, 0, 1]))
    assert torch.equal(dataset_3d.lengths, torch.tensor([5, 15, 48, 1], dtype=torch.long))


def test_lstm_forward_shapes():
    model = ClinicalLSTM(
        input_size=6,
        hidden_size=128,
        num_layers=2,
        dropout=0.3,
        bidirectional=True,
        n_classes=1
    )
    
    # Input tensor shape: (batch_size, seq_len, input_size)
    x = torch.randn(8, 48, 6)
    logits, attn_weights = model(x)
    
    # Assert shape of logits and attention weights
    assert logits.shape == (8, 1)
    assert attn_weights.shape == (8, 48)
    
    # Assert attention weights sum to 1.0 along sequence dimension
    sums = torch.sum(attn_weights, dim=1)
    assert torch.allclose(sums, torch.ones(8), atol=1e-5)


def test_lstm_temporal_attention_masking():
    model = ClinicalLSTM(
        input_size=6,
        hidden_size=128,
        num_layers=2,
        dropout=0.3,
        bidirectional=True,
        n_classes=1
    )
    
    # Input tensor where last 18 timesteps are all 0.0 (padded) for a sequence of length 30
    x = torch.randn(2, 48, 6)
    x[0, 30:, :] = 0.0  # length 30
    x[1, 15:, :] = 0.0  # length 15
    
    logits, attn_weights = model(x)
    
    # Attention weights at padded positions must be extremely close to 0.0
    attn_0 = attn_weights[0].detach().cpu().numpy()
    attn_1 = attn_weights[1].detach().cpu().numpy()
    
    # For index 0, steps 30-47 must have ~0 attention weight
    assert np.all(attn_0[30:] < 1e-6)
    # steps 0-29 should have positive attention weight sum up to 1.0
    assert np.all(attn_0[:30] >= 0.0)
    assert np.allclose(np.sum(attn_0[:30]), 1.0, atol=1e-5)

    # For index 1, steps 15-47 must have ~0 attention weight
    assert np.all(attn_1[15:] < 1e-6)
    assert np.all(attn_1[:15] >= 0.0)
    assert np.allclose(np.sum(attn_1[:15]), 1.0, atol=1e-5)


def test_train_lstm_workflow(tmp_path):
    # Setup paths inside the temp directory
    mimic_dir = tmp_path / "mimic-iv"
    mlflow_exp = "ClinicalMind/TestLSTM"
    
    # Check mock generation and training loops (run only 1 epoch for rapid testing)
    val_metrics, test_metrics = train_lstm(
        mimic_dir=str(mimic_dir),
        mlflow_experiment_name=mlflow_exp,
        epochs=1,
        patience=1
    )
    
    # Assert metrics structure and keys
    for metric in ["loss", "auc", "f1", "mcc", "precision", "recall"]:
        assert metric in val_metrics
        assert metric in test_metrics
        
    # Check that model checkpoint and attention plots were saved
    checkpoint_file = Path("data/processed/models/mimic_lstm_best.pt")
    attention_plot = Path("data/processed/plots/mimic_lstm_attention.png")
    
    assert checkpoint_file.exists()
    assert attention_plot.exists()
    
    assert checkpoint_file.stat().st_size > 0
    assert attention_plot.stat().st_size > 0

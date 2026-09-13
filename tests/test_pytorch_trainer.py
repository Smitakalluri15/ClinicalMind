import os
import pytest
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path

from src.training.data_loaders import ClinicalDataset, SequenceDataset, get_data_loaders
from src.training.trainer import ClinicalTrainer, plot_training_curves

class SimpleMLP(nn.Module):
    def __init__(self, in_features: int = 10, out_features: int = 2) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_features, 8)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(8, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:  # For sequence data, pool over time dimension
            x = x.mean(dim=1)
        x = self.relu(self.fc1(x))
        return self.fc2(x)


def test_clinical_dataset():
    # Setup dummy data
    X = np.random.randn(100, 10)
    y = np.random.randint(0, 2, size=(100,))

    # 1. Dataset with labels
    dataset = ClinicalDataset(X, y)
    assert len(dataset) == 100
    
    X_t, y_t = dataset[0]
    assert isinstance(X_t, torch.Tensor)
    assert isinstance(y_t, torch.Tensor)
    assert X_t.dtype == torch.float32
    assert y_t.dtype == torch.long
    assert X_t.shape == (10,)
    assert y_t.item() in [0, 1]

    # 2. Dataset without labels
    dataset_no_y = ClinicalDataset(X)
    assert len(dataset_no_y) == 100
    item = dataset_no_y[0]
    assert isinstance(item, torch.Tensor)
    assert item.shape == (10,)


def test_sequence_dataset():
    # Setup dummy sequence data
    X = np.random.randn(50, 48, 8)
    y = np.random.randint(0, 2, size=(50,))

    dataset = SequenceDataset(X, y)
    assert len(dataset) == 50
    
    X_t, y_t = dataset[0]
    assert isinstance(X_t, torch.Tensor)
    assert isinstance(y_t, torch.Tensor)
    assert X_t.dtype == torch.float32
    assert y_t.dtype == torch.long
    assert X_t.shape == (48, 8)
    assert y_t.item() in [0, 1]


def test_get_data_loaders():
    X_train = np.random.randn(100, 10)
    y_train = np.random.randint(0, 2, size=(100,))
    X_val = np.random.randn(30, 10)
    y_val = np.random.randint(0, 2, size=(30,))
    X_test = np.random.randn(20, 10)
    y_test = np.random.randint(0, 2, size=(20,))

    # Test 2D data loader creation
    train_loader, val_loader, test_loader = get_data_loaders(
        X_train, y_train, X_val, y_val, X_test, y_test, batch_size=16, num_workers=0
    )

    assert len(train_loader.dataset) == 100
    assert len(val_loader.dataset) == 30
    assert len(test_loader.dataset) == 20

    # Test sequence data loader auto-detection (3D)
    X_train_seq = np.random.randn(100, 48, 8)
    X_val_seq = np.random.randn(30, 48, 8)
    X_test_seq = np.random.randn(20, 48, 8)

    train_loader_seq, _, _ = get_data_loaders(
        X_train_seq, y_train, X_val_seq, y_val, X_test_seq, y_test, batch_size=16, num_workers=0
    )
    assert isinstance(train_loader_seq.dataset, SequenceDataset)
    assert train_loader_seq.dataset.X.shape == (100, 48, 8)


def test_clinical_trainer_epochs_and_evaluation():
    # Setup dummy data for train & val
    X_train = np.random.randn(100, 10)
    y_train = np.random.randint(0, 2, size=(100,))
    X_val = np.random.randn(40, 10)
    y_val = np.random.randint(0, 2, size=(40,))

    train_loader, val_loader, _ = get_data_loaders(
        X_train, y_train, X_val, y_val, X_val, y_val, batch_size=20, num_workers=0
    )

    # Initialize model, optimizer, criterion
    model = SimpleMLP(in_features=10, out_features=2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

    trainer = ClinicalTrainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        scheduler=scheduler,
        device="cpu"
    )

    # Train for one epoch
    train_metrics = trainer.train_epoch(train_loader)
    assert "loss" in train_metrics
    assert "auc" in train_metrics
    assert "f1" in train_metrics
    assert isinstance(train_metrics["loss"], float)
    assert isinstance(train_metrics["auc"], float)
    assert isinstance(train_metrics["f1"], float)

    # Evaluate model
    val_metrics = trainer.evaluate(val_loader)
    for metric in ["loss", "auc", "f1", "mcc", "precision", "recall"]:
        assert metric in val_metrics
        assert isinstance(val_metrics[metric], float)


def test_clinical_trainer_multiclass_evaluation():
    # Setup dummy multiclass data (e.g. 5 classes)
    X_train = np.random.randn(100, 10)
    y_train = np.random.randint(0, 5, size=(100,))
    
    # Ensure all 5 classes are present
    y_train[0:5] = np.arange(5)

    train_loader, _, _ = get_data_loaders(
        X_train, y_train, X_train, y_train, X_train, y_train, batch_size=20, num_workers=0
    )

    model = SimpleMLP(in_features=10, out_features=5)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()

    trainer = ClinicalTrainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        device="cpu"
    )

    train_metrics = trainer.train_epoch(train_loader)
    assert "loss" in train_metrics
    assert "auc" in train_metrics
    assert "f1" in train_metrics
    assert isinstance(train_metrics["loss"], float)

    val_metrics = trainer.evaluate(train_loader)
    assert isinstance(val_metrics["auc"], float)
    assert isinstance(val_metrics["f1"], float)
    assert isinstance(val_metrics["mcc"], float)
    assert isinstance(val_metrics["precision"], float)
    assert isinstance(val_metrics["recall"], float)


def test_clinical_trainer_fit_and_checkpoint(tmp_path):
    X_train = np.random.randn(100, 10)
    y_train = np.random.randint(0, 2, size=(100,))
    X_val = np.random.randn(40, 10)
    y_val = np.random.randint(0, 2, size=(40,))

    train_loader, val_loader, _ = get_data_loaders(
        X_train, y_train, X_val, y_val, X_val, y_val, batch_size=20, num_workers=0
    )

    model = SimpleMLP(in_features=10, out_features=2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()
    checkpoint_file = tmp_path / "best_model.pt"

    trainer = ClinicalTrainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        device="cpu"
    )

    # Train for 5 epochs
    history = trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=5,
        patience=3,
        checkpoint_path=str(checkpoint_file)
    )

    assert len(history["epoch"]) <= 5
    assert len(history["train_loss"]) == len(history["epoch"])
    assert len(history["val_auc"]) == len(history["epoch"])
    assert checkpoint_file.exists()

    # Load and test loaded state dict
    loaded_model = SimpleMLP(in_features=10, out_features=2)
    loaded_model.load_state_dict(torch.load(checkpoint_file))
    loaded_model.eval()
    
    # Assert same prediction shapes
    test_input = torch.randn(5, 10)
    with torch.no_grad():
        preds_orig = model(test_input)
        preds_loaded = loaded_model(test_input)
    assert preds_orig.shape == preds_loaded.shape


def test_plot_training_curves(tmp_path):
    history = {
        "epoch": [1, 2, 3, 4, 5],
        "train_loss": [0.8, 0.6, 0.4, 0.3, 0.2],
        "val_loss": [0.9, 0.7, 0.5, 0.4, 0.35],
        "val_auc": [0.55, 0.65, 0.75, 0.82, 0.85],
        "val_f1": [0.5, 0.6, 0.7, 0.78, 0.81]
    }
    plot_file = tmp_path / "curves.png"
    
    plot_training_curves(history, "pima_indians_diabetes", str(plot_file))
    
    assert plot_file.exists()
    assert plot_file.stat().st_size > 0

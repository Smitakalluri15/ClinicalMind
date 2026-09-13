import os
import time
import json
from pathlib import Path
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import mlflow

from src.models.mlp import ClinicalMLP
from src.training.data_loaders import get_data_loaders
from src.training.trainer import ClinicalTrainer, plot_training_curves, load_dataset_splits
from src.utils.logger import get_logger

logger = get_logger()

def train_mlp(
    dataset_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    mlflow_experiment_name: str = "ClinicalMind/MLP"
) -> Tuple[Dict[str, float], Dict[str, float], int]:
    """Trains a ClinicalMLP on the given dataset, evaluating performance and logging to MLflow.

    Args:
        dataset_name: Unique dataset identifier (e.g. 'pima_indians_diabetes').
        X_train: Training features.
        y_train: Training target labels.
        X_val: Validation features.
        y_val: Validation target labels.
        X_test: Test features.
        y_test: Test target labels.
        mlflow_experiment_name: MLflow experiment namespace.

    Returns:
        Tuple[Dict[str, float], Dict[str, float], int]: Validation metrics, Test metrics, Epochs trained.
    """
    logger.info(f"Starting MLP training workflow for: {dataset_name}")
    
    # Configure device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"MLP running on device: {device}")

    # Determine n_features & n_classes
    n_features = X_train.shape[1]
    y_train_arr = np.array(y_train)
    unique_y = np.unique(y_train_arr)
    n_unique = len(unique_y)

    if n_unique > 2:
        n_classes = n_unique  # E.g., 41 for Kaggle symptom-disease
        logger.info(f"Multiclass dataset detected with classes: {n_classes}")
        criterion = nn.CrossEntropyLoss()
    else:
        n_classes = 1  # Binary with BCEWithLogitsLoss
        n_pos = np.sum(y_train_arr == 1)
        n_neg = np.sum(y_train_arr == 0)
        pos_weight = float(n_neg / n_pos) if n_pos > 0 else 1.0
        
        class_weight_tensor = torch.tensor([pos_weight], dtype=torch.float32).to(device)
        logger.info(f"Binary dataset detected. pos_weight for loss: {pos_weight:.4f}")
        criterion = nn.BCEWithLogitsLoss(pos_weight=class_weight_tensor)

    # Initialize model
    model = ClinicalMLP(n_features=n_features, n_classes=n_classes)
    
    # Optimizer and scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    
    # Get loaders
    train_loader, val_loader, test_loader = get_data_loaders(
        X_train, y_train, X_val, y_val, X_test, y_test, batch_size=256, num_workers=0
    )

    # Configure learning rate scheduler to step over total training steps
    # We step the CosineAnnealingLR scheduler in train_epoch, so total steps is epochs * steps_per_epoch
    steps_per_epoch = len(train_loader)
    total_steps = 100 * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-6)

    # Initialize clinical trainer
    trainer = ClinicalTrainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        scheduler=scheduler,
        device=device
    )

    # Set paths
    models_dir = Path("data/processed/models")
    plots_dir = Path("data/processed/plots")
    models_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    checkpoint_path = models_dir / f"{dataset_name}_mlp_best.pt"
    curves_path = plots_dir / f"{dataset_name}_mlp_curves.png"

    # Start MLflow tracking run
    mlflow.set_experiment(mlflow_experiment_name)
    with mlflow.start_run(run_name=f"{dataset_name}_MLP") as run:
        # Log model parameters
        mlflow.log_params({
            "dataset": dataset_name,
            "model_type": "mlp",
            "n_features": n_features,
            "n_classes": n_classes,
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "optimizer": "AdamW"
        })
        
        # Train model with early stopping
        history = trainer.fit(
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=100,
            patience=15,
            checkpoint_path=str(checkpoint_path)
        )
        
        epochs_trained = len(history["epoch"])
        logger.info(f"Model training complete after {epochs_trained} epochs.")

        # Load best model for evaluation
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        
        # Evaluate on validation and test set
        val_metrics = trainer.evaluate(val_loader)
        test_metrics = trainer.evaluate(test_loader)
        
        # Log final validation and test metrics to MLflow
        mlflow.log_metrics({f"val_{k}": v for k, v in val_metrics.items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        
        # Save training curves and log as artifact
        plot_training_curves(history, dataset_name, str(curves_path))
        mlflow.log_artifact(str(curves_path))
        logger.info(f"Logged training curves plot as artifact.")

    return val_metrics, test_metrics, epochs_trained


def run_all_datasets(data_dir: str = "data/processed") -> None:
    """Loads splits and trains the MLP classifier sequentially across all 4 datasets."""
    logger.info("Initializing run_all_datasets for MLP models...")
    splits_dir = Path(data_dir) / "splits"
    
    datasets = ["uci_heart_disease", "pima_indians_diabetes", "framingham_heart_study", "kaggle_symptom_disease"]
    summary_rows = []

    for name in datasets:
        logger.info(f"\n========================================================")
        logger.info(f"      STARTING MLP TRAINING FOR: {name.upper()}")
        logger.info(f"========================================================")
        
        try:
            # Load splits
            splits = load_dataset_splits(splits_dir, name)
            X_train, X_val, X_test, y_train, y_val, y_test = splits

            # Run training
            val_metrics, test_metrics, epochs_trained = train_mlp(
                dataset_name=name,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                X_test=X_test,
                y_test=y_test
            )

            summary_rows.append({
                "dataset": name,
                "val_auc": val_metrics["auc"],
                "test_auc": test_metrics["auc"],
                "test_f1": test_metrics["f1"],
                "test_mcc": test_metrics["mcc"],
                "epochs_trained": epochs_trained
            })
            
        except Exception as e:
            logger.error(f"Failed to train MLP for dataset '{name}': {e}", exc_info=True)

    # Print summary comparison table
    df_summary = pd.DataFrame(summary_rows)
    print("\n" + "=" * 80)
    print("                    CLINICALMIND MLP MODELS SUMMARY")
    print("=" * 80)
    print(df_summary.to_string(index=False))
    print("=" * 80 + "\n")


if __name__ == "__main__":
    run_all_datasets()

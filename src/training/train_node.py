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

from src.models.node_model import ClinicalNODE
from src.training.data_loaders import get_data_loaders
from src.training.trainer import ClinicalTrainer, plot_training_curves, load_dataset_splits
from src.utils.logger import get_logger

logger = get_logger()

# GPU check at the top with adaptive configurations
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cpu":
    logger.warning("WARNING: GPU not available. Falling back to CPU. Scaling down NODE configuration for efficiency: n_trees=256, n_layers=1.")
    N_TREES = 256
    N_LAYERS = 1
else:
    logger.info(f"GPU available. Using standard heavy NODE configuration: n_trees=1024, n_layers=2.")
    N_TREES = 1024
    N_LAYERS = 2

def train_node(
    dataset_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    mlflow_experiment_name: str = "ClinicalMind/NODE"
) -> Tuple[Dict[str, float], Dict[str, float], int]:
    """Trains a custom PyTorch NODE model on clinical splits, logging history to MLflow.

    Args:
        dataset_name: Unique dataset identifier.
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
    logger.info(f"Starting NODE training loop for dataset: {dataset_name}")
    
    n_features = X_train.shape[1]
    y_train_arr = np.array(y_train)
    unique_y = np.unique(y_train_arr)
    n_classes = len(unique_y)

    if n_classes > 2:
        n_classes_out = n_classes
        criterion = nn.CrossEntropyLoss()
        logger.info(f"Multiclass task detected. Loss: CrossEntropyLoss (classes={n_classes})")
    else:
        n_classes_out = 1
        n_pos = np.sum(y_train_arr == 1)
        n_neg = np.sum(y_train_arr == 0)
        pos_weight = float(n_neg / n_pos) if n_pos > 0 else 1.0
        
        class_weight_tensor = torch.tensor([pos_weight], dtype=torch.float32).to(device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=class_weight_tensor)
        logger.info(f"Binary task detected. Loss: BCEWithLogitsLoss (pos_weight={pos_weight:.4f})")

    # Instantiate custom NODE model
    model = ClinicalNODE(
        n_features=n_features,
        n_classes=n_classes_out,
        n_layers=N_LAYERS,
        n_trees=N_TREES,
        depth=6
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    
    # NODE benefits from larger batch sizes (512)
    train_loader, val_loader, test_loader = get_data_loaders(
        X_train, y_train, X_val, y_val, X_test, y_test, batch_size=512, num_workers=0
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        patience=10,
        factor=0.5,
        mode="min"
    )

    # Initialize clinical trainer
    trainer = ClinicalTrainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        scheduler=scheduler,
        device=device
    )

    # Output paths
    models_dir = Path("data/processed/models")
    plots_dir = Path("data/processed/plots")
    models_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    checkpoint_path = models_dir / f"{dataset_name}_node_best.pt"
    curves_path = plots_dir / f"{dataset_name}_node_curves.png"

    mlflow.set_experiment(mlflow_experiment_name)
    with mlflow.start_run(run_name=f"{dataset_name}_NODE") as run:
        # Log training config parameters
        mlflow.log_params({
            "dataset": dataset_name,
            "model_type": "node",
            "n_layers": N_LAYERS,
            "n_trees": N_TREES,
            "tree_depth": 6,
            "device": device,
            "lr": 1e-3,
            "optimizer": "AdamW"
        })

        # Train model
        history = trainer.fit(
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=100,
            patience=15,
            checkpoint_path=str(checkpoint_path)
        )

        epochs_trained = len(history["epoch"])
        logger.info(f"NODE training finished after {epochs_trained} epochs.")

        # Load best model for final metrics mapping
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        
        # Evaluate
        val_metrics = trainer.evaluate(val_loader)
        test_metrics = trainer.evaluate(test_loader)

        # Log metrics to MLflow
        mlflow.log_metrics({f"val_{k}": v for k, v in val_metrics.items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        mlflow.set_tag("model_type", "node")
        mlflow.set_tag("dataset", dataset_name)

        # Save curves and log artifact
        plot_training_curves(history, dataset_name, str(curves_path))
        mlflow.log_artifact(str(curves_path))
        logger.info(f"Logged NODE loss/AUC curves plot to MLflow.")

    return val_metrics, test_metrics, epochs_trained


def run_all_datasets(data_dir: str = "data/processed") -> None:
    """Loads splits and trains the custom NODE classifier sequentially across all 4 datasets."""
    logger.info("Initializing run_all_datasets for NODE models...")
    splits_dir = Path(data_dir) / "splits"
    
    datasets = ["uci_heart_disease", "pima_indians_diabetes", "framingham_heart_study", "kaggle_symptom_disease"]
    summary_rows = []

    for name in datasets:
        logger.info(f"\n========================================================")
        logger.info(f"      STARTING NODE TRAINING FOR: {name.upper()}")
        logger.info(f"========================================================")
        
        try:
            # Load splits
            splits = load_dataset_splits(splits_dir, name)
            X_train, X_val, X_test, y_train, y_val, y_test = splits

            # Run training
            val_metrics, test_metrics, epochs_trained = train_node(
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
            logger.error(f"Failed to train NODE for dataset '{name}': {e}", exc_info=True)

    # Print summary comparison table
    df_summary = pd.DataFrame(summary_rows)
    print("\n" + "=" * 80)
    print("                    CLINICALMIND NODE MODELS SUMMARY")
    print("=" * 80)
    print(df_summary.to_string(index=False))
    print("=" * 80 + "\n")


if __name__ == "__main__":
    run_all_datasets()

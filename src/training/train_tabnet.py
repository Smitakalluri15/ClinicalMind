import os
import json
import time
from pathlib import Path
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import mlflow

from src.models.tabnet_model import ClinicalTabNet
from src.training.trainer import load_dataset_splits
from src.utils.logger import get_logger

logger = get_logger()

def train_tabnet(
    dataset_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    mlflow_experiment_name: str = "ClinicalMind/TabNet"
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Trains a ClinicalTabNet on the given dataset splits and logs results to MLflow.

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
        Tuple[Dict[str, float], Dict[str, float]]: Validation metrics, Test metrics.
    """
    logger.info(f"Starting TabNet training workflow for: {dataset_name}")
    
    n_features = X_train.shape[1]
    y_train_arr = np.array(y_train)
    unique_y = np.unique(y_train_arr)
    n_classes = len(unique_y)
    
    task = "multiclass" if n_classes > 2 else "binary"
    logger.info(f"Dataset configurations: features={n_features}, classes={n_classes}, task={task}")

    # Instantiate TabNet wrapper
    model = ClinicalTabNet(n_features=n_features, n_classes=n_classes, task=task)

    # Set up directories
    models_dir = Path("data/processed/models")
    plots_dir = Path("data/processed/plots")
    models_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    model_save_path = models_dir / f"{dataset_name}_tabnet" / "model"
    attention_plot_path = plots_dir / f"{dataset_name}_tabnet_attention.png"

    mlflow.set_experiment(mlflow_experiment_name)
    with mlflow.start_run(run_name=f"{dataset_name}_TabNet") as run:
        # Log basic architecture config
        mlflow.log_params({
            "dataset": dataset_name,
            "model_type": "tabnet",
            "n_d": 64,
            "n_a": 64,
            "n_steps": 5,
            "gamma": 1.5,
            "lambda_sparse": 1e-3,
            "momentum": 0.02,
            "mask_type": "entmax"
        })

        # Fit model
        model.fit(
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            max_epochs=200,
            patience=20,
            batch_size=1024
        )

        # Evaluate performance
        val_metrics = model.evaluate(X_val, y_val)
        test_metrics = model.evaluate(X_test, y_test)

        # Log test metrics to MLflow
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        mlflow.set_tag("model_type", "tabnet")
        mlflow.set_tag("dataset", dataset_name)

        # 1. Generate attention mask heatmap
        logger.info(f"Extracting TabNet attention masks for {dataset_name} test samples...")
        # shape: (n_steps, n_samples, n_features)
        masks = model.get_attention_masks(X_test)
        # Average masks over all test samples
        mean_masks = np.mean(masks, axis=1) # shape: (n_steps, n_features)

        # Plot Seaborn heatmap
        plt.figure(figsize=(12, 6))
        sns.heatmap(
            mean_masks,
            xticklabels=list(X_test.columns),
            yticklabels=[f"Step {i+1}" for i in range(mean_masks.shape[0])],
            cmap="viridis",
            annot=True,
            fmt=".3f",
            cbar=True
        )
        plt.title(f"{dataset_name} TabNet Feature Attention")
        plt.xlabel("Features")
        plt.ylabel("Decision Steps")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.savefig(attention_plot_path, dpi=150)
        plt.close()

        # Log artifact to MLflow
        mlflow.log_artifact(str(attention_plot_path))
        logger.info(f"Logged TabNet attention heatmap as artifact.")

        # Save model
        model.save(str(model_save_path))

    return val_metrics, test_metrics


def run_all_datasets(data_dir: str = "data/processed") -> None:
    """Loads splits and trains the TabNet classifier sequentially across all 4 datasets."""
    logger.info("Initializing run_all_datasets for TabNet models...")
    splits_dir = Path(data_dir) / "splits"
    summary_path = Path(data_dir) / "results" / "phase2_summary.json"
    
    # Load Phase 2 best classical ML metrics for comparison
    best_sklearn_scores = {}
    if summary_path.exists():
        with open(summary_path, "r", encoding="utf-8") as f:
            best_sklearn_scores = json.load(f)
    else:
        logger.warning(f"Phase 2 summary not found at {summary_path}. Comparison will omit sklearn baselines.")

    datasets = ["uci_heart_disease", "pima_indians_diabetes", "framingham_heart_study", "kaggle_symptom_disease"]
    summary_rows = []

    for name in datasets:
        logger.info(f"\n========================================================")
        logger.info(f"      STARTING TABNET TRAINING FOR: {name.upper()}")
        logger.info(f"========================================================")
        
        try:
            # Load splits
            splits = load_dataset_splits(splits_dir, name)
            X_train, X_val, X_test, y_train, y_val, y_test = splits

            # Run training
            val_metrics, test_metrics = train_tabnet(
                dataset_name=name,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                X_test=X_test,
                y_test=y_test
            )

            # Get classical comparison baseline
            sklearn_model = "N/A"
            sklearn_auc = 0.0
            if name in best_sklearn_scores:
                sklearn_model = best_sklearn_scores[name].get("best_model", "N/A")
                sklearn_auc = best_sklearn_scores[name].get("best_auc", 0.0)

            tabnet_auc = test_metrics["auc"]
            diff = tabnet_auc - sklearn_auc

            summary_rows.append({
                "dataset": name,
                "TabNet AUC": tabnet_auc,
                "Sklearn Model": sklearn_model,
                "Sklearn AUC": sklearn_auc,
                "Difference": diff
            })
            
        except Exception as e:
            logger.error(f"Failed to train TabNet for dataset '{name}': {e}", exc_info=True)

    # Print summary comparison table
    df_summary = pd.DataFrame(summary_rows)
    print("\n" + "=" * 90)
    print("                CLINICALMIND TABNET VS CLASSICAL BASELINES SUMMARY")
    print("=" * 90)
    print(df_summary.to_string(index=False))
    print("=" * 90 + "\n")


if __name__ == "__main__":
    run_all_datasets()

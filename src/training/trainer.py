from __future__ import annotations
import os
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
import time
import json
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional, Union, TYPE_CHECKING
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    roc_auc_score, f1_score, matthews_corrcoef,
    precision_score, recall_score
)

if TYPE_CHECKING:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

import mlflow
from src.models.registry import get_model, list_models, get_tree_models
from src.models.base import ClinicalBaseModel, MetricsDict
from src.utils.logger import get_logger

logger = get_logger()


class ClassicalTrainer:
    """Trainer class for Phase 2 classical machine learning models.

    Handles training, cross-validation, evaluation, and logging to MLflow.
    """

    def __init__(
        self,
        dataset_name: str,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        mlflow_experiment_name: str = "ClinicalMind/Classical",
        results_dir: Optional[Union[str, Path]] = None,
        plots_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        """Initializes the trainer with data splits and configures MLflow.

        Args:
            dataset_name: Unique identifier of the dataset.
            X_train: Training features.
            y_train: Training target labels.
            X_val: Validation features.
            y_val: Validation target labels.
            X_test: Test features.
            y_test: Test target labels.
            mlflow_experiment_name: Name of the MLflow experiment.
            results_dir: Directory for saving classical results CSVs.
            plots_dir: Directory for saving feature importance plots.
        """
        self.dataset_name = dataset_name
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val
        self.X_test = X_test
        self.y_test = y_test
        self.results_dir = Path(results_dir) if results_dir is not None else Path("data/processed/results")
        self.plots_dir = Path(plots_dir) if plots_dir is not None else Path("data/processed/plots")

        # Set up MLflow experiment
        mlflow.set_experiment(mlflow_experiment_name)

        # Initialize results dictionary
        self.results: Dict[str, Dict[str, Any]] = {}
        self.results_df: Optional[pd.DataFrame] = None

    def fit_single(self, model_name: str, log_to_mlflow: bool = True) -> Dict[str, Any]:
        """Fits a single model, evaluates on validation data, and logs to MLflow.

        Args:
            model_name: Registry key of the model.
            log_to_mlflow: If True, logs parameters and metrics to MLflow.

        Returns:
            Dict[str, Any]: Fit results containing model_name, val_metrics, and fit_time.
        """
        logger.info(f"Instantiating model wrapper: {model_name} for dataset: {self.dataset_name}")
        model = get_model(model_name, self.dataset_name)

        # Fit model and measure duration
        logger.info(f"Training {model_name} on {self.dataset_name}...")
        start_time = time.perf_counter()
        model.fit(self.X_train, self.y_train)
        fit_time = time.perf_counter() - start_time
        logger.info(f"Finished training {model_name} in {fit_time:.2f}s")

        # Evaluate on validation split
        val_metrics = model.evaluate(self.X_val, self.y_val)
        test_metrics = model.evaluate(self.X_test, self.y_test)

        # Save metrics to local results
        if model_name not in self.results:
            self.results[model_name] = {}
        self.results[model_name]["val_metrics"] = val_metrics
        self.results[model_name]["test_metrics"] = test_metrics
        self.results[model_name]["fit_time"] = fit_time

        if log_to_mlflow:
            logger.info(f"Logging {model_name} metrics to MLflow...")
            try:
                with mlflow.start_run(run_name=f"{self.dataset_name}_{model_name}"):
                    # Log model parameters
                    params = model.get_params()
                    # Filter parameters to simple types to prevent MLflow serialization errors
                    simple_params = {
                        k: str(v) for k, v in params.items() 
                        if isinstance(v, (int, float, str, bool, type(None)))
                    }
                    mlflow.log_params(simple_params)

                    # Log training metadata
                    mlflow.log_params({
                        "dataset": self.dataset_name,
                        "model": model_name,
                        "phase": "2"
                    })

                    # Log validation metrics
                    mlflow.log_metrics(val_metrics)
                    mlflow.log_metric("fit_time_seconds", fit_time)
                    mlflow.set_tag("model_type", "classical")

                    # Log feature importances plot if supported
                    fi = model.get_feature_importances()
                    if fi is not None:
                        plot_dir = self.plots_dir
                        plot_dir.mkdir(parents=True, exist_ok=True)
                        plot_path = plot_dir / f"{self.dataset_name}_{model_name}_feat_imp.png"

                        plt.figure(figsize=(10, 6))
                        # Sort by absolute feature importance and plot top 15
                        fi_sorted = fi.abs().sort_values(ascending=False).head(15)
                        sns.barplot(x=fi_sorted.values, y=fi_sorted.index, hue=fi_sorted.index, palette="viridis", legend=False)
                        plt.title(f"Feature Importances - {model_name} ({self.dataset_name})")
                        plt.xlabel("Absolute Importance Score")
                        plt.ylabel("Features")
                        plt.tight_layout()
                        plt.savefig(plot_path, dpi=150)
                        plt.close()

                        mlflow.log_artifact(str(plot_path))
                        logger.info(f"Logged feature importances plot as artifact to MLflow.")
            except Exception as e:
                logger.warning(f"Failed to log run to MLflow: {e}")

        return {
            "model_name": model_name,
            "val_metrics": val_metrics,
            "fit_time": fit_time
        }

    def cross_validate_single(self, model_name: str, cv: int = 5) -> Dict[str, float]:
        """Executes stratified cross-validation on the combined train+val splits.

        Args:
            model_name: Registry key of the model.
            cv: Number of cross-validation folds.

        Returns:
            Dict[str, float]: Mean and standard deviation of validation metrics.
        """
        logger.info(f"Starting {cv}-fold cross-validation for {model_name}...")
        
        # Combine train and validation splits to form CV pool
        X_cv = pd.concat([self.X_train, self.X_val], axis=0).reset_index(drop=True)
        y_cv = pd.concat([self.y_train, self.y_val], axis=0).reset_index(drop=True)

        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
        fold_results = []

        for fold, (train_idx, val_idx) in enumerate(skf.split(X_cv, y_cv), 1):
            X_tr, y_tr = X_cv.iloc[train_idx], y_cv.iloc[train_idx]
            X_va, y_va = X_cv.iloc[val_idx], y_cv.iloc[val_idx]

            # Fit independent fold wrapper
            fold_model = get_model(model_name, self.dataset_name)
            fold_model.fit(X_tr, y_tr)

            # Evaluate fold
            metrics = fold_model.evaluate(X_va, y_va)
            fold_results.append(metrics)
            
            logger.info(
                f"Fold {fold}/{cv} | AUC: {metrics['auc']:.4f} | F1 (Macro): {metrics['f1_macro']:.4f}"
            )

        # Consolidate results across all folds
        cv_metrics = {}
        metric_keys = fold_results[0].keys()
        for key in metric_keys:
            vals = [res[key] for res in fold_results]
            mean_val = float(np.mean(vals))
            std_val = float(np.std(vals))
            cv_metrics[f"cv_mean_{key}"] = mean_val
            cv_metrics[f"cv_std_{key}"] = std_val

        # Save to local results
        if model_name not in self.results:
            self.results[model_name] = {}
        self.results[model_name]["cv_metrics"] = cv_metrics

        return cv_metrics

    def fit_all(self, run_cv: bool = True, n_jobs: int = 1) -> pd.DataFrame:
        """Trains and evaluates all registered models sequentially.

        Args:
            run_cv: If True, executes cross-validation.
            n_jobs: Sequential run configurations (forces 1 to prevent conflicts).

        Returns:
            pd.DataFrame: Summary table of all model results.
        """
        logger.info(f"Starting sequential fit_all execution for {self.dataset_name}...")
        
        models = list_models()
        summary_data = []

        for model_name in models:
            # Fit single model wrapper
            fit_res = self.fit_single(model_name, log_to_mlflow=True)
            val_metrics = fit_res["val_metrics"]
            fit_time = fit_res["fit_time"]

            row = {
                "model": model_name,
                "fit_time_seconds": fit_time,
                "val_auc": val_metrics["auc"],
                "val_f1_macro": val_metrics["f1_macro"],
                "val_f1_weighted": val_metrics["f1_weighted"],
                "val_mcc": val_metrics["mcc"],
                "val_precision": val_metrics["precision"],
                "val_recall": val_metrics["recall"],
                "val_avg_precision": val_metrics["avg_precision"]
            }

            # Optional CV benchmarking
            if run_cv:
                cv_res = self.cross_validate_single(model_name, cv=5)
                row.update(cv_res)

            summary_data.append(row)
            print(f"Training {model_name} on {self.dataset_name}... done in {fit_time:.1f}s")

        results_df = pd.DataFrame(summary_data)
        self.results_df = results_df

        # Save results locally
        results_dir = self.results_dir
        results_dir.mkdir(parents=True, exist_ok=True)
        results_path = results_dir / f"{self.dataset_name}_classical_results.csv"
        results_df.to_csv(results_path, index=False)
        logger.info(f"Saved local classical results table to: {results_path}")

        return results_df


def load_dataset_splits(
    splits_dir: Path, dataset_name: str
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Helper method to deserialize Numpy splits back into Pandas objects."""
    metadata_path = splits_dir / f"{dataset_name}_splits_metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Splits metadata not found at: {metadata_path}")

    with open(metadata_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    features = meta.get("features", [])

    X_train = np.load(splits_dir / f"{dataset_name}_X_train.npy")
    X_val = np.load(splits_dir / f"{dataset_name}_X_val.npy")
    X_test = np.load(splits_dir / f"{dataset_name}_X_test.npy")
    y_train = np.load(splits_dir / f"{dataset_name}_y_train.npy")
    y_val = np.load(splits_dir / f"{dataset_name}_y_val.npy")
    y_test = np.load(splits_dir / f"{dataset_name}_y_test.npy")

    # Reconstitute typed structures
    X_train_df = pd.DataFrame(X_train, columns=features)
    X_val_df = pd.DataFrame(X_val, columns=features)
    X_test_df = pd.DataFrame(X_test, columns=features)
    y_train_series = pd.Series(y_train, name="target")
    y_val_series = pd.Series(y_val, name="target")
    y_test_series = pd.Series(y_test, name="target")

    return X_train_df, X_val_df, X_test_df, y_train_series, y_val_series, y_test_series


def run_all_datasets(data_dir: str) -> Dict[str, pd.DataFrame]:
    """Preprocesses and splits datasets, trains all model configurations, and compiles summaries.

    Args:
        data_dir: Base processed directory containing splits (e.g. 'data/processed').

    Returns:
        Dict[str, pd.DataFrame]: Dictionary mapping dataset names to results tables.
    """
    logger.info("Initializing run_all_datasets execution task...")
    splits_dir = Path(data_dir) / "splits"
    
    datasets = ["uci_heart_disease", "pima_indians_diabetes", "framingham_heart_study", "kaggle_symptom_disease"]
    results_map = {}

    for name in datasets:
        logger.info(f"Loading split files for dataset: {name}")
        try:
            splits = load_dataset_splits(splits_dir, name)
            X_train, X_val, X_test, y_train, y_val, y_test = splits

            # Instantiate trainer
            trainer = ClassicalTrainer(
                dataset_name=name,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                X_test=X_test,
                y_test=y_test
            )

            # Fit all models
            results_df = trainer.fit_all(run_cv=True, n_jobs=1)
            results_map[name] = results_df
            
            print(results_df[["model", "fit_time_seconds", "val_auc", "val_f1_macro"]].to_string(index=False))
            print("========================================================\n")

        except Exception as e:
            logger.error(f"Failed to execute training run for dataset '{name}': {e}", exc_info=True)

    return results_map


class ClinicalTrainer:
    """Base training loop class for all PyTorch models in ClinicalMind."""

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        criterion: torch.nn.Module,
        scheduler: Optional[Any] = None,
        device: Optional[str] = None,
        mlflow_run: Optional[Any] = None
    ) -> None:
        """Initializes the trainer.

        Args:
            model: PyTorch neural network model.
            optimizer: PyTorch optimizer.
            criterion: PyTorch loss function/criterion.
            scheduler: Optional learning rate scheduler.
            device: Training device ('cuda', 'mps', or 'cpu').
            mlflow_run: Optional active MLflow run reference.
        """
        import torch
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.scheduler = scheduler
        self.device = torch.device(device)
        self.mlflow_run = mlflow_run

        self.model.to(self.device)

    def train_epoch(self, train_loader: DataLoader) -> Dict[str, float]:
        """Runs one epoch of training over the training loader.

        Args:
            train_loader: PyTorch DataLoader for training.

        Returns:
            Dict[str, float]: Epoch loss, AUC, and F1 metrics.
        """
        import torch
        import torch.nn as nn
        self.model.train()
        epoch_loss = 0.0
        all_probs = []
        all_targets = []

        # Determine n_classes automatically
        if hasattr(train_loader.dataset, "y") and train_loader.dataset.y is not None:
            n_classes = int(torch.unique(torch.as_tensor(train_loader.dataset.y)).numel())
        else:
            n_classes = 2
            try:
                for _, y_batch in train_loader:
                    n_classes = int(torch.unique(y_batch).numel())
                    break
            except Exception:
                pass

        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(X_batch)
            if isinstance(outputs, tuple):
                logits = outputs[0]
            else:
                logits = outputs
            
            # Align targets for BCE loss if needed
            if isinstance(self.criterion, (nn.BCEWithLogitsLoss, nn.BCELoss)) or (logits.ndim == 2 and logits.shape[1] == 1):
                y_target = y_batch.float().unsqueeze(1)
            else:
                y_target = y_batch
                
            loss = self.criterion(logits, y_target)
            loss.backward()
            self.optimizer.step()

            if self.scheduler is not None:
                if not isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step()

            epoch_loss += loss.item() * len(y_batch)

            # Calculate probabilities
            with torch.no_grad():
                if n_classes > 2:
                    probs = torch.softmax(logits, dim=1)
                else:
                    if logits.ndim == 2 and logits.shape[1] == 2:
                        probs = torch.softmax(logits, dim=1)[:, 1]
                    elif logits.ndim == 2 and logits.shape[1] == 1:
                        probs = torch.sigmoid(logits).squeeze(-1)
                    else:
                        probs = torch.sigmoid(logits)
                
                all_probs.append(probs.cpu().numpy())
                all_targets.append(y_batch.cpu().numpy())

        epoch_loss /= len(train_loader.dataset)
        
        y_true = np.concatenate(all_targets)
        y_prob = np.concatenate(all_probs)

        # Compute epoch-end metrics
        if n_classes > 2:
            y_pred = np.argmax(y_prob, axis=1)
            try:
                auc = float(roc_auc_score(y_true, y_prob, multi_class='ovr', average='macro'))
            except Exception:
                auc = 0.0
            f1 = float(f1_score(y_true, y_pred, average='macro', zero_division=0))
        else:
            if y_prob.ndim == 2 and y_prob.shape[1] == 2:
                y_prob = y_prob[:, 1]
            y_pred = (y_prob >= 0.5).astype(int)
            try:
                auc = float(roc_auc_score(y_true, y_prob))
            except Exception:
                auc = 0.0
            f1 = float(f1_score(y_true, y_pred, average='macro', zero_division=0))

        return {"loss": epoch_loss, "auc": auc, "f1": f1}

    def evaluate(self, val_loader: DataLoader) -> Dict[str, float]:
        """Evaluates the model on the validation loader.

        Args:
            val_loader: PyTorch DataLoader for evaluation.

        Returns:
            Dict[str, float]: Dictionary with validation loss, AUC, F1, MCC, precision, and recall.
        """
        import torch
        import torch.nn as nn
        self.model.eval()
        epoch_loss = 0.0
        all_probs = []
        all_targets = []

        # Determine n_classes automatically
        if hasattr(val_loader.dataset, "y") and val_loader.dataset.y is not None:
            n_classes = int(torch.unique(torch.as_tensor(val_loader.dataset.y)).numel())
        else:
            n_classes = 2
            try:
                for _, y_batch in val_loader:
                    n_classes = int(torch.unique(y_batch).numel())
                    break
            except Exception:
                pass

        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                outputs = self.model(X_batch)
                if isinstance(outputs, tuple):
                    logits = outputs[0]
                else:
                    logits = outputs
                
                # Align targets for BCE loss if needed
                if isinstance(self.criterion, (nn.BCEWithLogitsLoss, nn.BCELoss)) or (logits.ndim == 2 and logits.shape[1] == 1):
                    y_target = y_batch.float().unsqueeze(1)
                else:
                    y_target = y_batch
                    
                loss = self.criterion(logits, y_target)
                epoch_loss += loss.item() * len(y_batch)

                if n_classes > 2:
                    probs = torch.softmax(logits, dim=1)
                else:
                    if logits.ndim == 2 and logits.shape[1] == 2:
                        probs = torch.softmax(logits, dim=1)[:, 1]
                    elif logits.ndim == 2 and logits.shape[1] == 1:
                        probs = torch.sigmoid(logits).squeeze(-1)
                    else:
                        probs = torch.sigmoid(logits)

                all_probs.append(probs.cpu().numpy())
                all_targets.append(y_batch.cpu().numpy())

        epoch_loss /= len(val_loader.dataset)

        y_true = np.concatenate(all_targets)
        y_prob = np.concatenate(all_probs)

        # Compute metrics
        if n_classes > 2:
            y_pred = np.argmax(y_prob, axis=1)
            try:
                auc = float(roc_auc_score(y_true, y_prob, multi_class='ovr', average='macro'))
            except Exception:
                auc = 0.0
            f1 = float(f1_score(y_true, y_pred, average='macro', zero_division=0))
            mcc = float(matthews_corrcoef(y_true, y_pred))
            precision = float(precision_score(y_true, y_pred, average='macro', zero_division=0))
            recall = float(recall_score(y_true, y_pred, average='macro', zero_division=0))
        else:
            if y_prob.ndim == 2 and y_prob.shape[1] == 2:
                y_prob = y_prob[:, 1]
            y_pred = (y_prob >= 0.5).astype(int)
            try:
                auc = float(roc_auc_score(y_true, y_prob))
            except Exception:
                auc = 0.0
            f1 = float(f1_score(y_true, y_pred, average='macro', zero_division=0))
            mcc = float(matthews_corrcoef(y_true, y_pred))
            precision = float(precision_score(y_true, y_pred, zero_division=0))
            recall = float(recall_score(y_true, y_pred, zero_division=0))

        return {
            "loss": epoch_loss,
            "auc": auc,
            "f1": f1,
            "mcc": mcc,
            "precision": precision,
            "recall": recall
        }

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 100,
        patience: int = 15,
        checkpoint_path: Optional[str] = None
    ) -> Dict[str, list]:
        """Trains the model with early stopping on validation AUC.

        Args:
            train_loader: PyTorch DataLoader for training.
            val_loader: PyTorch DataLoader for validation.
            epochs: Maximum number of epochs.
            patience: Number of epochs to wait for improvement in validation AUC.
            checkpoint_path: Path to save the best model state dict.

        Returns:
            Dict[str, list]: Training history dictionary.
        """
        import torch
        history = {
            "epoch": [],
            "train_loss": [],
            "val_loss": [],
            "val_auc": [],
            "val_f1": []
        }

        best_val_auc = -1.0
        epochs_no_improve = 0

        for epoch in range(1, epochs + 1):
            train_metrics = self.train_epoch(train_loader)
            val_metrics = self.evaluate(val_loader)

            lr = self.optimizer.param_groups[0]["lr"]

            # Update learning rate if epoch-based scheduler (e.g. ReduceLROnPlateau)
            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_metrics["loss"])

            # Append to history
            history["epoch"].append(epoch)
            history["train_loss"].append(train_metrics["loss"])
            history["val_loss"].append(val_metrics["loss"])
            history["val_auc"].append(val_metrics["auc"])
            history["val_f1"].append(val_metrics["f1"])

            # Print summary
            print(
                f"Epoch {epoch:02d}/{epochs} | "
                f"Train Loss: {train_metrics['loss']:.3f} | "
                f"Val AUC: {val_metrics['auc']:.3f} | "
                f"Val F1: {val_metrics['f1']:.3f} | "
                f"LR: {lr:.6f}"
            )

            # Log to MLflow if run is active
            if mlflow.active_run() is not None:
                mlflow.log_metrics({
                    "train_loss": train_metrics["loss"],
                    "val_loss": val_metrics["loss"],
                    "val_auc": val_metrics["auc"],
                    "val_f1": val_metrics["f1"],
                    "val_mcc": val_metrics["mcc"],
                    "learning_rate": lr
                }, step=epoch)

            # Early stopping check
            val_auc = val_metrics["auc"]
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                epochs_no_improve = 0
                
                if checkpoint_path is not None:
                    # Save best model checkpoint
                    checkpoint_dir = Path(checkpoint_path).parent
                    checkpoint_dir.mkdir(parents=True, exist_ok=True)
                    torch.save(self.model.state_dict(), checkpoint_path)
                    logger.info(
                        f"Saved best model checkpoint to {checkpoint_path} with Val AUC: {best_val_auc:.4f}"
                    )
            else:
                epochs_no_improve += 1

            if epochs_no_improve >= patience:
                logger.info(
                    f"Early stopping triggered at epoch {epoch}. "
                    f"No improvement in validation AUC for {patience} epochs."
                )
                break

        return history


def plot_training_curves(history: Dict[str, list], dataset_name: str, save_path: str) -> None:
    """Plots training and validation loss curves and validation AUC curve side-by-side.

    Args:
        history: Training history dictionary with metrics.
        dataset_name: Name of the dataset for plot titles.
        save_path: Output file path to save PNG plot.
    """
    epochs = history["epoch"]
    train_loss = history["train_loss"]
    val_loss = history["val_loss"]
    val_auc = history["val_auc"]
    
    best_idx = np.argmax(val_auc)
    best_epoch = epochs[best_idx]
    best_auc_val = val_auc[best_idx]
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Left Panel: Loss curves
    axes[0].plot(epochs, train_loss, label="Train Loss", color="royalblue", lw=2)
    axes[0].plot(epochs, val_loss, label="Val Loss", color="orange", lw=2)
    axes[0].axvline(best_epoch, color="red", linestyle="--", alpha=0.7, label=f"Best Epoch ({best_epoch})")
    axes[0].set_title(f"Loss Curves - {dataset_name}")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, linestyle=":", alpha=0.6)
    
    # Right Panel: Validation AUC curve
    axes[1].plot(epochs, val_auc, label="Val AUC", color="forestgreen", lw=2)
    axes[1].axvline(best_epoch, color="red", linestyle="--", alpha=0.7, label=f"Best Epoch ({best_epoch})")
    axes[1].set_title(f"Validation AUC - {dataset_name} (Max: {best_auc_val:.4f})")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("AUC")
    axes[1].legend()
    axes[1].grid(True, linestyle=":", alpha=0.6)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


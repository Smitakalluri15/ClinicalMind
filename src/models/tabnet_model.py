import os
from pathlib import Path
from typing import Optional, Dict, Any, Union
import numpy as np
import pandas as pd
import torch
import mlflow
from pytorch_tabnet.tab_model import TabNetClassifier
from sklearn.utils.class_weight import compute_class_weight

from src.models.base import ClinicalBaseModel, MetricsDict
from src.utils.logger import get_logger

logger = get_logger()

class ClinicalTabNet(ClinicalBaseModel):
    """ClinicalTabNet model wrapper.

    Inherits ClinicalBaseModel and implements PyTorch TabNet classifier training,
    evaluation, explainability via attention masks, and MLflow run logging.
    """

    def __init__(
        self,
        n_features: int,
        n_classes: int,
        task: str = "binary"
    ) -> None:
        """Initializes the TabNet classifier with clinical default hyperparameters.

        Args:
            n_features: Number of input features.
            n_classes: Number of target classes.
            task: Task type, either 'binary' or 'multiclass'.
        """
        self.n_features = n_features
        self.n_classes = n_classes
        self.task = task
        self.feature_names = None

        # Fixed architecture parameters
        self.model = TabNetClassifier(
            n_d=64,
            n_a=64,
            n_steps=5,
            gamma=1.5,
            lambda_sparse=1e-3,
            momentum=0.02,
            mask_type="entmax",
            device_name="cuda" if torch.cuda.is_available() else "cpu"
        )
        self.is_trained = False

    @property
    def classes_(self) -> np.ndarray:
        """Returns the target classes mapping."""
        if hasattr(self.model, "target_mapper") and self.model.target_mapper is not None:
            return np.array(list(self.model.target_mapper.keys()))
        return np.array(range(self.n_classes))

    def fit(
        self,
        X_train: Union[pd.DataFrame, np.ndarray],
        y_train: Union[pd.Series, np.ndarray],
        X_val: Optional[Union[pd.DataFrame, np.ndarray]] = None,
        y_val: Optional[Union[pd.Series, np.ndarray]] = None,
        max_epochs: int = 200,
        patience: int = 20,
        batch_size: int = 1024
    ) -> "ClinicalTabNet":
        """Fits TabNet to the training data.

        Args:
            X_train: Training features.
            y_train: Training target labels.
            X_val: Validation features.
            y_val: Validation target labels.
            max_epochs: Maximum epochs.
            patience: Patience for early stopping.
            batch_size: Training batch size.

        Returns:
            self: The fitted model wrapper.
        """
        if isinstance(X_train, pd.DataFrame):
            self.feature_names = list(X_train.columns)

        X_train_arr = np.array(X_train)
        y_train_arr = np.array(y_train)

        # Compute class weights
        classes = np.unique(y_train_arr)
        weights_arr = compute_class_weight("balanced", classes=classes, y=y_train_arr)
        weights_dict = dict(zip(classes, weights_arr))
        logger.info(f"Computed class weights: {weights_dict}")

        eval_set = []
        eval_name = []
        eval_metric = ["auc"] if self.task == "binary" else ["accuracy"]

        if X_val is not None and y_val is not None:
            eval_set = [(np.array(X_val), np.array(y_val))]
            eval_name = ["val"]

        # Train model
        self.model.fit(
            X_train=X_train_arr,
            y_train=y_train_arr,
            eval_set=eval_set,
            eval_name=eval_name,
            eval_metric=eval_metric,
            weights=weights_dict,
            max_epochs=max_epochs,
            patience=patience,
            batch_size=batch_size,
            virtual_batch_size=256,
            num_workers=0,
            drop_last=False
        )

        self.is_trained = True

        # Log training parameters to MLflow if an active run exists
        if mlflow.active_run() is not None:
            mlflow.log_metric("best_val_auc" if self.task == "binary" else "best_val_accuracy", self.model.best_cost)
            mlflow.log_metric("best_epoch", self.model.best_epoch)

        return self

    def predict(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Predicts class labels.

        Args:
            X: Input features.

        Returns:
            np.ndarray: Predicted labels.
        """
        X_arr = np.array(X)
        return self.model.predict(X_arr)

    def predict_proba(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Predicts class probabilities.

        Args:
            X: Input features.

        Returns:
            np.ndarray: Probability matrix.
        """
        X_arr = np.array(X)
        return self.model.predict_proba(X_arr)

    def get_attention_masks(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Returns step-level feature attention masks.

        Args:
            X: Input features.

        Returns:
            np.ndarray: Attention masks of shape (n_steps, n_samples, n_features).
        """
        X_arr = np.array(X)
        _, masks = self.model.explain(X_arr)
        
        # Sort keys to ensure step ordering
        step_masks = [masks[i] for i in sorted(masks.keys())]
        return np.stack(step_masks)

    def get_feature_importances(self) -> Optional[pd.Series]:
        """Retrieves aggregated feature importances from TabNet."""
        if not self.is_trained:
            return None
        importances = self.model.feature_importances_
        if self.feature_names is not None:
            return pd.Series(importances, index=self.feature_names)
        return pd.Series(importances)

    def save(self, path: str) -> None:
        """Saves TabNet checkpoint files to disk.

        Args:
            path: Target file path directory or filename prefix.
        """
        path_obj = Path(path)
        path_obj.parent.mkdir(parents=True, exist_ok=True)
        
        save_path = str(path_obj)
        if save_path.endswith(".zip"):
            save_path = save_path[:-4]
            
        self.model.save_model(save_path)
        logger.info(f"Saved TabNet checkpoint to {save_path}.zip")

    @classmethod
    def load(cls, path: str) -> "ClinicalTabNet":
        """Loads a saved TabNet wrapper model.

        Args:
            path: File path of the serialized model zip file.

        Returns:
            ClinicalTabNet: Loaded model wrapper instance.
        """
        load_path = str(path)
        if not load_path.endswith(".zip"):
            load_path += ".zip"

        # Create dummy instance
        instance = cls(n_features=1, n_classes=1)
        instance.model = TabNetClassifier()
        instance.model.load_model(load_path)
        
        instance.n_features = instance.model.input_dim
        instance.n_classes = instance.model.output_dim
        instance.task = "binary" if instance.n_classes <= 2 else "multiclass"
        instance.is_trained = True
        
        return instance

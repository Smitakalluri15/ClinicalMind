import abc
from abc import ABC, abstractmethod
from typing import TypedDict, Optional, Any, Dict
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score, f1_score, matthews_corrcoef,
    precision_score, recall_score, average_precision_score
)
from sklearn.preprocessing import label_binarize
import joblib


class MetricsDict(TypedDict):
    auc: float
    f1_macro: float
    f1_weighted: float
    mcc: float
    precision: float
    recall: float
    avg_precision: float


class ClinicalBaseModel(ABC):
    """Abstract base class for all clinical models in ClinicalMind."""

    @abstractmethod
    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "ClinicalBaseModel":
        """Fits the model to the training data.

        Args:
            X_train: Training features.
            y_train: Training target labels.

        Returns:
            self: The fitted model instance.
        """
        pass

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predicts class labels for input samples.

        Args:
            X: Input feature matrix.

        Returns:
            np.ndarray: Predicted labels.
        """
        pass

    @abstractmethod
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predicts class probabilities for input samples.

        Args:
            X: Input feature matrix.

        Returns:
            np.ndarray: Probability matrix of shape (n_samples, n_classes).
        """
        pass

    @abstractmethod
    def get_feature_importances(self) -> Optional[pd.Series]:
        """Retrieves feature importances or coefficients aligned with feature names.

        Returns:
            Optional[pd.Series]: Feature importances indexed by feature names,
                                 or None if the model doesn't support them.
        """
        pass

    @abstractmethod
    def save(self, path: str) -> None:
        """Serializes and saves the fitted model wrapper to disk.

        Args:
            path: Target file path.
        """
        pass

    @classmethod
    @abstractmethod
    def load(cls, path: str) -> "ClinicalBaseModel":
        """Loads a serialized model wrapper from disk.

        Args:
            path: File path of the serialized model.

        Returns:
            ClinicalBaseModel: Loaded model wrapper instance.
        """
        pass

    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> MetricsDict:
        """Evaluates model performance and returns standard clinical metrics.

        Args:
            X: Input feature matrix.
            y: Ground-truth labels.

        Returns:
            MetricsDict: Dictionary containing standard evaluation metrics.
        """
        y_pred = self.predict(X)
        y_prob = self.predict_proba(X)

        # Handle class identification
        classes = np.unique(y)
        n_classes = len(classes)

        # Access model's fitted classes_ if available
        model_classes = getattr(self, "classes_", None)
        if model_classes is None and hasattr(self, "model") and hasattr(self.model, "classes_"):
            model_classes = self.model.classes_

        if model_classes is not None:
            n_classes_model = len(model_classes)
        else:
            n_classes_model = n_classes

        # Binary classification
        if n_classes_model <= 2:
            # If multi-dimensional probability, extract positive class probabilities
            if y_prob.ndim == 2 and y_prob.shape[1] > 1:
                y_prob_pos = y_prob[:, 1]
            else:
                y_prob_pos = y_prob

            try:
                auc = float(roc_auc_score(y, y_prob_pos))
            except Exception:
                auc = 0.0

            try:
                avg_precision = float(average_precision_score(y, y_prob_pos))
            except Exception:
                avg_precision = 0.0

            precision = float(precision_score(y, y_pred, zero_division=0))
            recall = float(recall_score(y, y_pred, zero_division=0))
            f1_macro = float(f1_score(y, y_pred, average='macro', zero_division=0))
            f1_weighted = float(f1_score(y, y_pred, average='weighted', zero_division=0))
            mcc = float(matthews_corrcoef(y, y_pred))

        # Multiclass classification
        else:
            try:
                auc = float(roc_auc_score(y, y_prob, multi_class='ovr', average='macro'))
            except Exception:
                auc = 0.0

            try:
                classes_list = list(model_classes) if model_classes is not None else list(classes)
                y_bin = label_binarize(y, classes=classes_list)
                avg_precision = float(average_precision_score(y_bin, y_prob, average='macro'))
            except Exception:
                avg_precision = 0.0

            precision = float(precision_score(y, y_pred, average='macro', zero_division=0))
            recall = float(recall_score(y, y_pred, average='macro', zero_division=0))
            f1_macro = float(f1_score(y, y_pred, average='macro', zero_division=0))
            f1_weighted = float(f1_score(y, y_pred, average='weighted', zero_division=0))
            mcc = float(matthews_corrcoef(y, y_pred))

        return {
            "auc": auc,
            "f1_macro": f1_macro,
            "f1_weighted": f1_weighted,
            "mcc": mcc,
            "precision": precision,
            "recall": recall,
            "avg_precision": avg_precision
        }

    def get_params(self) -> dict:
        """Returns parameters of the underlying estimator model."""
        if hasattr(self, "model") and hasattr(self.model, "get_params"):
            return self.model.get_params()
        return {}

    def __repr__(self) -> str:
        trained_status = "True" if getattr(self, "is_trained", False) else "False"
        dataset_name = getattr(self, "dataset_name", "unknown")
        return f"{self.__class__.__name__}(dataset={dataset_name}, trained={trained_status})"

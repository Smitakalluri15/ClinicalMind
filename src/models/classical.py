import os
from typing import Optional, Any, Dict, List
import numpy as np
import pandas as pd
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.utils.class_weight import compute_sample_weight

import xgboost as xgb
import lightgbm as lgb

from src.models.base import ClinicalBaseModel
from src.utils.logger import get_logger

logger = get_logger()


class ClinicalLogisticRegression(ClinicalBaseModel):
    """Logistic Regression classifier wrapper."""

    def __init__(self, dataset_name: str, **kwargs):
        self.dataset_name = dataset_name
        # Set defaults and merge kwargs
        params = {"max_iter": 1000, "class_weight": "balanced", "random_state": 42}
        params.update(kwargs)
        self.model = LogisticRegression(**params)
        self.is_trained = False
        self.feature_names = None
        self.classes_ = None

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "ClinicalLogisticRegression":
        logger.info(f"Fitting Logistic Regression for dataset: {self.dataset_name}")
        self.feature_names = list(X_train.columns)
        self.classes_ = np.unique(y_train)
        self.model.fit(X_train, y_train)
        self.is_trained = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_trained:
            raise ValueError("Model is not trained yet.")
        return self.model.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_trained:
            raise ValueError("Model is not trained yet.")
        return self.model.predict_proba(X)

    def get_feature_importances(self) -> Optional[pd.Series]:
        if not self.is_trained or not hasattr(self.model, "coef_") or self.feature_names is None:
            return None
        coefs = self.model.coef_
        if coefs.ndim == 2 and coefs.shape[0] > 1:
            # Multiclass: return the mean absolute coefficient across classes
            importances = np.mean(np.abs(coefs), axis=0)
        else:
            # Binary: return absolute coefficient for the positive class
            importances = np.abs(coefs[0])
        return pd.Series(importances, index=self.feature_names)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        joblib.dump(self, path)
        logger.info(f"Saved Logistic Regression model to {path}")

    @classmethod
    def load(cls, path: str) -> "ClinicalLogisticRegression":
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model file not found at: {path}")
        instance = joblib.load(path)
        logger.info(f"Loaded Logistic Regression model from {path}")
        return instance


class ClinicalDecisionTree(ClinicalBaseModel):
    """Decision Tree classifier wrapper."""

    def __init__(self, dataset_name: str, **kwargs):
        self.dataset_name = dataset_name
        params = {"class_weight": "balanced", "random_state": 42}
        params.update(kwargs)
        self.model = DecisionTreeClassifier(**params)
        self.is_trained = False
        self.feature_names = None
        self.classes_ = None

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "ClinicalDecisionTree":
        logger.info(f"Fitting Decision Tree for dataset: {self.dataset_name}")
        self.feature_names = list(X_train.columns)
        self.classes_ = np.unique(y_train)
        self.model.fit(X_train, y_train)
        self.is_trained = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_trained:
            raise ValueError("Model is not trained yet.")
        return self.model.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_trained:
            raise ValueError("Model is not trained yet.")
        return self.model.predict_proba(X)

    def get_feature_importances(self) -> Optional[pd.Series]:
        if not self.is_trained or not hasattr(self.model, "feature_importances_") or self.feature_names is None:
            return None
        return pd.Series(self.model.feature_importances_, index=self.feature_names)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        joblib.dump(self, path)
        logger.info(f"Saved Decision Tree model to {path}")

    @classmethod
    def load(cls, path: str) -> "ClinicalDecisionTree":
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model file not found at: {path}")
        instance = joblib.load(path)
        logger.info(f"Loaded Decision Tree model from {path}")
        return instance


class ClinicalRandomForest(ClinicalBaseModel):
    """Random Forest classifier wrapper."""

    def __init__(self, dataset_name: str, **kwargs):
        self.dataset_name = dataset_name
        params = {"n_estimators": 100, "class_weight": "balanced", "n_jobs": -1, "random_state": 42}
        params.update(kwargs)
        self.model = RandomForestClassifier(**params)
        self.is_trained = False
        self.feature_names = None
        self.classes_ = None

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "ClinicalRandomForest":
        logger.info(f"Fitting Random Forest for dataset: {self.dataset_name}")
        self.feature_names = list(X_train.columns)
        self.classes_ = np.unique(y_train)
        self.model.fit(X_train, y_train)
        self.is_trained = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_trained:
            raise ValueError("Model is not trained yet.")
        return self.model.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_trained:
            raise ValueError("Model is not trained yet.")
        return self.model.predict_proba(X)

    def get_feature_importances(self) -> Optional[pd.Series]:
        if not self.is_trained or not hasattr(self.model, "feature_importances_") or self.feature_names is None:
            return None
        return pd.Series(self.model.feature_importances_, index=self.feature_names)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        joblib.dump(self, path)
        logger.info(f"Saved Random Forest model to {path}")

    @classmethod
    def load(cls, path: str) -> "ClinicalRandomForest":
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model file not found at: {path}")
        instance = joblib.load(path)
        logger.info(f"Loaded Random Forest model from {path}")
        return instance


class ClinicalGradientBoosting(ClinicalBaseModel):
    """Gradient Boosting classifier wrapper."""

    def __init__(self, dataset_name: str, **kwargs):
        self.dataset_name = dataset_name
        params = {"random_state": 42}
        params.update(kwargs)
        self.model = GradientBoostingClassifier(**params)
        self.is_trained = False
        self.feature_names = None
        self.classes_ = None

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "ClinicalGradientBoosting":
        logger.info(f"Fitting Gradient Boosting for dataset: {self.dataset_name}")
        self.feature_names = list(X_train.columns)
        self.classes_ = np.unique(y_train)
        self.model.fit(X_train, y_train)
        self.is_trained = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_trained:
            raise ValueError("Model is not trained yet.")
        return self.model.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_trained:
            raise ValueError("Model is not trained yet.")
        return self.model.predict_proba(X)

    def get_feature_importances(self) -> Optional[pd.Series]:
        if not self.is_trained or not hasattr(self.model, "feature_importances_") or self.feature_names is None:
            return None
        return pd.Series(self.model.feature_importances_, index=self.feature_names)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        joblib.dump(self, path)
        logger.info(f"Saved Gradient Boosting model to {path}")

    @classmethod
    def load(cls, path: str) -> "ClinicalGradientBoosting":
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model file not found at: {path}")
        instance = joblib.load(path)
        logger.info(f"Loaded Gradient Boosting model from {path}")
        return instance


class ClinicalSVM(ClinicalBaseModel):
    """Support Vector Machine classifier wrapper."""

    def __init__(self, dataset_name: str, **kwargs):
        self.dataset_name = dataset_name
        params = {"kernel": "rbf", "probability": True, "class_weight": "balanced", "random_state": 42}
        params.update(kwargs)
        self.model = SVC(**params)
        self.is_trained = False
        self.feature_names = None
        self.classes_ = None

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "ClinicalSVM":
        logger.info(f"Fitting SVM for dataset: {self.dataset_name}")
        self.feature_names = list(X_train.columns)
        self.classes_ = np.unique(y_train)
        self.model.fit(X_train, y_train)
        self.is_trained = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_trained:
            raise ValueError("Model is not trained yet.")
        return self.model.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_trained:
            raise ValueError("Model is not trained yet.")
        return self.model.predict_proba(X)

    def get_feature_importances(self) -> Optional[pd.Series]:
        # SVM with RBF kernel does not support feature importances
        return None

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        joblib.dump(self, path)
        logger.info(f"Saved SVM model to {path}")

    @classmethod
    def load(cls, path: str) -> "ClinicalSVM":
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model file not found at: {path}")
        instance = joblib.load(path)
        logger.info(f"Loaded SVM model from {path}")
        return instance


class ClinicalKNN(ClinicalBaseModel):
    """K-Nearest Neighbors classifier wrapper."""

    def __init__(self, dataset_name: str, **kwargs):
        self.dataset_name = dataset_name
        params = {"n_neighbors": 5, "n_jobs": -1}
        params.update(kwargs)
        self.model = KNeighborsClassifier(**params)
        self.is_trained = False
        self.feature_names = None
        self.classes_ = None

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "ClinicalKNN":
        logger.info(f"Fitting KNN for dataset: {self.dataset_name}")
        self.feature_names = list(X_train.columns)
        self.classes_ = np.unique(y_train)
        self.model.fit(X_train, y_train)
        self.is_trained = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_trained:
            raise ValueError("Model is not trained yet.")
        return self.model.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_trained:
            raise ValueError("Model is not trained yet.")
        return self.model.predict_proba(X)

    def get_feature_importances(self) -> Optional[pd.Series]:
        return None

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        joblib.dump(self, path)
        logger.info(f"Saved KNN model to {path}")

    @classmethod
    def load(cls, path: str) -> "ClinicalKNN":
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model file not found at: {path}")
        instance = joblib.load(path)
        logger.info(f"Loaded KNN model from {path}")
        return instance


class ClinicalNaiveBayes(ClinicalBaseModel):
    """Gaussian Naive Bayes classifier wrapper with manual class balancing support."""

    def __init__(self, dataset_name: str, **kwargs):
        self.dataset_name = dataset_name
        self.model = GaussianNB(**kwargs)
        self.is_trained = False
        self.feature_names = None
        self.classes_ = None

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "ClinicalNaiveBayes":
        logger.info(f"Fitting Naive Bayes for dataset: {self.dataset_name}")
        self.feature_names = list(X_train.columns)
        self.classes_ = np.unique(y_train)

        # Naive Bayes does not support class_weight natively. Use sample_weight to handle imbalance.
        sample_weight = compute_sample_weight("balanced", y_train)
        self.model.fit(X_train, y_train, sample_weight=sample_weight)
        self.is_trained = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_trained:
            raise ValueError("Model is not trained yet.")
        return self.model.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_trained:
            raise ValueError("Model is not trained yet.")
        return self.model.predict_proba(X)

    def get_feature_importances(self) -> Optional[pd.Series]:
        return None

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        joblib.dump(self, path)
        logger.info(f"Saved Naive Bayes model to {path}")

    @classmethod
    def load(cls, path: str) -> "ClinicalNaiveBayes":
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model file not found at: {path}")
        instance = joblib.load(path)
        logger.info(f"Loaded Naive Bayes model from {path}")
        return instance


class ClinicalXGBoost(ClinicalBaseModel):
    """XGBoost classifier wrapper with dynamic objective & scale_pos_weight mapping."""

    def __init__(self, dataset_name: str, **kwargs):
        self.dataset_name = dataset_name
        self.initial_kwargs = kwargs.copy()
        
        # Standard default params
        self.params = {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "max_depth": 6,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "eval_metric": "logloss",
            "random_state": 42,
            "n_jobs": -1
        }
        self.params.update(kwargs)
        
        self.model = None
        self.is_trained = False
        self.feature_names = None
        self.classes_ = None

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "ClinicalXGBoost":
        logger.info(f"Fitting XGBoost for dataset: {self.dataset_name}")
        self.feature_names = list(X_train.columns)
        self.classes_ = np.unique(y_train)
        n_classes = len(self.classes_)

        fit_params = self.params.copy()

        # Binary configuration
        if n_classes <= 2:
            # Handle scale_pos_weight dynamically if not explicitly specified
            if "scale_pos_weight" not in fit_params:
                pos_count = np.sum(y_train == 1)
                neg_count = np.sum(y_train == 0)
                scale_pos_weight = float(neg_count / pos_count) if pos_count > 0 else 1.0
                fit_params["scale_pos_weight"] = scale_pos_weight
            
            # Ensure proper binary objective
            if "objective" not in fit_params:
                fit_params["objective"] = "binary:logistic"
        
        # Multiclass configuration (e.g. Kaggle Symptom-Disease)
        else:
            fit_params["objective"] = "multi:softprob"
            fit_params["num_class"] = n_classes
            # scale_pos_weight is not applicable for multiclass tasks
            fit_params.pop("scale_pos_weight", None)
            if fit_params.get("eval_metric") == "logloss":
                fit_params["eval_metric"] = "mlogloss"

        # Instantiate actual classifier with resolved parameters
        self.model = xgb.XGBClassifier(**fit_params)
        self.model.fit(X_train, y_train)
        self.is_trained = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_trained:
            raise ValueError("Model is not trained yet.")
        return self.model.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_trained:
            raise ValueError("Model is not trained yet.")
        return self.model.predict_proba(X)

    def get_feature_importances(self) -> Optional[pd.Series]:
        if not self.is_trained or self.model is None or not hasattr(self.model, "feature_importances_") or self.feature_names is None:
            return None
        return pd.Series(self.model.feature_importances_, index=self.feature_names)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        joblib.dump(self, path)
        logger.info(f"Saved XGBoost model to {path}")

    @classmethod
    def load(cls, path: str) -> "ClinicalXGBoost":
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model file not found at: {path}")
        instance = joblib.load(path)
        logger.info(f"Loaded XGBoost model from {path}")
        return instance


class ClinicalLightGBM(ClinicalBaseModel):
    """LightGBM classifier wrapper."""

    def __init__(self, dataset_name: str, **kwargs):
        self.dataset_name = dataset_name
        
        # Standard default params
        params = {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_data_in_leaf": 20,
            "feature_fraction": 0.8,
            "class_weight": "balanced",
            "random_state": 42,
            "n_jobs": -1,
            "verbosity": -1,
            "importance_type": "gain"
        }
        params.update(kwargs)
        self.model = lgb.LGBMClassifier(**params)
        self.is_trained = False
        self.feature_names = None
        self.classes_ = None

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "ClinicalLightGBM":
        logger.info(f"Fitting LightGBM for dataset: {self.dataset_name}")
        self.feature_names = list(X_train.columns)
        self.classes_ = np.unique(y_train)
        self.model.fit(X_train, y_train)
        self.is_trained = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_trained:
            raise ValueError("Model is not trained yet.")
        return self.model.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_trained:
            raise ValueError("Model is not trained yet.")
        return self.model.predict_proba(X)

    def get_feature_importances(self) -> Optional[pd.Series]:
        if not self.is_trained or not hasattr(self.model, "feature_importances_") or self.feature_names is None:
            return None
        return pd.Series(self.model.feature_importances_, index=self.feature_names)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        joblib.dump(self, path)
        logger.info(f"Saved LightGBM model to {path}")

    @classmethod
    def load(cls, path: str) -> "ClinicalLightGBM":
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model file not found at: {path}")
        instance = joblib.load(path)
        logger.info(f"Loaded LightGBM model from {path}")
        return instance

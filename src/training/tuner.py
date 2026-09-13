import os
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
import json
import time
from pathlib import Path
from typing import Dict, Any, Tuple, Union, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.utils.class_weight import compute_sample_weight

import mlflow
from src.models.registry import get_model
from src.utils.logger import get_logger

logger = get_logger()

# Define parameter grids according to instructions
LOGISTIC_REGRESSION_GRID = [
    {
        "C": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
        "solver": ["lbfgs"],
        "penalty": ["l2"]
    },
    {
        "C": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
        "solver": ["saga"],
        "penalty": ["l2", "l1"]
    }
]

DECISION_TREE_GRID = {
    "max_depth": [3, 5, 7, 10, None],
    "min_samples_split": [2, 5, 10, 20],
    "min_samples_leaf": [1, 2, 4, 8],
    "criterion": ["gini", "entropy"]
}

RANDOM_FOREST_GRID = {
    "n_estimators": [100, 200, 300],
    "max_depth": [5, 10, 20, None],
    "max_features": ["sqrt", "log2", 0.3, 0.5],
    "min_samples_leaf": [1, 2, 4]
}

SVM_GRID = {
    "C": loguniform(1e-2, 1e2),
    "gamma": loguniform(1e-4, 1e0),
    "kernel": ["rbf", "poly"]
}

KNN_GRID = {
    "n_neighbors": [3, 5, 7, 11, 15, 21],
    "weights": ["uniform", "distance"],
    "metric": ["euclidean", "manhattan", "minkowski"]
}

NAIVE_BAYES_GRID = {
    "var_smoothing": list(np.logspace(-12, 0, 20))
}

XGBOOST_GRID = {
    "n_estimators": [100, 200, 300, 500],
    "learning_rate": [0.01, 0.05, 0.1, 0.2],
    "max_depth": [3, 4, 5, 6, 8],
    "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
    "reg_alpha": [0, 0.1, 0.5, 1.0],
    "reg_lambda": [0.5, 1.0, 2.0]
}

LIGHTGBM_GRID = {
    "n_estimators": [100, 200, 300, 500],
    "learning_rate": [0.01, 0.05, 0.1],
    "num_leaves": [15, 31, 63, 127],
    "min_data_in_leaf": [10, 20, 50],
    "feature_fraction": [0.6, 0.7, 0.8, 0.9],
    "reg_alpha": [0, 0.1, 1.0],  # LightGBM L1
    "reg_lambda": [0, 0.1, 1.0]   # LightGBM L2
}

HYPERPARAMETER_GRIDS: Dict[str, Any] = {
    "logistic_regression": LOGISTIC_REGRESSION_GRID,
    "decision_tree": DECISION_TREE_GRID,
    "random_forest": RANDOM_FOREST_GRID,
    "svm": SVM_GRID,
    "knn": KNN_GRID,
    "naive_bayes": NAIVE_BAYES_GRID,
    "xgboost": XGBOOST_GRID,
    "lightgbm": LIGHTGBM_GRID
}


def make_json_serializable(d: Dict[str, Any]) -> Dict[str, Any]:
    """Converts numpy values inside a dict to native types for JSON serialization."""
    serializable = {}
    for k, v in d.items():
        if isinstance(v, (np.integer, int)):
            serializable[k] = int(v)
        elif isinstance(v, (np.floating, float)):
            serializable[k] = float(v)
        elif isinstance(v, np.ndarray):
            serializable[k] = v.tolist()
        else:
            serializable[k] = v
    return serializable


class HyperparameterTuner:
    """Tuning engine for hyperparameter optimization of ClinicalMind models."""

    def __init__(self, mlflow_experiment_name: str = "ClinicalMind/ClassicalTuning") -> None:
        self.experiment_name = mlflow_experiment_name
        mlflow.set_experiment(self.experiment_name)

    def tune_single(
        self,
        model_name: str,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        cv: int = 5,
        scoring: Optional[str] = None,
        n_jobs: int = -1
    ) -> Tuple[Dict[str, Any], float]:
        """Runs hyperparameter search for a single model wrapper.

        Args:
            model_name: Registry key of the model.
            X_train: Features DataFrame.
            y_train: Target labels Series.
            cv: Number of cross-validation folds.
            scoring: Scoring metric ('roc_auc' or 'f1_macro').
            n_jobs: Number of parallel jobs.

        Returns:
            Tuple[Dict[str, Any], float]: Best parameters dict and best CV score.
        """
        logger.info(f"Tuning model: {model_name}...")
        
        # Determine target scoring based on class distribution
        n_classes = len(np.unique(y_train))
        if scoring is None:
            scoring = "roc_auc" if n_classes <= 2 else "f1_macro"

        # Instantiate model wrapper
        wrapper = get_model(model_name, dataset_name="tuning")
        estimator = wrapper.model

        # Adapt XGBoost for multiclass if needed
        if model_name == "xgboost" and n_classes > 2:
            estimator.set_params(objective="multi:softprob", num_class=n_classes, eval_metric="mlogloss")

        # Get search space grid
        grid = HYPERPARAMETER_GRIDS.get(model_name)
        if grid is None:
            logger.warning(f"No tuning grid defined for {model_name}. Returning defaults.")
            return {}, 1.0

        # Configure Naive Bayes sample weight balancing
        fit_params = {}
        if model_name == "naive_bayes":
            fit_params["sample_weight"] = compute_sample_weight("balanced", y_train)

        # Setup search algorithm based on model complexity
        if model_name in ["svm", "xgboost", "lightgbm"]:
            n_iter = 20 if model_name == "svm" else 30
            logger.info(f"Using RandomizedSearchCV (n_iter={n_iter}) for {model_name}...")
            search = RandomizedSearchCV(
                estimator=estimator,
                param_distributions=grid,
                n_iter=n_iter,
                scoring=scoring,
                cv=cv,
                n_jobs=n_jobs,
                random_state=42,
                error_score="raise"
            )
        else:
            logger.info(f"Using GridSearchCV for {model_name}...")
            search = GridSearchCV(
                estimator=estimator,
                param_grid=grid,
                scoring=scoring,
                cv=cv,
                n_jobs=n_jobs,
                error_score="raise"
            )

        # Execute search
        search.fit(X_train, y_train, **fit_params)
        
        best_params = make_json_serializable(search.best_params_)
        best_score = float(search.best_score_)

        logger.info(f"{model_name} best CV {scoring} score: {best_score:.4f}")
        logger.info(f"Parameters: {best_params}")
        print(f"{model_name} best {scoring.upper()}: {best_score:.3f} | params: {best_params}")

        # Log search results to MLflow
        try:
            with mlflow.start_run(run_name=f"tune_{model_name}"):
                mlflow.log_params(best_params)
                mlflow.log_metric(f"best_cv_{scoring}", best_score)
                mlflow.log_params({
                    "model": model_name,
                    "phase": "2_tuning",
                    "search_type": "randomized" if model_name in ["svm", "xgboost", "lightgbm"] else "grid"
                })
                mlflow.set_tag("model_type", "classical")
        except Exception as e:
            logger.warning(f"Failed to log tuning results to MLflow: {e}")

        return best_params, best_score

    def tune_all(
        self, X_train: pd.DataFrame, y_train: pd.Series, dataset_name: str
    ) -> Dict[str, Dict[str, Any]]:
        """Optimizes hyperparameters for all 8 classical models.

        Saves findings to config/best_params_{dataset_name}.json.

        Args:
            X_train: Features.
            y_train: Targets.
            dataset_name: Dataset identifier.

        Returns:
            Dict[str, Dict[str, Any]]: Best parameters mapped by model name.
        """
        logger.info(f"Starting tune_all for dataset: {dataset_name}")
        models = list(HYPERPARAMETER_GRIDS.keys())
        best_params_map = {}

        for model_name in models:
            best_params, _ = self.tune_single(model_name, X_train, y_train)
            best_params_map[model_name] = best_params

        # Write results to config file
        config_dir = Path("config")
        config_dir.mkdir(parents=True, exist_ok=True)
        config_path = config_dir / f"best_params_{dataset_name}.json"
        
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(best_params_map, f, indent=2)
            
        logger.info(f"Saved optimized hyperparameters to: {config_path}")
        return best_params_map

    def get_best_params(self, model_name: str, dataset_name: str) -> Dict[str, Any]:
        """Loads optimized parameters from local config or returns default wrapper configs.

        Args:
            model_name: Registry key of the model.
            dataset_name: Dataset identifier.

        Returns:
            Dict[str, Any]: Hyperparameter settings.
        """
        config_path = Path("config") / f"best_params_{dataset_name}.json"
        if config_path.exists():
            try:
                with open(config_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if model_name in data:
                    logger.info(f"Loaded optimized parameters for {model_name} ({dataset_name}) from config.")
                    return data[model_name]
            except Exception as e:
                logger.warning(f"Could not load best params config: {e}")
        
        logger.info(f"No optimized parameters config found. Using model defaults.")
        return {}
